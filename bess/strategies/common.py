"""Shared steps of the strategies."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..battery import Battery, Fees
from ..bids import COLUMNS, band_offers, curve, forced_volume, price_taking, with_forced
from ..config import Config
from ..data.store import Store
from ..depth import Slopes
from ..market_simulator import Context, coverage, hour_groups
from ..optim import LP, STAGES, DayInput, Plan, next_day_value, solve_day


class Strategy:
    name = "base"
    perfect = False

    def __init__(self, md, cfg: Config):
        self.md, self.cfg = md, cfg
        self.slopes = Slopes(cfg, Store(cfg.data_dir))
        self.bat, self.fees = Battery.from_config(cfg), Fees.from_config(cfg)
        sim = cfg["simulator"]
        self.soft = float(sim["soft_penalty_eur_per_mwh"])
        self.time_limit = float(sim["solver_time_limit_s"])
        LP.solver = str(sim.get("solver", "highs"))
        LP.deterministic = bool(sim.get("solver_deterministic", False))
        self.plan_end = None
        self.plan_soc = None
        self.mid_curve = None
        self.afrr = cfg.on("afrr")
        rb = (sim.get("rebalance") or {}) if self.afrr else {}
        on = cfg.on("continuous") and not self.perfect
        self.headroom = float(rb.get("headroom_mw", 0.0)) if on else 0.0
        self.headroom_sell = float(rb.get("headroom_sell_mw", 0.0)) if on else 0.0
        self.cycle_reserve = 0.0 if self.perfect else float(sim.get("cycle_reserve_mwh", 0.0))
        self.cycle_activation = 1.0 if self.perfect else float(sim.get("cycle_activation_factor", 1.0))
        m = None if self.perfect or not self.afrr else sim.get("soc_margin_mwh")
        self.soc_margin = None if m is None else np.resize(np.asarray(m, float), 24)
        self.interim_cost = float(sim.get("interim_cycle_cost_eur_per_mwh", 0.0))
        self.interim_exclusive = bool(sim.get("interim_exclusive", False))
        self.gate_market_only = bool(sim.get("gate_market_only", False)) and not self.perfect
        liq = sim.get("liquidity_cap") or {}
        self.liq_share = None if liq.get("share") is None else float(liq["share"])
        self.liq_max = float(liq.get("max_mw", 20.0))
        self._liq_vol: dict = {}

    def decide(self, ctx: Context) -> pd.DataFrame:
        raise NotImplementedError

    def day_input(self, ctx: Context, v: dict) -> DayInput:
        idx = ctx.index
        if ctx.own:
            v = dict(v)
            for k, o in ctx.own.items():
                v[k] = np.where(np.isnan(o), np.asarray(v[k], float), o)
        if not self.afrr:
            v = dict(v, cap_up=np.full(len(idx), np.nan), cap_dn=np.full(len(idx), np.nan))
        split = date.fromisoformat(self.cfg["regimes"]["afrr_split"]["date"])
        return DayInput(
            n=len(idx), price={st: v[st] for st in STAGES},
            open={st: coverage(self.cfg, st, idx) & self.cfg.on(st)
                  & (not self.gate_market_only or ctx.gate not in STAGES or st == ctx.gate) for st in STAGES},
            groups=hour_groups(self.cfg, ctx.day, idx),
            cap_up=v["cap_up"], cap_dn=v["cap_dn"], share_up=v["share_up"], share_dn=v["share_dn"],
            e_up=v["e_up"], e_dn=v["e_dn"], soc0=ctx.soc0, fixed=ctx.fixed, band_fixed=ctx.band,
            ratio_up=v["ratio_up"] if ctx.day < split else None, end_price=self.end_price(v),
            end_curve=self.end_curve(ctx, v),
            headroom=self.headroom, headroom_sell=self.headroom_sell, cycle_reserve=self.cycle_reserve,
            cycle_activation=self.cycle_activation, soc_margin=self.margin_profile(idx), interim_cost=self.interim_cost,
            interim_exclusive=self.interim_exclusive, trade_cap=self.liquidity_caps(ctx),
            imb_cost=self.expected_imbalance(ctx),
            impact={st: k for st in STAGES if st not in (ctx.fixed or {})
                    and (k := self.slopes.get(st, ctx.day, len(idx), self.perfect, ctx.as_of)) is not None})

    def liquidity_caps(self, ctx: Context) -> dict:
        """Largest bid per side and quarter-hour in each intraday auction: a share of its cleared volume, at most max_mw."""
        if self.liq_share is None:
            return {}
        idx, out = ctx.index, {}
        for st in ("ida1", "ida2", "ida3"):
            if st not in self._liq_vol:
                s = Store(self.cfg.data_dir).load(series=f"{st}_cleared_mw", qh=True)
                self._liq_vol[st] = (s.drop_duplicates("delivery_start", keep="last").set_index("delivery_start")["value"]
                                     if not s.empty else pd.Series(dtype=float))
            v = self._liq_vol[st]
            if self.perfect:
                x = v.reindex(idx).to_numpy(float)
            else:
                past = np.vstack([v.reindex(idx - pd.Timedelta(days=k)).to_numpy(float) for k in range(2, 9)])
                x = np.full(len(idx), np.nan) if np.isnan(past).all() else np.nanmedian(past, axis=0)
            out[st] = np.where(np.isnan(x), self.liq_max, np.minimum(self.liq_max, self.liq_share * x))
        return out

    def expected_imbalance(self, ctx: Context) -> np.ndarray | None:
        """Median short imbalance price per quarter-hour of the days 3 to 31 before delivery, actual price for foresight."""
        imb = getattr(self.md, "imb", None)
        if imb is None or "imb_short" not in imb:
            return None
        if self.perfect:
            return imb.loc[ctx.index, "imb_short"].to_numpy(float)
        a = pd.Timestamp(ctx.index[0]) - pd.Timedelta(days=31)
        b = pd.Timestamp(ctx.index[0]) - pd.Timedelta(days=2)
        past = imb.loc[(imb.index >= a) & (imb.index < b), "imb_short"].dropna()
        if past.empty or past.index.normalize().nunique() < 10:
            return None
        slot = self.md.slot.loc[past.index].to_numpy()
        med = past.groupby(slot).median()
        return med.reindex(self.md.slot.loc[ctx.index].to_numpy()).to_numpy(float)

    def margin_profile(self, idx: pd.DatetimeIndex) -> np.ndarray | None:
        """Planned charge margin from each limit per quarter-hour boundary, by local hour."""
        if self.soc_margin is None:
            return None
        m = self.soc_margin[idx.tz_convert(self.cfg.tz).hour]
        return np.r_[m, m[-1]]

    def end_price(self, v: dict) -> float | None:
        """Value of stored energy at midnight, or None for a fixed end-of-day target."""
        if self.cfg["simulator"].get("end_of_day", "target") != "value":
            return None
        da = np.asarray(v["da"], float)
        return float(max(np.nanmean(da), 0.0)) if np.isfinite(da).any() else None

    def end_curve(self, ctx: Context, v: dict) -> tuple | None:
        """Value of the energy left at midnight from a one-day plan on today's day-ahead prices or the next day's forecast."""
        sim = self.cfg["simulator"]
        if sim.get("end_of_day", "target") != "curve":
            return None
        col = "da_next" if sim.get("next_day_prices", "today") == "forecast" and "da_next" in v else "da"
        da = np.asarray(v[col], float)
        if not np.isfinite(da).any():
            return None
        key = (ctx.day, ctx.gate, col, da.round(6).tobytes())
        cache = getattr(self, "_curves", None)
        if cache is None or cache[0] != (ctx.day, ctx.gate):
            cache = self._curves = ((ctx.day, ctx.gate), {})
        if key not in cache[1]:
            da = np.where(np.isnan(da), np.nanmean(da), da)
            socs = np.linspace(self.bat.soc_min, self.bat.soc_max, int(sim.get("end_curve_points", 5)))
            cache[1][key] = (socs, next_day_value(da, self.bat, self.fees.on(ctx.day), socs))
        return cache[1][key]

    def solve(self, ctx: Context, v: dict) -> Plan:
        inp = self.day_input(ctx, v)
        try:
            plan = solve_day(inp, self.bat, self.fees.on(ctx.day), self.soft, self.time_limit)
        except RuntimeError:
            if inp.end_curve is None:
                raise
            inp.end_curve = None
            plan = solve_day(inp, self.bat, self.fees.on(ctx.day), self.soft, self.time_limit)
        self.plan_end = float(plan.soc[-1])
        self.plan_soc = plan.soc
        self.mid_curve = inp.end_curve
        return plan

    def bids(self, ctx: Context, plan: Plan) -> pd.DataFrame:
        if ctx.gate == "afrr_capacity":
            return band_offers(ctx.gate, ctx.index, np.round(plan.r_up, 3), np.round(plan.r_dn, 3),
                               price=float(self.cfg["markets"]["afrr_capacity"]["price_limits"]["min"]))
        if ctx.gate not in plan.trade or not self.cfg.on(ctx.gate):
            return pd.DataFrame(columns=COLUMNS)
        cov = coverage(self.cfg, ctx.gate, ctx.index)
        limits = self.cfg["markets"][ctx.gate]["price_limits"]
        if plan.scen_trade is not None:
            b = curve(ctx.gate, ctx.index, plan.scen_price, np.round(plan.scen_trade, 3) * cov, limits,
                      max_steps=self.cfg["markets"][ctx.gate].get("max_steps"), taking=False)
            prev = [st for st in STAGES if st in (ctx.fixed or {})]
            net = np.asarray(ctx.fixed[prev[-1]], float) if prev else np.zeros(len(ctx.index))
            return with_forced(b, forced_volume(net, ctx.soc0, self.bat) * cov, ctx.gate, ctx.index, limits)
        return price_taking(ctx.gate, ctx.index, np.round(plan.trade[ctx.gate], 3) * cov, limits)
