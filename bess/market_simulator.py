"""Market data panel, gate sequence, clearing and settlement."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .battery import Battery, Fees, ivpee_base
from .bids import COLUMNS, clear
from .continuous import ContinuousTrader
from .depth import Depth
from .config import Config
from .data.pubtime import market_time
from .data.store import Store
from .imbalance import imbalance_sign
from .optim import STAGES
from .timeutils import QH, as_date, day_bounds_utc, local_midnight_utc

GATES = ["da", "ida1", "afrr_capacity", "ida2", "ida3"]
COLS = ["da", "ida1", "ida2", "ida3", "cap_up", "cap_dn", "share_up", "share_dn", "e_up", "e_dn", "ratio_up"]


class MarketData:
    """Quarter-hour panel of actual values and their publication times."""

    def __init__(self, store: Store, cfg: Config, start: date, end: date):
        self.cfg = cfg
        self.tz = cfg.tz
        names = cfg["simulator"]["series"]
        a, b = local_midnight_utc(start, self.tz), local_midnight_utc(end + timedelta(days=1), self.tz)
        df = store.load(series=list(names.values()), start=a, end=b, qh=True)
        index = pd.date_range(a, b, freq=QH, inclusive="left", name="delivery_start")
        inv = {v: k for k, v in names.items()}
        df["key"] = df["series"].map(inv)
        val = df.pivot_table(index="delivery_start", columns="key", values="value", aggfunc="last").reindex(index)
        pub = df.pivot_table(index="delivery_start", columns="key", values="published_at", aggfunc="max").reindex(index)
        for k in names:
            if k not in val:
                val[k] = np.nan
                pub[k] = pd.NaT
        pub = pub.apply(lambda c: pd.to_datetime(c, utc=True))
        local = index.tz_convert(self.tz)
        days = pd.Series(local.date, index=index)
        split = date.fromisoformat(cfg["regimes"]["afrr_split"]["date"])
        pre = (days < split).to_numpy()
        f, fp = pd.DataFrame(index=index), pd.DataFrame(index=index)
        for k in ("da", "ida1", "ida2", "ida3", "cap_dn", "e_up", "e_dn"):
            f[k], fp[k] = val[k], pub[k]
        f["cap_up"] = np.where(pre, val["cap_dn"], val["cap_up"])
        fp["cap_up"] = pub["cap_dn"].where(pre, pub["cap_up"])
        for side, sys_ in (("up", "sys_up"), ("dn", "sys_dn")):
            f[f"share_{side}"] = (val[f"act_{side}"] / (val[sys_] * QH.total_seconds() / 3600)).clip(0, 1)
            fp[f"share_{side}"] = pub[[f"act_{side}", sys_]].max(axis=1)
        f["ratio_up"] = val["sys_up"] / (val["sys_up"] + val["sys_dn"])
        fp["ratio_up"] = pub[["sys_up", "sys_dn"]].max(axis=1)
        self.values, self.pubs = f[COLS], fp[COLS]
        self.mic = val["mic"] if "mic" in val else pd.Series(np.nan, index=index)
        self.imb = pd.DataFrame({k: val[k] if k in val else np.nan for k in ("imb_short", "imb_long")}, index=index)
        self.day_of = days
        self.slot = pd.Series((local.hour * 60 + local.minute) // 15, index=index)
        ok = self.values.notna()
        g = days.to_numpy()
        self.day_count = ok.groupby(g).sum()
        self.day_count["mic"] = self.mic.notna().groupby(g).sum().reindex(self.day_count.index, fill_value=0)
        self.day_pub = self.pubs.where(ok).groupby(g).max()

    def index(self, day) -> pd.DatetimeIndex:
        a, b = day_bounds_utc(as_date(day), self.tz)
        return self.values.loc[(self.values.index >= a) & (self.values.index < b)].index

    def day(self, day) -> pd.DataFrame:
        return self.values.loc[self.index(day)]

    def last_day(self, cols: list[str]) -> date:
        return min(self.day_count.index[self.day_count[c] > 0].max() for c in cols if (self.day_count[c] > 0).any())


@dataclass
class Context:
    day: date
    gate: str
    as_of: pd.Timestamp
    index: pd.DatetimeIndex
    soc0: float
    fixed: dict = field(default_factory=dict)
    band: tuple | None = None
    own: dict = field(default_factory=dict)


def coverage(cfg: Config, market: str, index: pd.DatetimeIndex) -> np.ndarray:
    """Periods of the delivery day a market covers."""
    cov = cfg["markets"][market]["coverage"]
    local = index.tz_convert(cfg.tz)
    m = local.hour * 60 + local.minute
    lo = sum(int(x) * w for x, w in zip(cov["from"].split(":"), (60, 1)))
    hi = sum(int(x) * w for x, w in zip(cov["to"].split(":"), (60, 1)))
    return np.asarray((m >= lo) & (m < hi))


def hour_groups(cfg: Config, day: date, index: pd.DatetimeIndex) -> dict:
    """Hourly product groups per stage on days before quarter-hour products."""
    reg = cfg["regimes"]
    hours = np.asarray(index.floor("h").asi8)
    out = {}
    for st in STAGES:
        qh_from = date.fromisoformat(reg["da_qh" if st == "da" else "ida_qh"]["date"])
        if day < qh_from:
            out[st] = hours
    if day < date.fromisoformat(reg["ida_qh"]["date"]):
        out["afrr"] = hours
    return out


def _step(s: float, ch: float, dis: float, bat: Battery, dt: float, tol: float) -> tuple[float, float, float, float]:
    """Next charge, delivered charge and discharge power and missed energy of one quarter-hour."""
    s = s + (ch * bat.eta_c - dis / bat.eta_d) * dt
    miss = 0.0
    if s < bat.soc_min - tol:
        miss = (bat.soc_min - s) * bat.eta_d
        dis -= miss / dt
        s = bat.soc_min
    elif s > bat.soc_max + tol:
        miss = (s - bat.soc_max) / bat.eta_c
        ch -= miss / dt
        s = bat.soc_max
    return min(max(s, bat.soc_min), bat.soc_max), ch, dis, miss


def offered(soc: np.ndarray, i: int, bat: Battery, guard: float | None, lag: int) -> tuple[bool, bool]:
    """Whether the upward and downward aFRR energy offers of quarter-hour i stay in merit given the charge metered lag quarter-hours earlier."""
    if guard is None:
        return True, True
    ref = soc[max(i - lag, 0)]
    return ref - bat.soc_min >= guard, bat.soc_max - ref >= guard


def activations(act: pd.DataFrame, r_up: np.ndarray, r_dn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Activated aFRR power up and down of the reserved band."""
    a_up = np.nan_to_num(act["share_up"].to_numpy()) * r_up
    a_dn = np.nan_to_num(act["share_dn"].to_numpy()) * r_dn
    return a_up, a_dn


def rebalance(index: pd.DatetimeIndex, x: np.ndarray, a_up: np.ndarray, a_dn: np.ndarray, r_up: np.ndarray,
              r_dn: np.ndarray, soc0: float, plans: list, bat: Battery, rcfg: dict, dt: float = 0.25,
              tol: float = 1e-3, budget: float | None = None, guard: float | None = None, guard_lag: int = 2,
              sign: np.ndarray | None = None, imb: dict | None = None, dev_out: np.ndarray | None = None) -> np.ndarray:
    """Continuous intraday trades that steer the metered charge back toward the latest plan, positive when selling.

    With `sign` the battery also deviates on purpose from its schedule (+1 long, -1 short), written into `dev_out`.
    """
    n = len(x)
    q = np.zeros(n)
    if not plans:
        return q
    lead_min = float(rcfg["lead_min"])
    lead = int(round(lead_min / (dt * 60)))
    band = float(rcfg["deadband_mwh"])
    hours = float(rcfg["hours"])
    times = [t for t, _ in plans]
    soc = np.empty(n + 1)
    soc[0] = soc0
    used = np.zeros(n + 1)
    ahead = np.concatenate([np.cumsum(np.maximum(x, 0)[::-1])[::-1], [0.0]]) * dt
    for i in range(n):
        k = max(i - lead, 0)
        t = index[i] - pd.Timedelta(minutes=lead_min)
        j = sum(1 for tt in times if tt <= t) - 1
        if j >= 0:
            plan = plans[j][1]
            pend = sum(q[m] * dt / bat.eta_d if q[m] > 0 else q[m] * dt * bat.eta_c for m in range(k, i))
            dev = soc[k] - plan[k] - pend
            if abs(dev) > band:
                want = (dev - np.sign(dev) * band) / hours
                sell_room = max(bat.power - r_up[i] - x[i], 0.0)
                buy_room = max(bat.power - r_dn[i] + x[i], 0.0)
                if budget is not None:
                    spent = used[k] + ahead[k] + np.maximum(q[k:i], 0).sum() * dt
                    sell_room = min(sell_room, max(budget - spent, 0.0) / dt)
                q[i] = float(np.clip(want, -buy_room, sell_room))
        d = 0.0
        if sign is not None and sign[i] != 0:
            d = deviation(sign[i], x[i] + q[i], a_up[i], a_dn[i], r_up[i], r_dn[i], soc[i], bat, imb, dt)
            if budget is not None and d > 0:
                d = min(d, max(budget - used[i] - ahead[i], 0.0) / dt)
            dev_out[i] = d
        y = x[i] + q[i] + d
        up, dn = offered(soc, i, bat, guard, guard_lag)
        soc[i + 1], _, dis, _ = _step(soc[i], max(-y, 0) + a_dn[i] * dn, max(y, 0) + a_up[i] * up, bat, dt, tol)
        used[i + 1] = used[i] + dis * dt
    return q


def cleared_soc(x: np.ndarray, soc0: float, bat: Battery, dt: float = 0.25, tol: float = 1e-3) -> np.ndarray:
    """Charge path of the cleared net position without balancing activations, positive when selling."""
    soc = np.empty(len(x) + 1)
    soc[0] = soc0
    for i, y in enumerate(x):
        soc[i + 1] = _step(soc[i], max(-y, 0.0), max(y, 0.0), bat, dt, tol)[0]
    return soc


def repair(x: np.ndarray, soc0: float, bat: Battery, open_: np.ndarray, dt: float = 0.25, tol: float = 1e-3) -> np.ndarray:
    """Continuous trades that undo the part of the cleared position the battery cannot deliver, where trading is still open."""
    q = np.zeros(len(x))
    s = soc0
    for i, y in enumerate(x):
        p = min(max(y, -bat.power), bat.power)
        if p > 0:
            p = min(p, max(s - bat.soc_min, 0.0) * bat.eta_d / dt)
        else:
            p = max(p, -max(bat.soc_max - s, 0.0) / (bat.eta_c * dt))
        if open_[i]:
            q[i] = p - y
        y = y + q[i]
        s = _step(s, max(-y, 0.0), max(y, 0.0), bat, dt, tol)[0]
    return q


def deviation(sign: float, y: float, a_up: float, a_dn: float, r_up: float, r_dn: float, s: float, bat: Battery,
              imb: dict, dt: float = 0.25) -> float:
    """Deliberate deviation in MW for one quarter-hour within free power and the charge kept for the band."""
    mw, res_h = float(imb.get("max_mw", bat.power)), float(imb.get("reserve_h", 1.0))
    if sign > 0:
        room = max(bat.power - r_up - a_up - y, 0.0)
        energy = s - (bat.soc_min + r_up * res_h / bat.eta_d) - a_up * dt / bat.eta_d
        return min(room, mw, max(energy, 0.0) * bat.eta_d / dt)
    room = max(bat.power - r_dn - a_dn + y, 0.0)
    energy = (bat.soc_max - r_dn * res_h * bat.eta_c) - s - a_dn * dt * bat.eta_c
    return -min(room, mw, max(energy, 0.0) / (bat.eta_c * dt))


def settle(act: pd.DataFrame, trades: dict, r_up: np.ndarray, r_dn: np.ndarray, soc0: float, bat: Battery, fees: Fees,
           penalty: float, dt: float = 0.25, tol: float = 1e-3, rebal: np.ndarray | None = None,
           spread: float = 0.0, budget: float | None = None, mic: np.ndarray | None = None,
           slippage: float = 0.0, imbalance: tuple | None = None, guard: float | None = None,
           guard_lag: int = 2, dev: np.ndarray | None = None, detail: dict | None = None) -> tuple[dict, np.ndarray]:
    """Realised cash flows and state of charge of one day."""
    n = len(act)
    out = {}
    x = np.zeros(n)
    revenue = np.zeros(n)
    sales = np.zeros(n)
    traded = 0.0
    for st in STAGES:
        t = np.asarray(trades.get(st, np.zeros(n)), float)
        p = act[st].to_numpy()
        t = np.where(np.isnan(p), 0.0, t)
        out[st] = float(np.nansum(p * t) * dt)
        revenue += np.nan_to_num(p * t)
        sales += np.nan_to_num(p * np.maximum(t, 0.0))
        traded += float(np.abs(t).sum() * dt)
        x += t
    cm = np.asarray(trades.get("continuous", np.zeros(n)), float)
    cc = np.asarray(trades.get("continuous_cash", np.zeros(n)), float)
    out["continuous"] = float(cc.sum())
    revenue += cc / dt
    sales += np.maximum(cc, 0.0) / dt
    traded += float(np.abs(cm).sum() * dt)
    x += cm
    q = np.zeros(n) if rebal is None else np.asarray(rebal, float)
    da = np.nan_to_num(act["da"].to_numpy())
    qp = da - np.sign(q) * spread
    if mic is not None:
        m = np.asarray(mic, float)
        qp = np.where(np.isnan(m), qp, m - np.sign(q) * slippage)
    out["rebalance"] = float((q * qp).sum() * dt)
    revenue += q * qp
    sales += np.maximum(q, 0.0) * qp
    traded += float(np.abs(q).sum() * dt)
    x += q
    d = np.zeros(n) if dev is None else np.asarray(dev, float)
    il, ish = (da, da) if imbalance is None else (np.where(np.isnan(imbalance[1]), da, imbalance[1]),
                                                   np.where(np.isnan(imbalance[0]), da, imbalance[0]))
    ip = np.where(d > 0, il, ish) * d
    out["imbalance"] = float(ip.sum() * dt)
    revenue += ip
    sales += np.where(d > 0, ip, 0.0)
    out["imbalance_mwh"] = float(np.abs(d).sum() * dt)
    x += d
    cap_up, cap_dn = act["cap_up"].to_numpy(), act["cap_dn"].to_numpy()
    r_up = np.where(np.isnan(cap_up), 0.0, r_up)
    r_dn = np.where(np.isnan(cap_dn), 0.0, r_dn)
    out["afrr_capacity"] = float(np.nansum(cap_up * r_up + cap_dn * r_dn) * dt)
    a_up, a_dn = activations(act, r_up, r_dn)
    e_up, e_dn = np.nan_to_num(act["e_up"].to_numpy()), np.nan_to_num(act["e_dn"].to_numpy())
    ch = np.maximum(-x, 0) + a_dn
    dis = np.maximum(x, 0) + a_up
    soc = np.empty(n + 1)
    soc[0] = soc0
    miss = np.zeros(n)
    short = np.zeros(n)
    used = 0.0
    for i in range(n):
        up, dn = offered(soc, i, bat, guard, guard_lag)
        if not up:
            dis[i] -= a_up[i]
            a_up[i] = 0.0
        if not dn:
            ch[i] -= a_dn[i]
            a_dn[i] = 0.0
        cut = 0.0
        if budget is not None and dis[i] * dt > budget - used + tol:
            cut = dis[i] - max(budget - used, 0.0) / dt
            dis[i] -= cut
        d0 = dis[i]
        soc[i + 1], ch[i], dis[i], miss[i] = _step(soc[i], ch[i], dis[i], bat, dt, tol)
        short[i] = (d0 - dis[i]) * dt + cut * dt
        miss[i] += cut * dt
        used += dis[i] * dt
    out["afrr_energy"] = float((e_up * a_up - e_dn * a_dn).sum() * dt)
    out["tax"] = -fees.ivpee * ivpee_base(sales if fees.gross else revenue, np.nan_to_num(cap_up), np.nan_to_num(cap_dn), r_up, r_dn,
                                          a_up, a_dn, e_up, e_dn, dt)
    out["degradation"] = -float((ch.sum() * bat.deg_c + dis.sum() * bat.deg_d) * dt)
    out["fees"] = -float(dis.sum() * dt * fees.toll_discharge + ch.sum() * dt * fees.toll_charge
                         + traded * fees.market)
    if imbalance is None:
        pen = -(miss * (np.abs(da) + penalty))
    else:
        long_ = miss - short
        ps = np.where(np.isnan(imbalance[0]), np.abs(da) + penalty, imbalance[0])
        pl = np.where(np.isnan(imbalance[1]), da, imbalance[1])
        lost = e_up * np.minimum(short, a_up * dt) - e_dn * np.minimum(long_, a_dn * dt)
        pen = -(short * ps - long_ * pl + lost)
    out["penalty"] = float(pen.sum())
    if detail is not None:
        afrr = (np.maximum(np.nan_to_num(cap_up), 0) * r_up + np.maximum(np.nan_to_num(cap_dn), 0) * r_dn
                + np.maximum(e_up, 0) * a_up + np.maximum(-e_dn, 0) * a_dn)
        for st in STAGES:
            t = np.where(np.isnan(act[st].to_numpy()), 0.0, np.asarray(trades.get(st, np.zeros(n)), float))
            detail[f"{st}_mw"] = t
            detail[f"{st}_price"] = act[st].to_numpy()
            detail[f"{st}_eur"] = np.nan_to_num(act[st].to_numpy() * t) * dt
        detail["continuous_mw"] = cm
        detail["continuous_eur"] = cc
        detail["rebalance_mw"] = q
        detail["rebalance_eur"] = q * qp * dt
        detail["imbalance_mw"] = d
        detail["imbalance_eur"] = ip * dt
        detail["afrr_eur"] = (np.nan_to_num(cap_up * r_up + cap_dn * r_dn) + e_up * a_up - e_dn * a_dn) * dt
        detail["tax"] = -fees.ivpee * (np.maximum(sales if fees.gross else revenue, 0) + np.nan_to_num(afrr)) * dt
        vol = np.abs(q) + np.abs(cm) + sum(np.abs(detail[f"{st}_mw"]) for st in STAGES)
        detail["fees"] = -(dis * fees.toll_discharge + ch * fees.toll_charge + vol * fees.market) * dt
        detail["wear"] = -(ch * bat.deg_c + dis * bat.deg_d) * dt
        detail["penalty"] = pen
        detail["charge_mw"] = ch
        detail["discharge_mw"] = dis
        detail["soc_end"] = soc[1:]
    out["profit"] = sum(out[k] for k in STAGES + ["continuous", "rebalance", "imbalance", "afrr_capacity", "afrr_energy", "degradation", "fees",
                                                 "tax", "penalty"])
    out["charge_mwh"] = float(ch.sum() * dt)
    out["discharge_mwh"] = float(dis.sum() * dt)
    out["cycles"] = out["discharge_mwh"] / bat.energy
    out["band_up_mw"] = float(r_up.mean())
    out["band_dn_mw"] = float(r_dn.mean())
    out["shortfall_mwh"] = float(miss.sum())
    out["rebalance_mwh"] = float(np.abs(q).sum() * dt)
    out["soc_start"] = float(soc0)
    out["soc_end"] = float(soc[-1])
    return out, soc


def orders(bids: pd.DataFrame, act: pd.DataFrame) -> pd.DataFrame:
    """Orders with their clearing price, accepted MW and whether they were price-taking for feasibility."""
    b = bids.copy()
    if "forced" not in b:
        b["forced"] = False
    b["forced"] = b["forced"].fillna(False).astype(bool)
    t = pd.DatetimeIndex(pd.to_datetime(b["delivery_start"], utc=True))
    p = np.full(len(b), np.nan)
    for m in b["market"].unique():
        if m in act:
            k = (b["market"] == m).to_numpy()
            p[k] = act[m].reindex(t[k]).to_numpy(float)
    side, price = b["side"].to_numpy(), b["price"].to_numpy(float)
    ok = np.where(side == "sell", price <= p, np.where(side == "buy", price >= p, False)) & ~np.isnan(p)
    b["clearing_price"] = p
    b["accepted_mw"] = np.where(np.isin(side, ["sell", "buy"]), np.where(ok, b["quantity_mw"], 0.0), np.nan)
    return b


class Simulator:
    """Runs the gate sequence of each delivery day for one strategy."""

    def __init__(self, md: MarketData, cfg: Config):
        self.md, self.cfg = md, cfg
        self.bat, self.fees = Battery.from_config(cfg), Fees.from_config(cfg)
        self.penalty = float(cfg["simulator"]["shortfall_penalty_eur_per_mwh"])
        self.tracking = bool(cfg["simulator"].get("soc_tracking", False))
        afrr = cfg.on("afrr")
        self.rcfg = cfg["simulator"].get("rebalance") or {}
        self.imb = cfg["simulator"].get("imbalance") or {}
        self.sign = imbalance_sign(cfg, Store(cfg.data_dir)) if cfg.on("imbalance") else None
        self.continuous = cfg.on("continuous") and (afrr or self.sign is not None)
        self.fix = cfg.on("continuous") and not self.continuous and bool(self.rcfg.get("repair", False))
        hard = str(cfg["simulator"].get("cycle_limit", "soft")) == "hard"
        self.budget = self.bat.max_cycles * self.bat.energy if hard else None
        g = (cfg["simulator"].get("energy_offer") or {}) if afrr else {}
        self.guard = float(g["guard_mwh"]) if g.get("guard_mwh") is not None else None
        self.guard_lag = int(g.get("lag_qh", 2))
        self.prev = None
        self.from_cleared = str(cfg["simulator"].get("soc_estimate", "plan")) == "cleared"
        self.depth = Depth(cfg, Store(cfg.data_dir))
        self.trader = ContinuousTrader(cfg, Store(cfg.data_dir), self.bat, self.fees)
        self.trader.md = self.md

    def soc_estimate(self, as_of: pd.Timestamp, fallback: float) -> float:
        """Start-of-day charge from the metered charge at the gate plus the rest of the previous day's plan or cleared trades."""
        if self.prev is None:
            return fallback
        idx, soc, plan = self.prev
        if plan is None or len(plan) != len(soc):
            return fallback
        k = int((idx < as_of).sum())
        return float(np.clip(soc[k] + plan[-1] - plan[k], self.bat.soc_min, self.bat.soc_max))

    def _imbalance(self, idx):
        if self.cfg["simulator"].get("shortfall_price", "fixed") != "imbalance":
            return None
        im = self.md.imb.loc[idx]
        return im["imb_short"].to_numpy(float), im["imb_long"].to_numpy(float)

    def _rebalance(self, idx, act, x, band, soc0, plans):
        r_up, r_dn = band if band is not None else (np.zeros(len(idx)), np.zeros(len(idx)))
        cap_up, cap_dn = act["cap_up"].to_numpy(), act["cap_dn"].to_numpy()
        r_up = np.where(np.isnan(cap_up), 0.0, r_up)
        r_dn = np.where(np.isnan(cap_dn), 0.0, r_dn)
        a_up, a_dn = activations(act, r_up, r_dn)
        sign = None if self.sign is None else self.sign.reindex(idx).fillna(0.0).to_numpy(float)
        dev = np.zeros(len(idx))
        q = rebalance(idx, x, a_up, a_dn, r_up, r_dn, soc0, plans, self.bat, self.rcfg, budget=self.budget,
                      guard=self.guard, guard_lag=self.guard_lag, sign=sign, imb=self.imb, dev_out=dev)
        return q, dev

    def open_after(self, idx: pd.DatetimeIndex, trades: dict) -> np.ndarray:
        """Quarter-hours still open in continuous trading after the last published result that set their position."""
        lead = pd.Timedelta(minutes=float(self.rcfg.get("lead_min", 60)))
        last = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns, UTC]")
        for st, t in trades.items():
            if st in STAGES and st in self.md.pubs:
                pub = pd.to_datetime(self.md.pubs.loc[idx, st], utc=True).where(np.abs(np.asarray(t, float)) > 0)
                last = last.where(last.notna() & (pub.isna() | (last >= pub)), pub)
        return (last.isna() | (idx >= last + lead)).to_numpy()

    def confirmed(self, idx: pd.DatetimeIndex, trades: dict, as_of: pd.Timestamp) -> bool:
        """Whether every earlier auction with a cleared trade had its result published before the gate."""
        for st, t in trades.items():
            if np.any(np.abs(t) > 0) and st in self.md.pubs:
                pub = self.md.pubs.loc[idx, st]
                if pub.notna().any() and pub.max() >= as_of:
                    return False
        return True

    def run_day(self, day: date, strategy, soc_plan: float, soc_actual: float):
        idx = self.md.index(day)
        act = self.md.day(day)
        n = len(idx)
        fixed, trades, band = {}, {}, None
        paid, curves_used = {}, {}
        fb0 = len(getattr(strategy, "fallback_gates", []))
        cont_mw, cont_cash, cont_orders = np.zeros(n), np.zeros(n), []
        prev = np.zeros(n)
        bids = []
        plans = []
        rebal = self.continuous and not strategy.perfect
        lead = pd.Timedelta(minutes=float(self.rcfg.get("lead_min", 60)))
        for gate in GATES:
            if not self.cfg.on("afrr" if gate == "afrr_capacity" else gate):
                if gate in STAGES:
                    trades[gate] = np.zeros(n)
                    fixed[gate] = prev.copy()
                continue
            as_of = market_time(self.cfg, gate, "gate", day)
            own = {}
            ctx_fixed = dict(fixed)
            if cont_mw.any() and ctx_fixed:
                last_st = [st for st in STAGES if st in ctx_fixed][-1]
                ctx_fixed[last_st] = ctx_fixed[last_st] + cont_mw
            if gate == "ida3" or strategy.perfect:
                soc0 = soc_actual
                if self.tracking and not strategy.perfect:
                    past = (idx < as_of)
                    own = {c: np.where(past, act[c].to_numpy(float), np.nan) for c in ("share_up", "share_dn")}
                if rebal and gate == "ida3" and fixed:
                    q = self._rebalance(idx, act, prev, band, soc_actual, plans)[0] * (idx < as_of + lead)
                    last = [st for st in STAGES if st in fixed][-1]
                    ctx_fixed[last] = fixed[last] + q
            else:
                soc0 = self.soc_estimate(as_of, soc_plan) if self.tracking else soc_plan
            ctx = Context(day=day, gate=gate, as_of=as_of, index=idx, soc0=soc0, fixed=ctx_fixed, band=band, own=own)
            strategy.plan_soc = None
            b = strategy.decide(ctx) if self.confirmed(idx, trades, as_of) else pd.DataFrame(columns=COLUMNS)
            if strategy.plan_soc is not None:
                plans.append((as_of, np.array(strategy.plan_soc, float)))
            if not b.empty:
                bids.append(b.assign(day=str(day), gate=gate))
            if gate == "afrr_capacity":
                band = (clear(b, act["cap_up"], "up"), clear(b, act["cap_dn"], "down"))
                continue
            t, paid[gate], curves_used[gate] = self.depth.clear(b, gate, day, act[gate])
            t = t * coverage(self.cfg, gate, idx)
            trades[gate] = t
            prev = prev + t
            fixed[gate] = prev.copy()
            if gate in ("ida2", "ida3") and self.trader.on:
                a = as_of + pd.Timedelta(minutes=30)
                z = market_time(self.cfg, "ida3", "gate", day) - pd.Timedelta(minutes=30) if gate == "ida2" else idx[-1]
                m, c, o = self.trader.trade(day, idx, prev + cont_mw, soc_actual, a, z, strategy.perfect,
                                            getattr(strategy, "mid_curve", None))
                cont_mw, cont_cash = cont_mw + m, cont_cash + c
                cont_orders += o
        if band is None:
            band = (np.zeros(n), np.zeros(n))
        q, dev = self._rebalance(idx, act, prev, band, soc_actual, plans) if rebal else (None, None)
        if q is None and self.fix:
            q = repair(prev + cont_mw, soc_actual, self.bat, self.open_after(idx, trades))
        detail = {}
        act = act.copy()
        for st, pp in paid.items():
            act[st] = pp
        trades["continuous"] = cont_mw
        trades["continuous_cash"] = cont_cash
        res, soc = settle(act, trades, band[0], band[1], soc_actual, self.bat, self.fees.on(day), self.penalty,
                          rebal=q, spread=float(self.rcfg.get("spread_eur_per_mwh", 0.0)), budget=self.budget,
                          mic=self.md.mic.loc[idx].to_numpy(float) if self.rcfg.get("price") == "mic" else None,
                          slippage=float(self.rcfg.get("mic_slippage_eur_per_mwh", 0.0)),
                          imbalance=self._imbalance(idx), guard=self.guard, guard_lag=self.guard_lag, dev=dev,
                          detail=detail)
        plan_soc = plans[-1][1] if plans else None
        if self.from_cleared:
            plan_soc = cleared_soc(prev + (0.0 if q is None else q) + (0.0 if dev is None else dev), soc_actual, self.bat)
        self.prev = (idx, soc, plan_soc)
        res["day"] = str(day)
        res["markets_held"] = ",".join(m for m in STAGES if act[m].notna().any())
        res["curves_used"] = ",".join(m for m, u in curves_used.items() if u)
        fb = list(getattr(strategy, "fallback_gates", []))[fb0:]
        res["fallbacks"] = len(fb)
        res["fallback_gates"] = ",".join(fb)
        plan_end = strategy.plan_end if getattr(strategy, "plan_end", None) is not None else self.bat.soc_target
        bids = orders(pd.concat(bids, ignore_index=True), act) if bids else pd.DataFrame()
        if cont_orders:
            co = pd.DataFrame(cont_orders).assign(market="continuous", gate="continuous", day=str(day), forced=False)
            co["accepted_mw"] = co["quantity_mw"]
            bids = pd.concat([bids, co.drop(columns="t")], ignore_index=True)
        self.dispatch = pd.DataFrame(detail, index=idx).rename_axis("delivery_start").reset_index().assign(day=str(day))
        return res, bids, res["soc_end"], plan_end
