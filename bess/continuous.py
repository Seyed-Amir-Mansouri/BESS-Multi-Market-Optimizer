"""Profit-seeking trading in the continuous intraday market against OMIE's trade tape."""
from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .battery import Battery, Fees
from .config import Config
from .data.mic import parse_trades
from .data.store import Store

QH = pd.Timedelta(minutes=15)


class Tape:
    """Trades of the continuous market by match time, read from the monthly OMIE archives."""

    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.dir = store.raw_dir / "omie" / "trades"
        self._month: dict = {}

    def _load(self, m: date) -> pd.DataFrame:
        if m not in self._month:
            p = self.dir / f"trades_{m:%Y%m}.zip"
            fr = []
            if p.exists():
                with zipfile.ZipFile(p) as z:
                    for n in sorted(z.namelist()):
                        t = parse_trades(z.read(n).decode("latin-1"), self.cfg.tz)
                        if not t.empty:
                            fr.append(t)
            self._month[m] = pd.concat(fr, ignore_index=True).sort_values("t") if fr else pd.DataFrame(
                columns=["start", "end", "t", "price", "mwh"])
        return self._month[m]

    def window(self, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
        """Trades matched in [t0, t1)."""
        months = {pd.Timestamp(t0).tz_convert(self.cfg.tz).date().replace(day=1),
                  pd.Timestamp(t1).tz_convert(self.cfg.tz).date().replace(day=1)}
        fr = [self._load(m) for m in sorted(months)]
        x = pd.concat(fr, ignore_index=True) if len(fr) > 1 else fr[0]
        return x[(x["t"] >= t0) & (x["t"] < t1)]


class ContinuousTrader:
    """Every step minutes, limit orders on contracts delivering within the horizon, filled from the tape."""

    def __init__(self, cfg: Config, store: Store, bat: Battery, fees: Fees):
        c = cfg["simulator"].get("continuous_trading") or {}
        self.on = cfg.on("continuous") and bool(c.get("enabled", True))
        self.step = pd.Timedelta(minutes=float(c.get("step_min", 30)))
        self.horizon = pd.Timedelta(hours=float(c.get("horizon_h", 4)))
        self.close = pd.Timedelta(hours=float(c.get("close_h", 1)))
        self.lookback = pd.Timedelta(hours=float(c.get("lookback_h", 1)))
        self.slip = float(c.get("slippage_eur_per_mwh", 2.0))
        self.share = float(c.get("volume_share", 0.01))
        self.qh_from = pd.Timestamp(str(c.get("quarter_hour_contracts_from", "2026-09-23")))
        self.reference = str(c.get("reference", "trades"))
        self.spread_days = int(c.get("spread_days", 14))
        self.md = None
        self._spreads: dict = {}
        self.cfg, self.bat, self.fees = cfg, bat, fees
        self.tape = Tape(cfg, store) if self.on else None

    def _contracts(self, day: date, idx: pd.DatetimeIndex) -> list:
        """Contracts as index positions: quarter-hours when the tape trades them or after the switch date, else hours."""
        w = self.tape.window(idx[0] - pd.Timedelta(hours=12), idx[0])
        qh = (w["end"] - w["start"] == QH).mean() > 0.5 if len(w) else pd.Timestamp(day) >= self.qh_from
        if qh:
            return [np.array([i]) for i in range(len(idx))]
        hours = idx.floor("h")
        return [np.flatnonzero(hours == h) for h in hours.unique()]

    def _soc(self, net: np.ndarray, soc0: float) -> np.ndarray:
        b, dt = self.bat, 0.25
        s = np.empty(len(net) + 1)
        s[0] = soc0
        for i, y in enumerate(net):
            s[i + 1] = s[i] - (y * dt / b.eta_d if y > 0 else y * dt * b.eta_c)
        return s

    def _auction(self, idx: pd.DatetimeIndex, as_of: pd.Timestamp | None = None) -> np.ndarray:
        """Latest auction price per quarter-hour among the results published before as_of."""
        v, pub = self.md.values.loc[idx], self.md.pubs.loc[idx]
        p = np.full(len(idx), np.nan)
        for st in ("da", "ida1", "ida2", "ida3"):
            q = v[st].to_numpy(float)
            if as_of is not None:
                q = np.where((pub[st] < as_of).to_numpy(), q, np.nan)
            p = np.where(np.isnan(q), p, q)
        return p

    def spread(self, day: date) -> np.ndarray:
        """Median continuous minus auction price per local hour over days 2 to spread_days + 1 before delivery."""
        if day in self._spreads:
            return self._spreads[day]
        rows = []
        for i in range(2, self.spread_days + 2):
            d = day - timedelta(days=i)
            idx = self.md.index(d)
            if not len(idx):
                continue
            w = self.tape.window(idx[0] - self.horizon, idx[-1] + QH)
            w = w[(w["start"] >= idx[0]) & (w["start"] <= idx[-1]) & (w["t"] >= w["start"] - self.horizon)]
            if w.empty:
                continue
            vw = (w["price"] * w["mwh"]).groupby(w["start"]).sum() / w["mwh"].groupby(w["start"]).sum()
            a = pd.Series(self._auction(idx), index=idx).reindex(vw.index)
            s = (vw - a).dropna()
            rows.append(pd.Series(s.to_numpy(), index=s.index.tz_convert(self.cfg.tz).hour))
        out = np.zeros(24)
        if rows:
            m = pd.concat(rows).groupby(level=0).median()
            out[m.index.to_numpy(int)] = m.to_numpy()
        self._spreads[day] = out
        return out

    @staticmethod
    def _marginal(curve: tuple | None, soc: float) -> tuple[float, float]:
        """Value per stored MWh of the charge left at midnight just below and just above a charge level."""
        if curve is None:
            return 0.0, np.inf
        xs, vs = (np.asarray(a, float) for a in curve)
        k = np.diff(vs) / np.diff(xs)
        i = int(np.clip(np.searchsorted(xs, soc, side="left") - 1, 0, len(k) - 1))
        j = int(np.clip(np.searchsorted(xs, soc, side="right") - 1, 0, len(k) - 1))
        return float(k[i]), float(k[j])

    def trade(self, day: date, idx: pd.DatetimeIndex, net: np.ndarray, soc0: float, start: pd.Timestamp,
              end: pd.Timestamp, perfect: bool = False, end_curve: tuple | None = None) -> tuple[np.ndarray, np.ndarray, list]:
        """Continuous trades from start to end, never selling below or buying above the value of charge kept past midnight."""
        n = len(idx)
        mw, cash, orders = np.zeros(n), np.zeros(n), []
        if not self.on:
            return mw, cash, orders
        b, f, dt = self.bat, self.fees.on(day), 0.25
        tax = f.ivpee if f.gross else 0.0
        cost_s = b.deg_d + f.toll_discharge + f.market
        cost_b = b.deg_c + f.toll_charge + f.market
        contracts = self._contracts(day, idx)
        fc = auc = None
        if self.reference == "forecast" and not perfect and self.md is not None:
            fc, auc = self.spread(day), self._auction(idx, pd.Timestamp(start))
        t = pd.Timestamp(start)
        while t <= end:
            live = [c for c in contracts if t + self.close <= idx[c[0]] < t + self.horizon]
            if not live:
                t += self.step
                continue
            nxt = t + self.step
            seen = self.tape.window(t - self.lookback, t)
            later = self.tape.window(t, min(nxt, idx[live[-1][0]] - self.close))
            ref = {}
            for k, c in enumerate(live):
                a, z = idx[c[0]], idx[c[-1]] + QH
                if perfect:
                    w = self.tape.window(t, a - self.close)
                    w = w[(w["start"] == a) & (w["end"] == z)]
                else:
                    w = seen[(seen["start"] == a) & (seen["end"] == z)]
                if len(w):
                    ref[k] = float((w["price"] * w["mwh"]).sum() / w["mwh"].sum())
                elif fc is not None and np.isfinite(auc[c]).all():
                    ref[k] = float(auc[c].mean() + fc[idx[c[0]].tz_convert(self.cfg.tz).hour])
            if len(ref) < 2:
                t = nxt
                continue
            value = float(np.median(list(ref.values())))
            cur = net + mw
            for k, c in enumerate(live):
                if k not in ref:
                    continue
                below, above = self._marginal(end_curve, float(self._soc(cur, soc0)[-1]))
                sell_lim = (max(value, below / b.eta_d) + cost_s) / max(1.0 - tax, 1e-6)
                buy_lim = min(value * b.eta_c * b.eta_d * (1.0 - tax) - cost_b - cost_s, above * b.eta_c - cost_b)
                a, z = idx[c[0]], idx[c[-1]] + QH
                tr = later[(later["start"] == a) & (later["end"] == z)]
                side = "sell" if ref[k] > sell_lim else "buy" if ref[k] < buy_lim else None
                if side is None or tr.empty:
                    continue
                lim = sell_lim if side == "sell" else buy_lim
                hit = tr[tr["price"] >= lim + self.slip] if side == "sell" else tr[tr["price"] <= lim - self.slip]
                cap = self.share * float(hit["mwh"].sum()) / (len(c) * dt)
                soc = self._soc(cur, soc0)
                first = c[0]
                if side == "sell":
                    room = min(b.power - cur[c].max(), (soc[first:].min() - b.soc_min) * b.eta_d / (len(c) * dt))
                else:
                    room = min(b.power + cur[c].min(), (b.soc_max - soc[first:].max()) / (b.eta_c * len(c) * dt))
                q = float(np.floor(max(min(cap, room), 0.0) * 10) / 10)
                orders.append({"t": t, "delivery_start": a, "side": side, "price": round(lim, 2),
                               "quantity_mw": q if q > 0 else 0.0, "reference": ref[k]})
                if q <= 0:
                    continue
                sgn = 1.0 if side == "sell" else -1.0
                mw[c] += sgn * q
                cash[c] += sgn * q * lim * dt
                cur = net + mw
            t = nxt
        return mw, cash, orders
