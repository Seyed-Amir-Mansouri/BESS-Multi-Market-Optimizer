"""Market depth: clear the battery's orders on OMIE's aggregate curves, or cap them by cleared volume."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .bids import clear
from .config import Config
from .data.curves import CurveStore, reclear
from .data.store import Store


class Depth:
    """Fills and prices of the battery's auction orders given the depth of the real market."""

    def __init__(self, cfg: Config, store: Store):
        d = cfg["simulator"].get("depth") or {}
        self.mode = str(d.get("mode", "unlimited"))
        self.share = float(d.get("fallback_share", 0.01))
        self.cfg, self.store = cfg, store
        self.curves = CurveStore(cfg, store) if self.mode == "curves" else None
        self._month: dict = {}
        self._vol: dict = {}

    def _day_curves(self, market: str, day: date) -> pd.DataFrame:
        key = (market, day.replace(day=1))
        if key not in self._month:
            self._month[key] = self.curves.load(market, _month_days(day))
        c = self._month[key]
        return c[c["day"] == day]

    def volume(self, market: str, idx: pd.DatetimeIndex) -> np.ndarray:
        """Cleared volume per quarter-hour of an auction, NaN where unknown."""
        key = (market, idx[0])
        if key not in self._vol:
            s = self.store.load(series=f"{market}_cleared_mw", start=idx[0], end=idx[-1] + pd.Timedelta(minutes=15), qh=True)
            v = s.drop_duplicates("delivery_start", keep="last").set_index("delivery_start")["value"] if not s.empty else pd.Series(dtype=float)
            self._vol[key] = v.reindex(idx).to_numpy(float)
        return self._vol[key]

    def clear(self, bids: pd.DataFrame, market: str, day: date, price: pd.Series) -> tuple[np.ndarray, np.ndarray, bool]:
        """Net accepted MW (sell positive), the price each quarter-hour settles at, and whether curves were used."""
        idx = price.index
        base = clear(bids, price, "sell") - clear(bids, price, "buy")
        p = price.to_numpy(float).copy()
        if self.mode != "curves" or bids.empty:
            return base, p, False
        c = self._day_curves(market, day)
        b = bids[bids["side"].isin(["sell", "buy"])]
        if c.empty:
            vol = self.volume(market, idx) if market != "da" else np.full(len(idx), np.nan)
            cap = np.where(np.isnan(vol), np.inf, self.share * vol)
            return np.clip(base, -cap, cap), p, False
        res = int(c["resolution_min"].iloc[0])
        per = np.arange(1, len(idx) + 1) if res == 15 else np.arange(len(idx)) // 4 + 1
        t = pd.DatetimeIndex(pd.to_datetime(b["delivery_start"], utc=True))
        pos = idx.get_indexer(t)
        out = np.zeros(len(idx))
        groups = {k: g for k, g in c.groupby(["period", "side"])}
        for k in np.unique(per[pos[pos >= 0]]):
            rows = np.flatnonzero(per == k)
            first = rows[0]
            o = b[pos == first]
            sells = list(zip(o.loc[o["side"] == "sell", "price"], o.loc[o["side"] == "sell", "quantity_mw"]))
            buys = list(zip(o.loc[o["side"] == "buy", "price"], o.loc[o["side"] == "buy", "quantity_mw"]))
            sup, dem = groups.get((k, "V")), groups.get((k, "C"))
            if sup is None or dem is None or not (sells or buys):
                continue
            new, fs, fb = reclear(sup, dem, sells, buys, float(p[first]))
            out[rows] = sum(fs) - sum(fb)
            p[rows] = new
        return out, p, True


def _month_days(day: date) -> list:
    a = day.replace(day=1)
    b = (a + pd.Timedelta(days=32)).replace(day=1)
    return [d.date() for d in pd.date_range(a, b, freq="D", inclusive="left")]
