"""Market depth: clear the battery's orders on OMIE's aggregate curves, or cap them by cleared volume."""
from __future__ import annotations

from datetime import date, timedelta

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


class Slopes:
    """Price-impact slopes for planning: the median of earlier days, or the day itself for perfect foresight."""

    def __init__(self, cfg: Config, store: Store):
        d = cfg["simulator"].get("depth") or {}
        self.on = str(d.get("mode", "unlimited")) == "curves" and bool(d.get("plan_impact", True))
        self.window = int(d.get("impact_window_days", 28))
        self.dir = CurveStore(cfg, store).dir
        self._cache: dict = {}
        self._pub: dict = {}

    def _published(self, market: str, m: date) -> pd.Series:
        """Latest issue time of each day's curve file in a month."""
        key = (market, m)
        if key not in self._pub:
            p = self.dir / f"{market}_{m:%Y%m}.parquet"
            x = pd.read_parquet(p, columns=["day", "published_at"]) if p.exists() else pd.DataFrame(columns=["day", "published_at"])
            self._pub[key] = pd.to_datetime(x.groupby("day")["published_at"].max(), utc=True) if len(x) else pd.Series(dtype="datetime64[ns, UTC]")
        return self._pub[key]

    def _month(self, market: str, m: date) -> pd.DataFrame:
        key = (market, m)
        if key not in self._cache:
            p = self.dir / f"slopes_{market}_{m:%Y%m}.parquet"
            self._cache[key] = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["day", "period", "resolution_min", "k_sell", "k_buy"])
        return self._cache[key]

    def _days(self, market: str, days: list) -> pd.DataFrame:
        fr = [self._month(market, m) for m in sorted({d.replace(day=1) for d in days})]
        fr = [f for f in fr if not f.empty]
        if not fr:
            return pd.DataFrame()
        x = pd.concat(fr, ignore_index=True)
        return x[x["day"].isin(set(days))]

    def get(self, market: str, day: date, n: int, perfect: bool, as_of: pd.Timestamp | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Sell and buy slopes per quarter-hour from curves issued before as_of, or None when no curves are known."""
        if not self.on:
            return None
        days = [day] if perfect else [day - timedelta(days=i) for i in range(1, self.window + 1)]
        days = [d if isinstance(d, date) else d.date() for d in days]
        if as_of is not None and not perfect:
            pub = {}
            for m in sorted({d.replace(day=1) for d in days}):
                s = self._published(market, m)
                pub.update({(k if isinstance(k, date) else pd.Timestamp(k).date()): t for k, t in s.items()})
            days = [d for d in days if d in pub and pub[d] < as_of]
        x = self._days(market, days)
        if x.empty:
            return None
        hourly = x["resolution_min"].to_numpy() == 60
        base = np.where(hourly, (x["period"].to_numpy() - 1) * 4, x["period"].to_numpy() - 1)
        reps = np.where(hourly, 4, 1)
        qh = np.repeat(base, reps) + np.concatenate([np.arange(r) for r in reps])
        out = []
        for col in ("k_sell", "k_buy"):
            k = np.zeros(n)
            med = pd.Series(np.repeat(x[col].to_numpy(float), reps)).groupby(qh).median()
            ok = (med.index >= 0) & (med.index < n)
            k[med.index[ok].astype(int)] = med.to_numpy()[ok]
            out.append(k)
        return out[0], out[1]
