"""Perfect foresight: actual prices and activations of the whole day."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from ..bids import price_taking
from ..market_simulator import Context
from ..optim import next_day_value
from .common import Strategy


class PerfectForesight(Strategy):
    name = "pf"
    perfect = True

    def decide(self, ctx: Context):
        """Re-plan at every gate from the positions actually cleared, on the day's actual prices."""
        if ctx.gate == "da" and self.da_from is not None:
            return self.fixed_da(ctx)
        act = self.md.day(ctx.day)
        v = {c: act[c].to_numpy(dtype=float) for c in act.columns}
        self.plan = self.solve(ctx, v)
        return self.bids(ctx, self.plan)

    @property
    def da_from(self):
        """Dispatch file of a strategy whose day-ahead position this foresight must keep, for the gap split."""
        p = (self.cfg.raw.get("perfect_foresight") or {}).get("da_from")
        if p and not hasattr(self, "_da"):
            d = pd.read_parquet(p)
            self._da = d.set_index(pd.to_datetime(d["delivery_start"], utc=True))["da_mw"]
        return getattr(self, "_da", None) if p else None

    def fixed_da(self, ctx: Context):
        q = self.da_from.reindex(ctx.index).fillna(0.0).to_numpy(float)
        return price_taking("da", ctx.index, q, self.cfg["markets"]["da"]["price_limits"])

    def end_curve(self, ctx: Context, v: dict) -> tuple | None:
        """Exact value of the charge left at midnight from the next day's actual day-ahead prices, as in a two-day solve that commits the first day."""
        sim = self.cfg["simulator"]
        if sim.get("end_of_day", "target") != "curve":
            return None
        if getattr(self, "_next", (None,))[0] == ctx.day:
            return self._next[1]
        nxt = self.md.day(ctx.day + timedelta(days=1))
        da = nxt["da"].to_numpy(float) if len(nxt) else np.array([np.nan])
        if not np.isfinite(da).any():
            da = np.asarray(v["da"], float)
        if not np.isfinite(da).any():
            return None
        da = np.where(np.isnan(da), np.nanmean(da), da)
        pts = int((self.cfg.raw.get("perfect_foresight") or {}).get("end_curve_points") or sim.get("end_curve_points", 5))
        socs = np.linspace(self.bat.soc_min, self.bat.soc_max, pts)
        self._next = (ctx.day, (socs, next_day_value(da, self.bat, self.fees.on(ctx.day), socs)))
        return self._next[1]
