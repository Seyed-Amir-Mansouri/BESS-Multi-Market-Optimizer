"""OMIE aggregate auction curves and cleared volumes from the monthly archives."""
from __future__ import annotations

import io
import logging
import re
import zipfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..timeutils import local_midnight_utc
from .omie_archives import months
from .pubtime import market_time
from .store import Store

log = logging.getLogger(__name__)

SIMPLE = {"S", "N", ""}
COUNTRIES = {"MI", "ES"}
NAME_RE = re.compile(r"^curva_(?:pbc|pibc)_uof_(\d{8})(\d{1,2})?\.(\d+)$")
VOL_RE = re.compile(r"^pibci_(\d{8})(\d{2})\.(\d+)$")
COLUMNS = ["day", "market", "period", "resolution_min", "side", "price", "mw", "cum_start", "cleared_mw", "published_at"]


def _issued(text: str, tz: str) -> pd.Timestamp | None:
    m = re.search(r"Fecha Emisi\S*n\s*:\s*(\d{2}/\d{2}/\d{4})\s*-\s*(\d{2}:\d{2})", text[:400])
    if not m:
        return None
    return pd.Timestamp(datetime.strptime(" ".join(m.groups()), "%d/%m/%Y %H:%M")).tz_localize(tz).tz_convert("UTC")


def _period(p: pd.Series) -> tuple[np.ndarray, int]:
    """Period number from H1Q1 style or plain hour labels, with the resolution in minutes."""
    s = p.astype(str).str.strip()
    q = s.str.extract(r"^H(\d+)Q(\d)$")
    if q[0].notna().all():
        return ((q[0].astype(int) - 1) * 4 + q[1].astype(int)).to_numpy(), 15
    h = s.str.extract(r"^H?(\d+)$")[0].astype(int)
    return h.to_numpy(), 60


def parse_curve_file(text: str, tz: str) -> tuple[pd.DataFrame, pd.Timestamp | None, int]:
    """Steps of one curva_*_uof file: period, side, mw, price, status, kept for Spanish or Iberian simple orders."""
    issued = _issued(text, tz)
    lines = text.splitlines()
    head = next((i for i, l in enumerate(lines) if l.startswith(("Periodo;", "Hora;"))), None)
    if head is None:
        return pd.DataFrame(), issued, 15
    df = pd.read_csv(io.StringIO("\n".join(lines[head + 1:])), sep=";", header=None, dtype=str,
                     usecols=range(9) if lines[head].count(";") >= 9 else range(8))
    df = df.dropna(subset=[0, 4, 5])
    tip = df[8].fillna("").str.strip() if 8 in df else pd.Series("", index=df.index)
    df = df[df[2].str.strip().isin(COUNTRIES) & tip.isin(SIMPLE)]
    if df.empty:
        return pd.DataFrame(), issued, 15
    period, res = _period(df[0])
    num = lambda c: pd.to_numeric(df[c].str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    out = pd.DataFrame({"period": period, "side": df[4].str.strip().to_numpy(), "mw": num(5).to_numpy(),
                        "price": num(6).to_numpy(), "status": df[7].str.strip().to_numpy()})
    return out.dropna(subset=["mw", "price"]), issued, res


def aggregate(steps: pd.DataFrame, window_mw: float) -> pd.DataFrame:
    """Aggregate offered steps per period and side, keeping the part within window_mw of the cleared volume."""
    if steps.empty:
        return pd.DataFrame()
    cleared = steps[(steps["status"] == "C") & (steps["side"] == "V")].groupby("period")["mw"].sum()
    off = steps[steps["status"] == "O"].groupby(["period", "side", "price"], as_index=False)["mw"].sum()
    parts = []
    for (per, side), g in off.groupby(["period", "side"]):
        g = g.sort_values("price", ascending=(side == "V"))
        cum = g["mw"].cumsum().to_numpy()
        start = cum - g["mw"].to_numpy()
        q = float(cleared.get(per, 0.0))
        keep = (cum >= q - window_mw) & (start <= q + window_mw)
        parts.append(g[keep].assign(cum_start=start[keep], cleared_mw=q))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def parse_volume_file(text: str) -> pd.DataFrame:
    """Cleared volume per period from a pibci unit-program file: the larger of total sales and total purchases."""
    rows = [l.split(";") for l in text.splitlines()[1:] if l.count(";") >= 7]
    if not rows:
        return pd.DataFrame(columns=["period", "mw"])
    d = pd.DataFrame({"period": [int(r[3]) for r in rows], "mw": pd.to_numeric([r[6] for r in rows], errors="coerce")})
    return d.groupby("period")["mw"].agg(lambda s: max(s[s > 0].sum(), -s[s < 0].sum())).reset_index()


class CurveStore:
    """Compact aggregate curves per market and month, read back for re-clearing and price-impact estimates."""

    def __init__(self, cfg: Config, store: Store):
        self.cfg, self.store = cfg, store
        self.raw = store.raw_dir / "omie"
        self.dir = Path(cfg.data_dir) / "clean" / "omie_curves"
        self.window = float((cfg.raw.get("curves") or {}).get("window_mw", 200.0))

    def path(self, market: str, month: date) -> Path:
        return self.dir / f"{market}_{month:%Y%m}.parquet"

    def build_month(self, month: date, force: bool = False) -> dict:
        """Parse the month's DA and IDA curve archives into compact parquet files."""
        self.dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for parent in ("curva_pbc_uof", "curva_pibc_uof"):
            z = self.raw / parent / f"{parent}_{month:%Y%m}.zip"
            if not z.exists():
                continue
            frames = {}
            with zipfile.ZipFile(z) as zf:
                for name in sorted(zf.namelist()):
                    m = NAME_RE.match(Path(name).name)
                    if not m:
                        continue
                    market = "da" if m.group(2) is None else f"ida{int(m.group(2))}"
                    if not force and self.path(market, month).exists():
                        continue
                    steps, issued, res = parse_curve_file(zf.read(name).decode("latin-1"), self.cfg.tz)
                    agg = aggregate(steps, self.window)
                    if agg.empty:
                        continue
                    day = datetime.strptime(m.group(1), "%Y%m%d").date()
                    agg = agg.assign(day=day, market=market, resolution_min=res,
                                     published_at=issued if issued is not None else market_time(self.cfg, market, "results", day))
                    frames.setdefault(market, []).append(agg)
            for market, fr in frames.items():
                out = pd.concat(fr, ignore_index=True)[COLUMNS]
                out.to_parquet(self.path(market, month), index=False)
                counts[market] = counts.get(market, 0) + len(out)
        return counts

    def build(self, start: date, end: date, force: bool = False) -> dict:
        total = {}
        for m in months(start, end):
            for k, v in self.build_month(m, force).items():
                total[k] = total.get(k, 0) + v
            log.info("curves %s done", f"{m:%Y-%m}")
        return total

    def load(self, market: str, days: list[date]) -> pd.DataFrame:
        """Curves of a market for the given days."""
        fr = []
        for m in sorted({d.replace(day=1) for d in days}):
            p = self.path(market, m)
            if p.exists():
                fr.append(pd.read_parquet(p))
        if not fr:
            return pd.DataFrame(columns=COLUMNS)
        out = pd.concat(fr, ignore_index=True)
        return out[out["day"].isin(set(days))]

    def volumes(self, start: date, end: date) -> int:
        """Store cleared IDA volumes per quarter-hour as series ida<s>_cleared_mw."""
        recs = []
        for m in months(start, end):
            z = self.raw / "pibci" / f"pibci_{m:%Y%m}.zip"
            if not z.exists():
                continue
            with zipfile.ZipFile(z) as zf:
                for name in sorted(zf.namelist()):
                    mm = VOL_RE.match(Path(name).name)
                    if not mm:
                        continue
                    day = datetime.strptime(mm.group(1), "%Y%m%d").date()
                    market = f"ida{int(mm.group(2))}"
                    v = parse_volume_file(zf.read(name).decode("latin-1"))
                    if v.empty:
                        continue
                    res = 15 if v["period"].max() > 25 else 60
                    t0 = local_midnight_utc(day, self.cfg.tz)
                    start_t = pd.to_datetime(t0) + pd.to_timedelta((v["period"] - 1) * res, unit="min")
                    recs.append(pd.DataFrame({
                        "source": "omie", "dataset": "omie_pibci", "series": f"{market}_cleared_mw",
                        "delivery_start": start_t, "delivery_end": start_t + pd.Timedelta(minutes=res),
                        "resolution_min": res, "value": v["mw"].to_numpy(), "unit": "MW",
                        "published_at": market_time(self.cfg, market, "results", day), "pub_source": "rule",
                        "fetched_at": pd.Timestamp.now(tz="UTC")}))
        return self.store.write(pd.concat(recs, ignore_index=True)) if recs else 0


def _cum(price: np.ndarray, mw: np.ndarray, start: np.ndarray, supply: bool):
    """Cumulative market volume at a price, inclusive or strictly inside."""
    base = float(start.min()) if len(start) else 0.0
    top = start + mw

    def at(x: float, strict: bool = False) -> float:
        ok = (price < x if strict else price <= x) if supply else (price > x if strict else price >= x)
        return float(top[ok].max()) if ok.any() else base
    return at


def _own(orders: list, x: float, supply: bool, strict: bool = False) -> float:
    if supply:
        return float(sum(m for lim, m in orders if (lim < x if strict else lim <= x)))
    return float(sum(m for lim, m in orders if (lim > x if strict else lim >= x)))


def reclear(supply: pd.DataFrame, demand: pd.DataFrame, sells: list, buys: list, p0: float) -> tuple[float, list, list]:
    """New price and accepted MW of the battery's orders, moving from the published price p0 along the real curves."""
    if not (sells or buys) or np.isnan(p0):
        return float(p0), [0.0] * len(sells), [0.0] * len(buys)
    S = _cum(supply["price"].to_numpy(float), supply["mw"].to_numpy(float), supply["cum_start"].to_numpy(float), True)
    D = _cum(demand["price"].to_numpy(float), demand["mw"].to_numpy(float), demand["cum_start"].to_numpy(float), False)
    s0, d0 = S(p0), D(p0)

    def f(x: float, strict: bool = False) -> float:
        return (S(x, strict) - s0) - (D(x, strict) - d0) + _own(sells, x, True, strict) - _own(buys, x, False, strict)
    market = np.r_[supply["price"], demand["price"]].astype(float)
    own = np.array([o[0] for o in sells + buys], float)
    own = own[(own >= market.min()) & (own <= market.max())] if len(market) else own[:0]
    cand = np.unique(np.r_[market, own, [p0]])
    if f(p0) >= 0:
        lower = cand[cand <= p0][::-1]
        price = p0
        for x in lower:
            if f(x) >= 0:
                price = x
            else:
                break
    else:
        upper = cand[cand > p0]
        price = next((x for x in upper if f(x) >= 0), upper[-1] if len(upper) else p0)
    lo, hi = f(price, strict=True), f(price)
    share = 1.0 if hi <= lo else float(np.clip(-lo / (hi - lo), 0.0, 1.0))

    def fill(orders: list, below: bool) -> list:
        out = []
        for lim, m in orders:
            inside = lim < price if below else lim > price
            v = m if inside else (m * share if lim == price else 0.0)
            out.append(float(np.floor(v * 10 + 1e-9) / 10))
        return out
    return float(price), fill(sells, True), fill(buys, False)


def slopes(c: pd.DataFrame, price: pd.Series, test_mw: float = 20.0) -> pd.DataFrame:
    """Price move per MW of a test sale and a test purchase for every period of one day's curves."""
    rows = []
    res = int(c["resolution_min"].iloc[0]) if len(c) else 15
    for per, g in c.groupby("period"):
        i = (per - 1) if res == 15 else (per - 1) * 4
        if i >= len(price) or np.isnan(price.iloc[i]):
            continue
        p0 = float(price.iloc[i])
        sup, dem = g[g["side"] == "V"], g[g["side"] == "C"]
        ps = reclear(sup, dem, [(-1e4, test_mw)], [], p0)[0]
        pb = reclear(sup, dem, [], [(1e4, test_mw)], p0)[0]
        rows.append((int(per), res, max(p0 - ps, 0.0) / test_mw, max(pb - p0, 0.0) / test_mw))
    return pd.DataFrame(rows, columns=["period", "resolution_min", "k_sell", "k_buy"])


def build_slopes(cfg: Config, store: Store, start: date, end: date, test_mw: float = 20.0) -> int:
    """Impact slopes per market, day and period, saved next to the curves."""
    from ..market_simulator import MarketData
    cs = CurveStore(cfg, store)
    n = 0
    for m in months(start, end):
        days = [d.date() for d in pd.date_range(m, (pd.Timestamp(m) + pd.offsets.MonthEnd(0)), freq="D")]
        md = MarketData(store, cfg, days[0], days[-1])
        for market in ("da", "ida1", "ida2", "ida3"):
            out = cs.dir / f"slopes_{market}_{m:%Y%m}.parquet"
            c = cs.load(market, days)
            if c.empty or out.exists():
                continue
            parts = [slopes(c[c["day"] == d], md.day(d)[market], test_mw).assign(day=d) for d in days if (c["day"] == d).any()]
            parts = [p for p in parts if not p.empty]
            if parts:
                df = pd.concat(parts, ignore_index=True)
                df.to_parquet(out, index=False)
                n += len(df)
        log.info("slopes %s done", f"{m:%Y-%m}")
    return n
