"""Command-line interface."""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

import pandas as pd

from .config import load_config, secret

log = logging.getLogger("bess")

SOURCES = ["omie", "mic", "esios", "entsoe", "weather", "fuels"]
PROBES = {
    "omie": "https://www.omie.es/es/file-download?parents=marginalpdbc&filename=marginalpdbc_20250101.1",
    "esios": "https://api.esios.ree.es/indicators",
    "entsoe": "https://web-api.tp.entsoe.eu/api",
    "weather": "https://previous-runs-api.open-meteo.com/v1/forecast?latitude=40.4&longitude=-3.7&hourly=temperature_2m_previous_day1&past_days=1&forecast_days=1",
}


def _store(cfg):
    from .data.store import Store
    return Store(cfg.data_dir)


def _dates(cfg, args):
    start = date.fromisoformat(args.start) if getattr(args, "start", None) else cfg.data_start()
    end = date.fromisoformat(args.end) if getattr(args, "end", None) else cfg.data_end()
    return start, end


def cmd_check_network(cfg, args):
    from .data.http import check_reachable
    ok_all = True
    for name, url in PROBES.items():
        ok, msg = check_reachable(url)
        ok_all &= ok
        print(f"{name:8s} {'OK ' if ok else 'FAIL'}  {msg}")
    for src, var in (("esios", "ESIOS_API_KEY"), ("entsoe", "ENTSOE_API_KEY")):
        print(f"{var:15s} {'set' if secret(src) else 'NOT SET'}")
    return 0 if ok_all else 1


def cmd_download(cfg, args):
    store = _store(cfg)
    start, end = _dates(cfg, args)
    sources = SOURCES if args.source == "all" else [args.source]
    rc = 0
    for src in sources:
        print(f"== {src}: {start} .. {end}")
        try:
            if src == "omie":
                from .data.omie import OmieDownloader
                counts = OmieDownloader(cfg, store).download(start, end, force=args.force)
            elif src == "mic":
                from .data.mic import MicDownloader
                counts = MicDownloader(cfg, store).download(start, end, force=args.force)
            elif src == "archives":
                from .data.omie_archives import ArchiveDownloader
                counts = ArchiveDownloader(cfg, store).download(start, end, force=args.force)
            elif src == "esios":
                from .data.esios import EsiosClient
                client = EsiosClient(cfg, store)
                client.catalog()
                counts = client.download(start, end, force=args.force)
            elif src == "entsoe":
                from .data.entsoe import EntsoeDownloader
                counts = EntsoeDownloader(cfg, store).download(start, end, force=args.force)
            elif src == "fuels":
                from .data.fuels import FuelDownloader
                counts = FuelDownloader(cfg, store).download(start, end, force=args.force)
            else:
                from .data.weather import WeatherDownloader
                counts = WeatherDownloader(cfg, store).download(start, end, force=args.force)
            for k, v in counts.items():
                print(f"   {k:32s} {v:>10,} rows in store")
        except Exception as e:
            log.error("%s download failed: %s", src, e)
            rc = 1
    return rc


def cmd_parse(cfg, args):
    store = _store(cfg)
    start, end = _dates(cfg, args)
    sources = SOURCES if args.source == "all" else [args.source]
    for src in sources:
        if src == "omie":
            from .data.omie import OmieDownloader
            counts = OmieDownloader(cfg, store).parse(start, end)
        elif src == "esios":
            from .data.esios import EsiosClient
            counts = EsiosClient(cfg, store, offline=True).parse(start, end)
        elif src == "entsoe":
            from .data.entsoe import EntsoeDownloader
            counts = EntsoeDownloader(cfg, store, offline=True).parse()
        elif src == "fuels":
            from .data.fuels import FuelDownloader
            counts = FuelDownloader(cfg, store, offline=True).download(start, end)
        else:
            from .data.weather import WeatherDownloader
            counts = WeatherDownloader(cfg, store).parse()
        for k, v in counts.items():
            print(f"{src:8s} {k:32s} {v:>10,}")
    return 0


def cmd_curves(cfg, args):
    from .data.curves import CurveStore
    start, end = _dates(cfg, args)
    cs = CurveStore(cfg, _store(cfg))
    for k, v in cs.build(start, end, force=args.force).items():
        print(f"   {k:10s} {v:>12,} curve steps")
    print(f"   volumes    {cs.volumes(start, end):>12,} rows in store")
    from .data.curves import build_slopes
    print(f"   slopes     {build_slopes(cfg, _store(cfg), start, end):>12,} rows")
    return 0


def cmd_gap(cfg, args):
    from .backtest import gap_split, load_results
    t = args.tag
    r = gap_split(load_results(cfg, args.strategy, t), load_results(cfg, "pf", t),
                  load_results(cfg, "pf", f"{t}_auctions"), load_results(cfg, "pf", f"{t}_dafix"))
    for k, v in r.items():
        print(f"{k:18s} {v:>14,.0f}")
    return 0


def cmd_fill(cfg, args):
    from .data.fill import run_fill
    out = run_fill(_store(cfg), cfg)
    fills, unavailable = out["fills"], out["unavailable"]
    print(f"filled days: {len(fills)}")
    if not fills.empty:
        print(fills.to_string(index=False))
    print(f"values outside physical limits replaced: {out['clipped']}")
    print("unavailable days per market:")
    print(unavailable.groupby("market").size().to_string() if not unavailable.empty else "none")
    return 0


def _strategies(arg):
    return ["pf", "det", "ml", "sto"] if not arg or arg == "all" else [arg]


def _print_compare(results):
    from .backtest import compare, dropped, monthly
    fmt = lambda x: f"{x:,.1f}"
    print(compare(results).to_string(index=False, float_format=fmt))
    print(monthly(results).to_string(float_format=fmt))
    d = dropped(results)
    if not d.empty:
        print(d.to_string(index=False))


def cmd_backtest(cfg, args):
    from .backtest import run, test_set
    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None
    windows = test_set(cfg, args.set) if args.set else None
    results = {}
    for name in _strategies(args.strategy):
        out = run(cfg, _store(cfg), name, start, end, windows=windows, tag=args.tag or args.set)
        kept = out[~out["excluded"]]
        fb = f", {int(out['fallbacks'].sum())} fallbacks" if "fallbacks" in out else ""
        print(f"{name}: {len(out)} days, profit {kept['profit'].sum():,.0f} EUR excluding {int(out['excluded'].sum())} days{fb}")
        results[name] = out
    if len(results) > 1:
        _print_compare(results)
    return 0


def cmd_live(cfg, args):
    from datetime import timedelta

    from .backtest import end_cols, run
    from .forecast import train_once
    from .market_simulator import MarketData
    store = _store(cfg)
    md = MarketData(store, cfg, cfg.data_end() - timedelta(days=60), cfg.data_end())
    end = date.fromisoformat(args.end) if args.end else md.last_day(end_cols(cfg))
    start = end - timedelta(days=args.days - 1)
    print(f"training on days before {start - timedelta(days=int(cfg['forecast']['embargo_days']))}, testing {start} .. {end}")
    _, live = train_once(cfg, store, start, end, log=log.info)
    results = {}
    for name in _strategies(args.strategy):
        out = run(live, store, name, start, end, tag="live")
        print(f"{name}: {len(out)} days, profit {out.loc[~out['excluded'], 'profit'].sum():,.0f} EUR")
        results[name] = out
    _print_compare(results)
    return 0


def cmd_forecast(cfg, args):
    from .forecast import accuracy, walk_forward
    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None
    q = [float(x) for x in cfg["forecast"]["quantile_levels"]] if args.quantiles else None
    out = walk_forward(cfg, _store(cfg), start, end, args.target or None, log=log.info, quantiles=q)
    if q:
        from .forecast import quantile_scores
        print(quantile_scores(out).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    else:
        print(accuracy(out).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    return 0


def cmd_report(cfg, args):
    from .report import build_backtest_report
    path = build_backtest_report(cfg, args.out or (cfg.report_dir / "backtest.html"))
    print(f"report written: {path}")
    return 0


def cmd_esios_catalog(cfg, args):
    from .data.esios import EsiosClient, strip_accents
    store = _store(cfg)
    cat = store.read_events("esios_catalog")
    if cat.empty or args.refresh:
        cat = EsiosClient(cfg, store).catalog()
    if args.search:
        words = [strip_accents(w) for w in args.search.split()]
        names = cat["name"].astype(str).map(strip_accents)
        cat = cat[names.map(lambda n: all(w in n for w in words))]
    with pd.option_context("display.max_rows", 500, "display.max_colwidth", 110, "display.width", 200):
        print(cat[["id", "name"]].sort_values("id").to_string(index=False))
    return 0


def cmd_calendar(cfg, args):
    from .data.calendar_es import build_calendar
    store = _store(cfg)
    start, end = _dates(cfg, args)
    cal = build_calendar(cfg, start, end)
    cal["day"] = cal["day"].astype(str)
    n = store.write_events("calendar", cal, key=["day"])
    print(f"calendar: {n} days stored; holidays in range:")
    print(cal[cal["is_holiday"]][["day", "holiday"]].to_string(index=False))
    return 0


def cmd_timeline(cfg, args):
    from .data import timeline
    store = _store(cfg)
    print(timeline.gate_schedule(cfg, date.today()).to_string(index=False))
    avail = timeline.gate_availability(store, cfg)
    if avail.empty:
        print("\nstore is empty - nothing to place on the timeline yet")
        return 0
    store.write_events("gate_availability", avail)
    piv = avail.pivot(index="series", columns="gate", values="horizon_h_median")
    print("\nmedian data reach at each gate (hours from D 00:00 local; +24 = all of D known):")
    print(piv[[g for g in timeline.GATES if g in piv.columns]].round(1).to_string())
    return 0


def _esios_client_or_none(cfg, store):
    if not secret("esios"):
        return None
    try:
        from .data.esios import EsiosClient
        return EsiosClient(cfg, store)
    except Exception:
        return None


def cmd_verify(cfg, args):
    from .data.verify import run_verifications
    store = _store(cfg)
    client = None if args.offline else _esios_client_or_none(cfg, store)
    ver = run_verifications(store, cfg, client)
    with pd.option_context("display.max_rows", 500, "display.max_colwidth", 120, "display.width", 250):
        print(ver[["item", "status", "finding"]].to_string(index=False))
    return 0


def cmd_quality(cfg, args):
    from .report import build_quality_report
    store = _store(cfg)
    out = args.out or (cfg.report_dir / "data_quality.html")
    client = None if args.offline else _esios_client_or_none(cfg, store)
    path = build_quality_report(store, cfg, out, client)
    print(f"report written: {path}")
    return 0


def cmd_status(cfg, args):
    from .data.timeline import series_summary
    store = _store(cfg)
    print(f"store: {store.root}")
    s = series_summary(store)
    if s.empty:
        print("empty")
        return 0
    with pd.option_context("display.max_rows", 500, "display.width", 250):
        print(s[["source", "series", "unit", "first_delivery", "last_delivery", "n_records", "resolutions_min"]].to_string(index=False))
    return 0


def cmd_export_duckdb(cfg, args):
    store = _store(cfg)
    path = store.export_duckdb(args.path or (cfg.data_dir / "bess.duckdb"))
    print(f"DuckDB file with views `records` and `events_*`: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bess", description="Spanish multi-market BESS optimization tool")
    p.add_argument("--config", help="YAML file merged over the default config")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-network", help="probe the data hosts").set_defaults(fn=cmd_check_network)

    d = sub.add_parser("download", help="download and clean data")
    d.add_argument("source", nargs="?", default="all", choices=SOURCES + ["archives", "all"])
    d.add_argument("--start"); d.add_argument("--end")
    d.add_argument("--force", action="store_true", help="re-download files already cached")
    d.set_defaults(fn=cmd_download)

    pa = sub.add_parser("parse", help="rebuild clean records from cached raw files")
    pa.add_argument("source", nargs="?", default="all", choices=SOURCES + ["all"])
    pa.add_argument("--start"); pa.add_argument("--end")
    pa.set_defaults(fn=cmd_parse)

    cu = sub.add_parser("curves", help="build compact auction curves and cleared volumes from OMIE archives")
    cu.add_argument("--start"); cu.add_argument("--end")
    cu.add_argument("--force", action="store_true")
    cu.set_defaults(fn=cmd_curves)

    gp = sub.add_parser("gap", help="split the gap to foresight using runs tagged T, T_auctions and T_dafix")
    gp.add_argument("--tag", required=True)
    gp.add_argument("--strategy", default="sto")
    gp.set_defaults(fn=cmd_gap)

    sub.add_parser("fill", help="fill gaps and list unavailable market days").set_defaults(fn=cmd_fill)

    bt = sub.add_parser("backtest", help="run the chronological backtest")
    bt.add_argument("--strategy", default="all", choices=["pf", "det", "ml", "sto", "hyb", "all"])
    bt.add_argument("--start"); bt.add_argument("--end")
    bt.add_argument("--set", help="named test set of windows from backtest.sets, such as quick")
    bt.add_argument("--tag", help="name added to the result files; default the test set name")
    bt.set_defaults(fn=cmd_backtest)

    lv = sub.add_parser("live", help="train once on all earlier data and test the last days")
    lv.add_argument("--days", type=int, default=14)
    lv.add_argument("--end", help="last test day; default the last day with all markets")
    lv.add_argument("--strategy", default="all", choices=["pf", "det", "ml", "sto", "hyb", "all"])
    lv.set_defaults(fn=cmd_live)

    f = sub.add_parser("forecast", help="walk-forward LightGBM forecasts")
    f.add_argument("--target", action="append")
    f.add_argument("--start"); f.add_argument("--end")
    f.add_argument("--quantiles", action="store_true", help="train the quantile models of forecast.quantile_levels")
    f.set_defaults(fn=cmd_forecast)

    r = sub.add_parser("report", help="write the HTML backtest report")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_report)

    c = sub.add_parser("esios-catalog", help="list/search eSIOS indicators")
    c.add_argument("--search"); c.add_argument("--refresh", action="store_true")
    c.set_defaults(fn=cmd_esios_catalog)

    ca = sub.add_parser("calendar", help="build the calendar table")
    ca.add_argument("--start"); ca.add_argument("--end")
    ca.set_defaults(fn=cmd_calendar)

    sub.add_parser("timeline", help="publication-time timeline per gate").set_defaults(fn=cmd_timeline)

    v = sub.add_parser("verify", help="Phase-1 verifications")
    v.add_argument("--offline", action="store_true", help="do not query eSIOS metadata")
    v.set_defaults(fn=cmd_verify)

    q = sub.add_parser("quality", help="write the HTML data quality report")
    q.add_argument("--out"); q.add_argument("--offline", action="store_true")
    q.set_defaults(fn=cmd_quality)

    sub.add_parser("status", help="store contents").set_defaults(fn=cmd_status)

    e = sub.add_parser("export-duckdb", help="write a persistent DuckDB file with views")
    e.add_argument("path", nargs="?")
    e.set_defaults(fn=cmd_export_duckdb)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    return args.fn(cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())
