"""OMIE monthly archives: auction curves and unit-level cleared programs."""
from __future__ import annotations

import logging
from datetime import date

from ..config import Config
from .http import Http
from .store import Store

log = logging.getLogger(__name__)

SOURCE = "omie"
PARENTS = ("curva_pbc_uof", "curva_pibc_uof", "pibci")


def months(start: date, end: date) -> list[date]:
    """First day of every month from start to end."""
    out, m = [], start.replace(day=1)
    while m <= end:
        out.append(m)
        m = m.replace(year=m.year + 1, month=1) if m.month == 12 else m.replace(month=m.month + 1)
    return out


class ArchiveDownloader:
    """Download OMIE monthly zips and keep them zipped in the raw store."""

    def __init__(self, cfg: Config, store: Store, http: Http | None = None):
        self.cfg, self.store = cfg, store
        self.http = http or Http(cfg)

    def path(self, parent: str, month: date):
        d = self.store.raw_dir / SOURCE / parent
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{parent}_{month:%Y%m}.zip"

    def fetch(self, parent: str, month: date, force: bool = False) -> bool:
        path = self.path(parent, month)
        if path.exists() and not force:
            return True
        r = self.http.get(f"{self.cfg['omie']['base_url']}?parents={parent}&filename={path.name}")
        if r.status_code != 200 or not r.content.startswith(b"PK"):
            log.info("no archive %s (HTTP %s)", path.name, r.status_code)
            return False
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return True

    def download(self, start: date, end: date, parents=PARENTS, force: bool = False) -> dict:
        counts = {}
        for parent in parents:
            n = 0
            for m in months(start, end):
                n += self.fetch(parent, m, force)
            counts[parent] = n
            log.info("%s: %d monthly archives", parent, n)
        return counts
