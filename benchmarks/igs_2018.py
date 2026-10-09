"""Retrieve the exact public inputs used in the July 2018 positioning checks.

Network access is opt-in. A single directory can serve all benchmarks.
A changed upstream file is reported instead of replacing local data.
"""

from __future__ import annotations

import hashlib
import io
from ftplib import FTP
from pathlib import Path
from urllib.request import urlopen

DEFAULT_FOLDER = Path("~/.cache/rinexpy/2018-200")
STATIONS = (
    "ABMF",
    "ALGO",
    "ALIC",
    "AUCK",
    "BRUX",
    "CEBR",
    "IISC",
    "KOUR",
    "SUTH",
    "WTZR",
    "YELL",
    "ZIMM",
)
MET_STATIONS = ("ALIC", "IISC", "WTZR")
DAYS = range(197, 204)
_MANIFEST = Path(__file__).with_name("igs_2018.sha256")
_FILES = {
    name: checksum
    for checksum, name in (
        line.split() for line in _MANIFEST.read_text(encoding="ascii").splitlines()
    )
}


def gps_day(day: int) -> str:
    """Map a day of year near the observation week to GPS week and weekday."""
    week, weekday = divmod(day - 196, 7)
    return f"{2010 + week}{weekday}"


def _download(name: str) -> bytes:
    if name.endswith(".vmf3_g"):
        source = "https://vmf.geo.tuwien.ac.at/trop_products/GNSS/VMF3/VMF3_OP/daily/2018/"
        with urlopen(source + name, timeout=90) as response:
            return response.read()
    if name.endswith(".18I.Z") or name == "P1C11807.DCB.Z":
        source = "https://www.aiub.unibe.ch/download/CODE/2018/"
        with urlopen(source + name, timeout=90) as response:
            return response.read()
    if name == "igs14.atx":
        with urlopen("https://files.igs.org/pub/station/general/" + name, timeout=90) as response:
            return response.read()
    if name.endswith(".gz"):
        directory = f"/pub/rinex/2018/{name.split('_')[2][4:7]}/"
    elif name.endswith(".18m.Z"):
        directory = f"/pub/met/2018/{name[4:7]}/"
    else:
        week = name[6:10] if name.startswith("igs18p") else name[3:7]
        directory = f"/pub/products/{week}/"
    with FTP("garner.ucsd.edu", timeout=90) as server:
        server.login()
        content = io.BytesIO()
        server.retrbinary("RETR " + directory + name, content.write, blocksize=262144)
        return content.getvalue()


def product(folder: Path, name: str, download: bool) -> Path:
    """Return one checksum-verified file, allowing only registered filenames."""
    if name not in _FILES:
        raise ValueError(f"no reference checksum for {name}")
    path = folder.expanduser() / name
    exists = path.exists()
    if exists:
        raw = path.read_bytes()
    elif download:
        raw = _download(name)
    else:
        raise FileNotFoundError(f"{path} is missing, use --download to obtain it")
    if hashlib.sha256(raw).hexdigest() != _FILES[name]:
        raise ValueError(f"unexpected checksum for {name}")
    if not exists:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(raw)
    return path


def station_file(folder: Path, site: str, day: int, download: bool) -> Path:
    """Find a particular station day. Each tracked site uses a unique marker."""
    tag = f"_2018{day:03d}0000_"
    matches = [name for name in _FILES if name.startswith(site) and tag in name]
    if len(site) != 4 or len(matches) != 1:
        raise ValueError(f"no unique station product for {site} day {day}")
    return product(folder, matches[0], download)
