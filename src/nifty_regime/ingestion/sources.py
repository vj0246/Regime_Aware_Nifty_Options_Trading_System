"""Where each raw file lives on the internet and on local disk."""

# This file never touches the internet. It only answers two questions:
# "what is the web address for this date?" and "where do I save that file?"

from __future__ import annotations  # type hints are just notes; Python does not evaluate them

from collections.abc import Callable  # the type name for "a function"
from dataclasses import dataclass  # builds simple data-holding classes for us
from datetime import date, datetime, timedelta, timezone  # dates and date arithmetic
from pathlib import Path  # file paths that work on any operating system
from urllib.parse import quote  # makes text safe inside a web address ("^" becomes "%5E")

# Legacy F&O bhavcopies end on 2024-07-05; UDiFF files start on 2024-07-08 (verified, no overlap day).
UDIFF_START = date(2024, 7, 8)

# strftime("%b") follows the OS locale, so month abbreviations are spelled out explicitly.
# On a non-English Windows, "%b" would give a different month name and break the address.
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")

_ARCHIVE = "https://nsearchives.nseindia.com"  # written once, reused below ("_" = private to this file)


# Address of the daily F&O file (all futures and options) for one date.
def fo_bhavcopy_url(d: date) -> str:
    if d >= UDIFF_START:  # new format era
        # {d:%Y%m%d} turns the date into 20250201
        return f"{_ARCHIVE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = _MONTHS[d.month - 1]  # lists start at 0, so January is position 0
    # old format era, for example .../2008/JAN/fo21JAN2008bhav.csv.zip
    return f"{_ARCHIVE}/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


# Address of the daily index file (Nifty 50 and India VIX). {d:%d%m%Y} gives 21122026.
def nse_index_close_url(d: date) -> str:
    return f"{_ARCHIVE}/content/indices/ind_close_all_{d:%d%m%Y}.csv"


# Yahoo gives a whole date range in one request, so this takes a start and an end.
def yahoo_chart_url(symbol: str, start: date, end: date) -> str:
    # Yahoo wants dates as "seconds since 1 January 1970" (called epoch time).
    def epoch(d: date) -> int:
        return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())

    return (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
        # +1 day so the end date itself is included; interval=1d means daily bars
        f"?period1={epoch(start)}&period2={epoch(end + timedelta(days=1))}&interval=1d"
    )


# Every zip file begins with these 4 bytes. Anything else is not a zip.
def _is_zip(content: bytes) -> bool:
    return content.startswith(b"PK\x03\x04")


def _is_csv(content: bytes) -> bool:
    # NSE answers some blocked requests with HTTP 200 and an HTML page; real CSVs never start with "<".
    # Trade-off: this is a quick check, not a full validation of the file.
    return bool(content.strip()) and not content.lstrip().startswith(b"<")


# Bundles everything the downloader needs to know about one source.
# Why: the download loop never has to ask "which source is this?".
@dataclass(frozen=True)  # frozen = cannot be changed after creation
class DailySource:
    name: str  # must match a key under `ranges:` in config/settings.yaml
    url_for: Callable[[date], str]  # a function: date in, address out
    is_valid: Callable[[bytes], bool]  # a function: downloaded bytes in, yes/no out

    # Where to save the file, for example data/raw/fo_bhavcopy/2008/fo21JAN2008bhav.csv.zip
    def local_path(self, raw_root: Path, d: date) -> Path:
        filename = self.url_for(d).rsplit("/", 1)[1]  # the text after the last "/" in the address
        return raw_root / self.name / f"{d:%Y}" / filename  # one folder per source, then per year


# The two day-by-day sources.
FO_BHAVCOPY = DailySource("fo_bhavcopy", fo_bhavcopy_url, _is_zip)
NSE_INDEX_CLOSE = DailySource("nse_index_close", nse_index_close_url, _is_csv)
DAILY_SOURCES = {s.name: s for s in (FO_BHAVCOPY, NSE_INDEX_CLOSE)}  # look up a source by its name

YAHOO_SYMBOLS = ("^INDIAVIX", "^NSEI")  # India VIX and Nifty 50 on Yahoo
