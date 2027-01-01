"""Resumable bulk downloader for raw files. Re-running it only fetches what is still missing.

Usage:
    uv run python -m nifty_regime.ingestion.download fo_bhavcopy
    uv run python -m nifty_regime.ingestion.download nse_index_close --start 2013-01-01 --end 2013-01-31
    uv run python -m nifty_regime.ingestion.download yahoo_close
"""

# The manager: it uses the other three files to do the actual download.
#   sources.py     -> what address, where to save.
#   http_client.py -> fetch it politely
#   audit.py       -> remember what happened

from __future__ import annotations  # type hints are just notes; Python does not evaluate them

import argparse  # reads the words you type after the command
import logging  # prints progress messages
from collections import Counter  # a dictionary that counts things
from collections.abc import Iterator  # type name for "produces items one at a time"
from datetime import date, timedelta  # dates and date arithmetic
from pathlib import Path  # file paths
from typing import Protocol  # describes "any object that has these methods"

from nifty_regime.config import load_settings  # reads config/settings.yaml
from nifty_regime.ingestion.audit import DownloadAudit
from nifty_regime.ingestion.http_client import FetchResult, FetchStatus, PoliteClient
from nifty_regime.ingestion.sources import DAILY_SOURCES, YAHOO_SYMBOLS, DailySource, yahoo_chart_url

log = logging.getLogger(__name__)  # a logger named after this file

# A 404 for a recent date may only mean "not published yet", so only older 404s are treated as final.
NOT_FOUND_IS_FINAL_AFTER = timedelta(days=7)


# Anything with a get(url) method counts as a Fetcher: the real client, or a fake one in tests.
class Fetcher(Protocol):
    def get(self, url: str) -> FetchResult: ...


# Produces every date from start to end, one at a time.
def calendar_days(start: date, end: date) -> Iterator[date]:
    # Weekends are included: NSE holds some special sessions (Budget day, Muhurat) on them.
    # Trade-off: thousands of extra requests that mostly return "not found", once.
    d = start
    while d <= end:
        yield d  # hand out this date, pause here until the next one is asked for
        d += timedelta(days=1)  # move to the next day


# Should this date be skipped?
def is_done(status: str | None, d: date, today: date) -> bool:
    if status == FetchStatus.OK:  # we already have the file
        return True
    # "not found" counts as finished only when the date is old enough
    return status == FetchStatus.NOT_FOUND and today - d > NOT_FOUND_IS_FINAL_AFTER


# Save the file safely and return its size.
def write_atomic(path: Path, content: bytes) -> int:
    # Write under a temporary name, then rename: a crash never leaves a half-written file under the real name.
    path.parent.mkdir(parents=True, exist_ok=True)  # create the year folder if missing
    tmp = path.with_name(path.name + ".part")  # temporary name, for example file.zip.part
    tmp.write_bytes(content)  # write everything to the temporary file
    tmp.replace(path)  # rename to the real name in one step
    return len(content)


# The main loop for the two day-by-day sources.
def download_range(
    source: DailySource,
    start: date,
    end: date,
    *,  # everything after this must be passed by name, which prevents mix-ups
    client: Fetcher,
    audit: DownloadAudit,
    raw_root: Path,
    today: date,  # passed in, not read from the clock, so tests can pick any "today"
) -> Counter[str]:
    latest = audit.latest_status(source.name)  # what happened last time, per date
    # keep only the dates that are not finished yet: this line is the "resume" feature
    todo = [d for d in calendar_days(start, end) if not is_done(latest.get(d), d, today)]
    log.info("%s: %d days left to fetch in %s..%s", source.name, len(todo), start, end)

    counts: Counter[str] = Counter()  # how many OK / NOT_FOUND / FAILED in this run
    for i, d in enumerate(todo, start=1):  # i = 1, 2, 3 ... for the progress message
        result = client.get(source.url_for(d))  # build the address and fetch it
        status, detail, n_bytes = result.status, result.detail, 0
        # the server said "success", but is it really the file and not an error page?
        if status == FetchStatus.OK and not source.is_valid(result.content):
            status, detail = FetchStatus.FAILED, "HTTP 200 but payload is not a valid file"
        if status == FetchStatus.OK:
            n_bytes = write_atomic(source.local_path(raw_root, d), result.content)  # save it
        # record AFTER saving: if we crash in between, the date is simply fetched again
        audit.record(source.name, d, status, n_bytes, detail)
        counts[status.value] += 1
        if i % 50 == 0 or i == len(todo):  # progress line every 50 dates and at the end
            log.info("%s: %d/%d %s (last %s)", source.name, i, len(todo), dict(counts), d)
    return counts


# Yahoo: one request per symbol returns the whole history.
def download_yahoo(
    symbol: str, start: date, end: date, *, client: Fetcher, audit: DownloadAudit, raw_root: Path
) -> FetchStatus:
    result = client.get(yahoo_chart_url(symbol, start, end))
    status, detail, n_bytes = result.status, result.detail, 0
    # a good Yahoo answer is JSON that starts exactly like this
    if status == FetchStatus.OK and not result.content.startswith(b'{"chart":{"result":[{'):
        status, detail = FetchStatus.FAILED, "HTTP 200 but unexpected Yahoo payload"
    if status == FetchStatus.OK:
        # lstrip("^") removes the "^" so the file is INDIAVIX.json
        n_bytes = write_atomic(raw_root / "yahoo_close" / f"{symbol.lstrip('^')}.json", result.content)
    audit.record(f"yahoo_close:{symbol}", end, status, n_bytes, detail)
    log.info("yahoo %s: %s (%d bytes) %s", symbol, status, n_bytes, detail)
    return status


# Runs when you type the command. Returns 0 for success, 1 if something failed.
def main(argv: list[str] | None = None) -> int:
    # --- read what you typed ---
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=[*DAILY_SOURCES, "yahoo_close"])  # which source
    parser.add_argument("--start", type=date.fromisoformat, help="default: ranges.<source>.start in settings.yaml")
    parser.add_argument("--end", type=date.fromisoformat, help="default: ranges.<source>.end in settings.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # --- set things up ---
    settings = load_settings()
    rng = getattr(settings.ranges, args.source)  # the date range for this source
    start, end = args.start or rng.start, args.end or rng.end  # your dates win over the defaults
    raw_root = settings.paths.data_root / "raw"
    audit = DownloadAudit(settings.paths.logs_root / "download_audit.csv")
    client = PoliteClient(settings.scraper)

    # --- download ---
    if args.source == "yahoo_close":
        statuses = [
            download_yahoo(s, start, end, client=client, audit=audit, raw_root=raw_root) for s in YAHOO_SYMBOLS
        ]
        return 0 if all(s == FetchStatus.OK for s in statuses) else 1

    counts = download_range(
        DAILY_SOURCES[args.source], start, end, client=client, audit=audit, raw_root=raw_root, today=date.today()
    )
    if counts[FetchStatus.FAILED]:
        log.warning("%d dates FAILED; re-run the same command to retry only those", counts[FetchStatus.FAILED])
        return 1
    return 0


# "if this file was run directly (not imported), call main()"
if __name__ == "__main__":
    raise SystemExit(main())
