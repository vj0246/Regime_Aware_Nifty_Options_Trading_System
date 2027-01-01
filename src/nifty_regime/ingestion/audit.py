"""Append-only CSV log of every download attempt. It is what makes multi-hour downloads resumable."""

# This is the downloader's memory. It lives in logs/download_audit.csv.

from __future__ import annotations  # type hints are just notes; Python does not evaluate them

import csv  # reads and writes comma-separated files
from datetime import date, datetime, timezone  # dates and timestamps
from pathlib import Path  # file paths

FIELDS = ("utc_timestamp", "source", "date", "status", "bytes", "detail")  # the column names


class DownloadAudit:
    # Runs once when the object is created: make sure the log file exists.
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)  # create the logs folder if missing
        if not path.exists():  # brand new log: write the header row
            # newline="" stops Windows from adding blank lines between rows
            with path.open("w", newline="", encoding="utf-8") as f:  # "w" = write a new file
                csv.writer(f).writerow(FIELDS)

    # Add one line describing one download attempt. Old lines are never changed.
    def record(self, source: str, d: date, status: str, n_bytes: int = 0, detail: str = "") -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")  # when it happened, in UTC
        # One open/append/close per row: a crash or Ctrl+C loses at most the file in flight.
        # Trade-off: slower than keeping the file open, but that is tiny next to the download waits.
        with self.path.open("a", newline="", encoding="utf-8") as f:  # "a" = append to the end
            csv.writer(f).writerow((now, source, d.isoformat(), status, n_bytes, detail))

    def latest_status(self, source: str) -> dict[date, str]:
        """Most recent status per date. Rows are chronological, so later rows overwrite earlier ones."""
        latest: dict[date, str] = {}  # date -> status
        with self.path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):  # each row arrives as {column name: value}
                if row["source"] == source:  # only rows for the source we are downloading
                    latest[date.fromisoformat(row["date"])] = row["status"]  # newer row wins
        return latest
