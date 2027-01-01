"""Polite HTTP client for public archives: browser headers, jittered pauses, retry with backoff."""

# One job: fetch one web address politely and report what happened.

from __future__ import annotations  # type hints are just notes; Python does not evaluate them

import logging  # prints progress and warning messages
import random  # random wait times
import time  # time.sleep pauses the program
from collections.abc import Callable  # the type name for "a function"
from dataclasses import dataclass  # builds simple data-holding classes for us
from enum import StrEnum  # a fixed list of allowed text values

import requests  # the library that talks to websites

from nifty_regime.config import Scraper  # wait times and retry count from settings.yaml

log = logging.getLogger(__name__)  # a logger named after this file

# Extra information sent with every request, so we look like a normal browser.
# NSE rejects obvious scripts. Trade-off: this makes a slow, considerate pace all the more important.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Referer": "https://www.nseindia.com/",  # "I came from the NSE site"
    "Accept": "*/*",  # "any kind of file is fine"
}

# 403/429 are how NSE throttles; 5xx are transient server errors. Anything else is not worth retrying.
RETRYABLE_STATUS = frozenset({403, 429, 500, 502, 503, 504})
MAX_BACKOFF_S = 300.0  # never wait more than 5 minutes between tries


# The only three outcomes of a fetch. A typo like FetchStatus.OKK fails immediately.
class FetchStatus(StrEnum):
    OK = "OK"
    NOT_FOUND = "NOT_FOUND"  # HTTP 404: holiday, weekend, or not published yet
    FAILED = "FAILED"


# What get() hands back.
@dataclass(frozen=True)
class FetchResult:
    status: FetchStatus  # which of the three outcomes
    content: bytes = b""  # the file itself, when status is OK
    detail: str = ""  # the reason, when status is not OK


class PoliteClient:
    def __init__(
        self,
        cfg: Scraper,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,  # tests pass a "do not wait" function here
    ) -> None:
        self._cfg = cfg
        self._session = session or requests.Session()  # a Session reuses one connection: faster
        self._session.headers.update(HEADERS)  # attach the headers to every request
        self._sleep = sleep

    def get(self, url: str) -> FetchResult:
        detail = ""  # remembers the most recent error
        attempts = self._cfg.max_retries + 1  # the first try plus the retries
        for attempt in range(1, attempts + 1):  # 1, 2, 3, ...
            # Random pause before every try, so we do not hammer the server at a fixed rhythm.
            self._sleep(random.uniform(self._cfg.min_sleep_s, self._cfg.max_sleep_s))
            try:
                resp = self._session.get(url, timeout=self._cfg.timeout_s)  # ask; give up if silent too long
            except requests.RequestException as exc:  # network problem (Wi-Fi drop, timeout)
                detail = f"{type(exc).__name__}: {exc}"  # note why, then fall through to retry
            else:  # runs only when there was no network problem
                if resp.status_code == 200:  # 200 = success
                    return FetchResult(FetchStatus.OK, resp.content)
                if resp.status_code == 404:  # no such file: retrying cannot help
                    return FetchResult(FetchStatus.NOT_FOUND, detail="HTTP 404")
                detail = f"HTTP {resp.status_code}"
                if resp.status_code not in RETRYABLE_STATUS:
                    break  # leave the loop: this error will not fix itself
            if attempt < attempts:  # no point waiting after the last try
                # Exponential backoff: 5, 10, 20, 40, 80 seconds, capped at MAX_BACKOFF_S.
                # Trade-off: kind to the server, but one bad date can cost a few minutes.
                backoff = min(5.0 * 2 ** (attempt - 1), MAX_BACKOFF_S)
                log.warning("attempt %d/%d failed (%s) for %s; retrying in %.0fs", attempt, attempts, detail, url, backoff)
                self._sleep(backoff)
        return FetchResult(FetchStatus.FAILED, detail=detail)  # every attempt failed
