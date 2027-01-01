from dataclasses import dataclass, field
from datetime import date

from nifty_regime.config import Scraper
from nifty_regime.ingestion.audit import DownloadAudit
from nifty_regime.ingestion.download import calendar_days, download_range
from nifty_regime.ingestion.http_client import FetchResult, FetchStatus, PoliteClient
from nifty_regime.ingestion.sources import FO_BHAVCOPY, fo_bhavcopy_url

ZIP_BYTES = b"PK\x03\x04 fake zip body"


# ---------- URL rules ----------

def test_fo_url_switches_format_at_udiff_cutover():
    assert fo_bhavcopy_url(date(2024, 7, 5)).endswith("/DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip")
    assert fo_bhavcopy_url(date(2024, 7, 8)).endswith("/content/fo/BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip")


def test_weekend_days_are_requested_because_nse_holds_special_sessions():
    # 2025-02-01 (Union Budget) was a Saturday trading session.
    assert list(calendar_days(date(2025, 1, 31), date(2025, 2, 3))) == [
        date(2025, 1, 31), date(2025, 2, 1), date(2025, 2, 2), date(2025, 2, 3)
    ]


# ---------- resumable download loop ----------

@dataclass
class FakeFetcher:
    """Stands in for the network: returns canned results per URL and records every call."""

    ok_dates: set[date]
    calls: list[str] = field(default_factory=list)
    payload: bytes = ZIP_BYTES

    def get(self, url: str) -> FetchResult:
        self.calls.append(url)
        if any(url == fo_bhavcopy_url(d) for d in self.ok_dates):
            return FetchResult(FetchStatus.OK, self.payload)
        return FetchResult(FetchStatus.NOT_FOUND, detail="HTTP 404")


def _run(tmp_path, fetcher, start, end, today):
    audit = DownloadAudit(tmp_path / "audit.csv")
    counts = download_range(
        FO_BHAVCOPY, start, end, client=fetcher, audit=audit, raw_root=tmp_path / "raw", today=today
    )
    return counts, audit


def test_second_run_fetches_nothing_once_everything_is_final(tmp_path):
    ok = {date(2017, 1, 2), date(2017, 1, 3)}
    first = FakeFetcher(ok_dates=ok)
    counts, _ = _run(tmp_path, first, date(2017, 1, 2), date(2017, 1, 4), today=date(2026, 12, 22))
    assert counts == {"OK": 2, "NOT_FOUND": 1}
    assert FO_BHAVCOPY.local_path(tmp_path / "raw", date(2017, 1, 2)).read_bytes() == ZIP_BYTES

    second = FakeFetcher(ok_dates=ok)
    _run(tmp_path, second, date(2017, 1, 2), date(2017, 1, 4), today=date(2026, 12, 22))
    assert second.calls == []


def test_recent_404_is_retried_because_file_may_not_be_published_yet(tmp_path):
    today = date(2026, 12, 22)
    _run(tmp_path, FakeFetcher(ok_dates=set()), today, today, today=today)
    again = FakeFetcher(ok_dates={today})
    counts, _ = _run(tmp_path, again, today, today, today=today)
    assert counts == {"OK": 1}


def test_html_block_page_with_http_200_is_marked_failed_and_not_saved(tmp_path):
    d = date(2017, 1, 2)
    fetcher = FakeFetcher(ok_dates={d}, payload=b"<!DOCTYPE html><html>Access Denied</html>")
    counts, audit = _run(tmp_path, fetcher, d, d, today=date(2026, 12, 22))
    assert counts == {"FAILED": 1}
    assert audit.latest_status("fo_bhavcopy") == {d: "FAILED"}
    assert not FO_BHAVCOPY.local_path(tmp_path / "raw", d).exists()


# ---------- HTTP retry policy ----------

@dataclass
class FakeResponse:
    status_code: int
    content: bytes = b""


@dataclass
class FakeSession:
    codes: list[int]
    headers: dict = field(default_factory=dict)
    n_calls: int = 0

    def get(self, url, timeout):
        code = self.codes[min(self.n_calls, len(self.codes) - 1)]
        self.n_calls += 1
        return FakeResponse(code, ZIP_BYTES if code == 200 else b"")


def _client(session, max_retries=2):
    cfg = Scraper(min_sleep_s=0.01, max_sleep_s=0.01, max_retries=max_retries, timeout_s=1.0)
    return PoliteClient(cfg, session=session, sleep=lambda seconds: None)


def test_throttling_is_retried_until_success():
    session = FakeSession([429, 403, 200])
    assert _client(session).get("https://x").status == FetchStatus.OK
    assert session.n_calls == 3


def test_gives_up_after_max_retries():
    session = FakeSession([503])
    result = _client(session, max_retries=2).get("https://x")
    assert (result.status, result.detail, session.n_calls) == (FetchStatus.FAILED, "HTTP 503", 3)


def test_404_is_final_and_not_retried():
    session = FakeSession([404])
    assert _client(session).get("https://x").status == FetchStatus.NOT_FOUND
    assert session.n_calls == 1
