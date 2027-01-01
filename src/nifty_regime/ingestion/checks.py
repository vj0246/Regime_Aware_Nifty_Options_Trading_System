"""Data checks (SPEC 2.3). Run after stack.py:

    uv run python -m nifty_regime.ingestion.checks

Every check returns (passed, message). The program ends with an error if any check fails,
so a later step can never silently use bad data.
"""

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from nifty_regime.config import load_settings

# --- known flaws in NSE's own files. Listed here by date so nothing new can hide behind them ---
DUPLICATE_DAYS = [date(2003, 10, 1)]  # one contract listed twice with different values
EXPIRED_ROW_DAYS = [date(2002, 9, 27), date(2005, 7, 29), date(2008, 11, 28)]  # yesterday's expiry still listed
MAX_TRADED_PAIRS_WITHOUT_LOT = 3  # turnover too odd to give a lot size
# holidays with a one-hour ceremonial (Diwali) session: a file exists, but expiry treats the day as closed
SPECIAL_SESSION_HOLIDAYS = {date(2025, 10, 21)}

TUESDAY_FROM = date(2025, 9, 1)  # NIFTY expiry moved from Thursday to Tuesday
FIRST_NEW_FILE = date(2024, 7, 8)
VIX_OVERLAP_FROM = date(2013, 1, 1)

Result = tuple[bool, str]


# ---------------------------------------------------------------- 1. row checks
def unique_contracts(fo: pl.DataFrame) -> Result:
    key = ["TradDt", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp"]
    repeated = fo.filter(pl.struct(key).is_duplicated() & ~pl.col("TradDt").is_in(DUPLICATE_DAYS))
    return repeated.height == 0, f"{repeated.height} unexpected duplicate rows"


def no_expired_rows(fo: pl.DataFrame) -> Result:
    bad = fo.filter((pl.col("XpryDt") < pl.col("TradDt")) & ~pl.col("TradDt").is_in(EXPIRED_ROW_DAYS))
    return bad.height == 0, f"{bad.height} unexpected rows for expired contracts"


def no_negative_values(fo: pl.DataFrame) -> Result:
    bad = fo.filter((pl.col("ClsPric") < 0) | (pl.col("SttlmPric") < 0) | (pl.col("OpnIntrst") < 0))
    return bad.height == 0, f"{bad.height} rows with a negative price or open interest"


# ---------------------------------------------------------------- 2. rule checks
def tuesday_expiries(fo: pl.DataFrame) -> Result:
    """Expiry is a Tuesday, or the last trading day before a Tuesday holiday."""
    trading_days = set(fo["TradDt"].to_list()) - SPECIAL_SESSION_HOLIDAYS
    last_day = max(trading_days)
    # only rows traded after the switch: older rows may carry an expiry date that was later moved
    expiries = fo.filter(pl.col("TradDt") >= TUESDAY_FROM)["XpryDt"].unique().to_list()

    wrong = []
    for expiry in sorted(expiries):
        if expiry.weekday() == 1 or expiry > last_day:  # Tuesday, or too far ahead to know the holidays
            continue
        tuesday = expiry + timedelta(days=(1 - expiry.weekday()) % 7)
        days_up_to_tuesday = {expiry + timedelta(days=n) for n in range(1, (tuesday - expiry).days + 1)}
        if days_up_to_tuesday & trading_days:  # the market was open later, so this was not a holiday shift
            wrong.append(str(expiry))
    return not wrong, f"non-Tuesday expiries without a holiday reason: {wrong or 'none'}"


def traded_rows_have_lot(fo: pl.DataFrame) -> Result:
    missing = fo.filter((pl.col("TtlTradgVol") > 0) & pl.col("NewBrdLotQty").is_null())
    pairs = missing.select("TradDt", "XpryDt").unique().height
    return pairs <= MAX_TRADED_PAIRS_WITHOUT_LOT, f"{pairs} traded date-expiry pairs without a lot size"


def format_switch_is_smooth(fo: pl.DataFrame) -> Result:
    """The jump from the last old file to the first new one should look like an ordinary day."""
    daily = (
        fo.filter(pl.col("TradDt").dt.year() == FIRST_NEW_FILE.year)
        .group_by("TradDt")
        .agg(rows=pl.len(), volume=pl.col("TtlTradgVol").sum(), open_interest=pl.col("OpnIntrst").sum())
        .sort("TradDt")
    )
    notes, passed = [], True
    for name in ("rows", "volume", "open_interest"):
        change = daily.select("TradDt", size=pl.col(name).log().diff().abs()).drop_nulls()
        limit = change["size"].quantile(0.99)  # only 1 day in 100 moves more than this
        at_switch = change.filter(pl.col("TradDt") == FIRST_NEW_FILE)["size"].item()
        passed = passed and at_switch <= limit
        notes.append(f"{name} {at_switch:.2f} (limit {limit:.2f})")
    return passed, "log change at the switch: " + ", ".join(notes)


# ---------------------------------------------------------------- 3. outside checks
def read_index_closes(folder: Path) -> pl.DataFrame:
    """NIFTY and India VIX closing values from NSE's daily index files."""
    names = {"s&p cnx nifty": "nifty", "cnx nifty": "nifty", "nifty 50": "nifty", "india vix": "vix"}
    rows = []
    for path in sorted(folder.glob("*/*.csv")):
        day = datetime.strptime(path.stem[-8:], "%d%m%Y").date()  # ind_close_all_01012026
        table = pl.read_csv(path, infer_schema=False, truncate_ragged_lines=True)
        for name, close in table.select("Index Name", "Closing Index Value").iter_rows():
            short = names.get((name or "").strip().lower())
            if short:
                rows.append({"TradDt": day, "index": short, "close": float(close)})
    return pl.DataFrame(rows)


def underlying_matches_index(fo: pl.DataFrame, index: pl.DataFrame) -> Result:
    """The index level inside the new files equals NSE's official NIFTY close."""
    ours = fo.filter(pl.col("UndrlygPric").is_not_null()).group_by("TradDt").agg(pl.col("UndrlygPric").first())
    both = ours.join(index.filter(pl.col("index") == "nifty"), on="TradDt")
    gap = both.select(((pl.col("UndrlygPric") / pl.col("close") - 1).abs()).alias("gap"), "TradDt")
    bad = gap.filter(pl.col("gap") > 0.0001).sort("gap", descending=True)
    worst = [(str(d), f"{g:.3%}") for g, d in bad.head(3).iter_rows()]
    return bad.height == 0, f"{bad.height} of {both.height} days differ by more than 0.01% {worst or ''}"


def futures_follow_index(fo: pl.DataFrame, index: pl.DataFrame) -> Result:
    """Daily returns of the nearest NIFTY future move with the index."""
    futures = (
        fo.filter(pl.col("FinInstrmTp") == "IDF")
        .sort("XpryDt", "TradDt")
        # return of the SAME contract against its own previous day, so a roll never creates a fake jump
        .with_columns(ret=(pl.col("ClsPric") / pl.col("ClsPric").shift(1) - 1).over("XpryDt"))
        .sort("TradDt", "XpryDt")
        .unique("TradDt", keep="first", maintain_order=True)  # keep the nearest expiry
        .select("TradDt", "ret")
    )
    # a few days have no index file. A return is only valid if both sides start from the same previous day
    days = fo.select("TradDt").unique().sort("TradDt").with_columns(previous=pl.col("TradDt").shift(1))
    spot = (
        index.filter(pl.col("index") == "nifty")
        .sort("TradDt")
        .with_columns(
            index_previous=pl.col("TradDt").shift(1),
            index_ret=pl.col("close") / pl.col("close").shift(1) - 1,
        )
        .join(days, on="TradDt")
        .filter(pl.col("index_previous") == pl.col("previous"))
        .select("TradDt", "index_ret")
    )
    both = futures.join(spot, on="TradDt").filter(pl.col("TradDt") >= VIX_OVERLAP_FROM).drop_nulls()
    correlation = both.select(pl.corr("ret", "index_ret")).item()
    tracking_error = (both["ret"] - both["index_ret"]).std() * 252**0.5
    message = f"correlation {correlation:.4f} over {both.height} days, tracking error {tracking_error:.2%} a year"
    return correlation > 0.99, message


def yahoo_vix_matches_nse(yahoo_file: Path, index: pl.DataFrame) -> Result:
    """Decides whether Yahoo's pre-2013 India VIX may be used at all."""
    result = json.loads(yahoo_file.read_text(encoding="utf-8"))["chart"]["result"][0]
    india = timezone(timedelta(hours=5, minutes=30))
    closes = result["indicators"]["quote"][0]["close"]
    yahoo = pl.DataFrame(
        {"TradDt": [datetime.fromtimestamp(t, india).date() for t in result["timestamp"]], "yahoo": closes}
    ).drop_nulls()
    both = yahoo.join(index.filter(pl.col("index") == "vix"), on="TradDt")
    both = both.filter(pl.col("TradDt") >= VIX_OVERLAP_FROM)
    share = both.select(((pl.col("yahoo") / pl.col("close") - 1).abs() < 0.005).mean()).item()
    return share >= 0.99, f"{share:.2%} of {both.height} days agree within 0.5% (needs 99%)"


# ---------------------------------------------------------------- run everything
def main() -> int:
    root = load_settings().paths.data_root
    needed = ["TradDt", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp", "ClsPric", "SttlmPric"]
    needed += ["OpnIntrst", "TtlTradgVol", "NewBrdLotQty", "UndrlygPric"]
    fo = pl.scan_parquet(root / "parquet" / "fo_nifty" / "*" / "*.parquet", hive_partitioning=False)
    fo = fo.select(needed).collect()
    index = read_index_closes(root / "raw" / "nse_index_close")

    checks = {
        "no duplicate contracts": unique_contracts(fo),
        "no expired contracts": no_expired_rows(fo),
        "no negative values": no_negative_values(fo),
        "Tuesday expiries": tuesday_expiries(fo),
        "lot size on traded rows": traded_rows_have_lot(fo),
        "old/new switch": format_switch_is_smooth(fo),
        "underlying vs NSE index": underlying_matches_index(fo, index),
        "futures vs NSE index": futures_follow_index(fo, index),
        "Yahoo VIX vs NSE VIX": yahoo_vix_matches_nse(root / "raw" / "yahoo_close" / "INDIAVIX.json", index),
    }
    for name, (passed, message) in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name:26} {message}")
    return 0 if all(passed for passed, _ in checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
