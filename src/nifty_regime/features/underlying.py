"""One continuous NIFTY futures series, built from many monthly contracts (SPEC 3A).

Roll rule: the contract held from yesterday's close to today's close is chosen
YESTERDAY: the nearest expiry with more than 5 weekdays left. Today's return compares
that contract with itself, so switching contracts never creates a fake jump.
"""

from datetime import timedelta

import polars as pl

ROLL_DAYS = 5


def weekdays_left(today: str, expiry: str) -> pl.Expr:
    """Weekdays after `today` up to and including `expiry`.

    Weekdays, not trading days: counting trading days would need future holidays.
    """
    one_day = timedelta(days=1)
    return pl.business_day_count(pl.col(today) + one_day, pl.col(expiry) + one_day)


def continuous_futures(fo: pl.DataFrame) -> pl.DataFrame:
    """One row per trading day: prices of the held contract, its return and an index."""
    futures = fo.filter((pl.col("FinInstrmTp") == "IDF") & (pl.col("XpryDt") >= pl.col("TradDt")))
    days = fo.select("TradDt").unique().sort("TradDt")

    # at each close, pick the contract to hold until the next close
    chosen = (
        futures.filter(weekdays_left("TradDt", "XpryDt") > ROLL_DAYS)
        .group_by("TradDt")
        .agg(XpryDt=pl.col("XpryDt").min())
    )
    # line up each day with the previous trading day and the contract chosen then
    held = (
        days.with_columns(previous=pl.col("TradDt").shift(1))
        .join(chosen.rename({"TradDt": "previous"}), on="previous", how="inner")
    )
    today = futures.select("TradDt", "XpryDt", "OpnPric", "HghPric", "LwPric", "ClsPric")
    yesterday = futures.select(previous="TradDt", XpryDt="XpryDt", prev_close="ClsPric")

    return (
        held.join(today, on=["TradDt", "XpryDt"], how="left")
        .join(yesterday, on=["previous", "XpryDt"], how="left")
        .sort("TradDt")
        .with_columns(ret=(pl.col("ClsPric") / pl.col("prev_close")).log())
        # "excess-return index": what 1 rupee held in this series would have grown to
        .with_columns(index=pl.col("ret").fill_null(0).cum_sum().exp())
        .select("TradDt", "XpryDt", "prev_close", "OpnPric", "HghPric", "LwPric", "ClsPric", "ret", "index")
    )
