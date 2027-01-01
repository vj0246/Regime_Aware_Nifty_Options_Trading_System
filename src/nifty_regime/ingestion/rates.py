"""The risk-free rate: India's 91-day T-bill cut-off yield (SPEC 2, dataset 4).

The file lists one row per weekly auction. Each trading day uses the latest auction
held on or before it, never a later one.
"""

from pathlib import Path

import polars as pl

YIELD_COLUMN = "91-day T-bill: cut-off yield"


def load_tbill(path: Path) -> pl.DataFrame:
    """Read the auctions and return (date, rate), rate being continuously compounded.

    RBI quotes a simple yearly yield y. Option formulas need the continuous rate r
    that grows money by the same amount over the bill's 91 days:
        exp(r * 91/365) = 1 + y * 91/365
    """
    table = (
        pl.read_csv(path, infer_schema=False)
        .select(
            date=pl.col("date").str.to_date(),
            simple=pl.col(YIELD_COLUMN).str.strip_chars().cast(pl.Float64, strict=False) / 100,
        )
        .drop_nulls()  # a week with no auction result keeps the previous rate
        .sort("date")
    )
    if table.is_empty() or not table["simple"].is_between(0.0, 0.25).all():
        raise ValueError(f"{path.name}: yields missing or outside 0% to 25%")
    rate = (1 + pl.col("simple") * 91 / 365).log() * 365 / 91
    return table.select("date", rate=rate)


def attach_rate(days: pl.DataFrame, rates: pl.DataFrame) -> pl.DataFrame:
    """Add a `rate` column to a table that has TradDt. Looks backwards only."""
    joined = days.sort("TradDt").join_asof(rates.sort("date"), left_on="TradDt", right_on="date", strategy="backward")
    if joined["rate"].null_count():
        raise ValueError("some trading days are earlier than the first T-bill auction")
    return joined.drop("date")
