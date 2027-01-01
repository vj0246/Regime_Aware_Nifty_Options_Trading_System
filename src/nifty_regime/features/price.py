"""Return and volatility features from the continuous futures series (SPEC 3A).

Everything here looks backwards only: weighted averages and rolling windows.
"""

import polars as pl

MEAN_HALF_LIVES = (5, 21)
SORTINO_HALF_LIVES = (10, 21)
DOWNSIDE_HALF_LIVES = (5, 21)
VOL_WINDOWS = (20, 60)
TRADING_DAYS = 252


def weighted_mean(value: pl.Expr, half_life: int) -> pl.Expr:
    """Average where a value `half_life` days old counts half as much as today's.

    min_samples: stay empty until there are at least `half_life` observations.
    """
    return value.ewm_mean(half_life=half_life, adjust=True, min_samples=half_life, ignore_nulls=True)


def downside_deviation(half_life: int) -> pl.Expr:
    """Typical size of losing days: gains are counted as zero, then root-mean-square."""
    losses = pl.min_horizontal(pl.col("ret"), 0.0)
    # min_horizontal ignores nulls, so put the null back for the first day
    losses = pl.when(pl.col("ret").is_not_null()).then(losses)
    return weighted_mean(losses**2, half_life).sqrt()


def yang_zhang(window: int) -> pl.Expr:
    """Yang-Zhang volatility over `window` days, as a yearly figure.

    variance = overnight variance + k * open-to-close variance + (1-k) * Rogers-Satchell
    """
    k = 0.34 / (1.34 + (window + 1) / (window - 1))  # published constant, nothing to tune
    overnight = (pl.col("OpnPric") / pl.col("prev_close")).log()
    open_to_close = (pl.col("ClsPric") / pl.col("OpnPric")).log()
    up = (pl.col("HghPric") / pl.col("OpnPric")).log()
    down = (pl.col("LwPric") / pl.col("OpnPric")).log()
    rogers_satchell = up * (up - open_to_close) + down * (down - open_to_close)

    variance = (
        overnight.rolling_var(window)
        + k * open_to_close.rolling_var(window)
        + (1 - k) * rogers_satchell.rolling_mean(window)
    )
    return (variance * TRADING_DAYS).sqrt()


def price_features(series: pl.DataFrame) -> pl.DataFrame:
    """The 6 return features and 2 volatilities, one row per day."""
    columns = [weighted_mean(pl.col("ret"), h).alias(f"ret_mean_{h}") for h in MEAN_HALF_LIVES]
    for h in SORTINO_HALF_LIVES:
        deviation = downside_deviation(h)
        ratio = weighted_mean(pl.col("ret"), h) / deviation
        columns.append(pl.when(deviation > 0).then(ratio).alias(f"sortino_{h}"))
    for h in DOWNSIDE_HALF_LIVES:
        deviation = downside_deviation(h)
        columns.append(pl.when(deviation > 0).then(deviation.log()).alias(f"log_dd_{h}"))
    columns += [yang_zhang(n).alias(f"vol_{n}d") for n in VOL_WINDOWS]
    return series.sort("TradDt").select("TradDt", *columns)
