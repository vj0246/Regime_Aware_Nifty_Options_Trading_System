"""Positioning features from option open interest (SPEC 3C). All expiries together."""

import polars as pl


def positioning_features(fo: pl.DataFrame) -> pl.DataFrame:
    """Put-call ratio of open interest, and the 5-day change in total open interest."""
    options = fo.filter((pl.col("FinInstrmTp") == "IDO") & (pl.col("XpryDt") >= pl.col("TradDt")))
    daily = (
        options.group_by("TradDt")
        .agg(
            puts=pl.col("OpnIntrst").filter(pl.col("OptnTp") == "PE").sum(),
            calls=pl.col("OpnIntrst").filter(pl.col("OptnTp") == "CE").sum(),
        )
        .sort("TradDt")
        .with_columns(total=pl.col("puts") + pl.col("calls"))
    )
    # shift(5) = the value 5 trading days earlier
    earlier = pl.col("total").shift(5)
    return daily.select(
        "TradDt",
        pcr_oi=pl.when(pl.col("calls") > 0).then(pl.col("puts") / pl.col("calls")),
        oi_chg_5d=pl.when((pl.col("total") > 0) & (earlier > 0)).then((pl.col("total") / earlier).log()),
    )
