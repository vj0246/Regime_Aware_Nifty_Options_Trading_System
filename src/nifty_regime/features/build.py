"""Build every feature into one table, one row per trading day. Run:

    uv run python -m nifty_regime.features.build

Output: data/parquet/features/daily.parquet. Nothing is scaled here: scaling is fitted
inside each training window later (SPEC 3D).
"""

import polars as pl

from nifty_regime.config import load_settings
from nifty_regime.features.garch import MIN_OBSERVATIONS, garch_shock
from nifty_regime.features.positioning import positioning_features
from nifty_regime.features.price import price_features
from nifty_regime.features.surface import surface_features
from nifty_regime.features.underlying import continuous_futures
from nifty_regime.ingestion.rates import attach_rate, load_tbill

NEEDED = ["TradDt", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp", "OpnPric", "HghPric"]
NEEDED += ["LwPric", "ClsPric", "OpnIntrst", "TtlTradgVol"]


CARRY_DAYS = 5
CARRIED = ["iv_30d_atm", "skew_25d", "iv_term_slope"]


def build_features(
    fo: pl.DataFrame,
    rates: pl.DataFrame,
    refit_months: tuple[int, ...] = (1, 7),
    garch_min_observations: int = MIN_OBSERVATIONS,
) -> pl.DataFrame:
    """A pure function: tables in, table out. The leakage test calls exactly this."""
    days = fo.select("TradDt").unique().sort("TradDt")
    series = continuous_futures(fo)
    surface = surface_features(fo, attach_rate(days, rates))
    prices = price_features(series)
    shock = garch_shock(series, prices, refit_months, garch_min_observations)

    return (
        days.join(series.select("TradDt", "ret", "index"), on="TradDt", how="left")
        .join(prices, on="TradDt", how="left")
        .join(shock, on="TradDt", how="left")
        .join(surface, on="TradDt", how="left")
        .join(positioning_features(fo), on="TradDt", how="left")
        .sort("TradDt")
        # thin days: reuse the last value for at most 5 trading days (past only), and say so
        .with_columns(option_carried=pl.any_horizontal(pl.col(c).is_null() & pl.col(c).forward_fill(limit=CARRY_DAYS).is_not_null() for c in CARRIED))
        .with_columns(pl.col(c).forward_fill(limit=CARRY_DAYS) for c in CARRIED)
        # variance risk premium: what options charge minus what actually happened
        .with_columns(vrp_20d=pl.col("iv_30d_atm") - pl.col("vol_20d"))
        .sort("TradDt")
    )


def warn_if_rates_are_old(fo_days: pl.Series, rates: pl.DataFrame) -> None:
    """The last known rate is carried forward; say so if that has gone on too long."""
    gap = (fo_days.max() - rates["date"].max()).days
    if gap > 14:
        print(f"WARNING: T-bill file ends {rates['date'].max()}, {gap} days before the data. Refresh it.")


def report_open_price_audit(series: pl.DataFrame) -> None:
    """SPEC 3A: flag years where the open often just repeats the previous close."""
    share = series.group_by(pl.col("TradDt").dt.year().alias("year")).agg(
        same=(pl.col("OpnPric") == pl.col("prev_close")).mean()
    )
    flagged = sorted(share.filter(pl.col("same") > 0.05)["year"].to_list())
    print(f"open-price audit, years with unreliable overnight volatility: {flagged or 'none'}")


def main() -> None:
    settings = load_settings()
    root = settings.paths.data_root
    fo = pl.scan_parquet(root / "parquet" / "fo_nifty" / "*" / "*.parquet", hive_partitioning=False)
    data = fo.select(NEEDED).collect()
    rates = load_tbill(root / "raw" / "rates-tbill-91.csv")
    warn_if_rates_are_old(data["TradDt"], rates)
    report_open_price_audit(continuous_futures(data))
    table = build_features(data, rates, settings.evaluation.refit_months)

    target = root / "parquet" / "features" / "daily.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(target, compression="zstd")
    print(f"{table.height} days, {table.width} columns -> {target}")


if __name__ == "__main__":
    main()
