"""Checks on the features, using a small made-up market so they run in seconds.

The main one (SPEC 3E): a value at date t must not change when later data changes.
"""

import random
from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nifty_regime.features.black76 import implied_vol, price
from nifty_regime.features.build import build_features
from nifty_regime.features.underlying import continuous_futures

RATE = 0.065
VOL = 0.20
MONTHLY = tuple(range(1, 13))  # refit GARCH often, so the short test market reaches it
EXPIRIES = [date(2020, m, 25) for m in range(1, 13)]


def fake_market() -> pl.DataFrame:
    """About ten months of futures and options. Options are priced at a known 20% volatility."""
    rng = random.Random(1)
    rows, level, day = [], 10_000.0, date(2020, 1, 1)
    while day < date(2020, 11, 1):
        if day.weekday() < 5:
            level *= 1 + rng.gauss(0, 0.012)
            for expiry in [e for e in EXPIRIES if e >= day][:3]:
                years = (expiry - day).days / 365
                base = {"TradDt": day, "XpryDt": expiry, "TtlTradgVol": 10}
                open_ = level * (1 + rng.gauss(0, 0.003))
                rows.append(base | {
                    "FinInstrmTp": "IDF", "StrkPric": None, "OptnTp": None, "OpnPric": open_,
                    "HghPric": max(open_, level) * 1.004, "LwPric": min(open_, level) * 0.996,
                    "ClsPric": level, "OpnIntrst": 1000,
                })
                if years == 0:
                    continue
                middle = round(level / 100) * 100
                for strike in range(middle - 1500, middle + 1600, 100):
                    for kind in ("CE", "PE"):
                        premium = price(level, strike, years, RATE, VOL, kind == "CE")
                        rows.append(base | {
                            "FinInstrmTp": "IDO", "StrkPric": float(strike), "OptnTp": kind,
                            "OpnPric": premium, "HghPric": premium, "LwPric": premium,
                            "ClsPric": premium, "OpnIntrst": rng.randint(100, 1000),
                        })
        day += timedelta(days=1)
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def market() -> pl.DataFrame:
    return fake_market()


@pytest.fixture(scope="module")
def rates() -> pl.DataFrame:
    return pl.DataFrame({"date": [date(2019, 12, 1), date(2020, 6, 1)], "rate": [RATE, RATE]})


@pytest.mark.parametrize("cut", [date(2020, 4, 24), date(2020, 6, 30), date(2020, 9, 2)])
def test_past_values_ignore_the_future(market: pl.DataFrame, rates: pl.DataFrame, cut: date) -> None:
    truncated = build_features(market.filter(pl.col("TradDt") <= cut), rates, refit_months=MONTHLY, garch_min_observations=60)

    # same past, but every later price, volume, open interest and rate is changed
    later = pl.col("TradDt") > cut
    changed = market.with_columns(
        pl.when(later).then(pl.col(name) * 1.37).otherwise(pl.col(name)).alias(name)
        for name in ("OpnPric", "HghPric", "LwPric", "ClsPric")
    ).with_columns(
        pl.when(later).then(pl.col(name) * 3).otherwise(pl.col(name)).alias(name) for name in ("OpnIntrst", "TtlTradgVol")
    )
    new_rates = pl.concat([rates, pl.DataFrame({"date": [cut + timedelta(days=1)], "rate": [0.12]})])
    full = build_features(changed, new_rates, refit_months=MONTHLY, garch_min_observations=60)

    assert_frame_equal(truncated, full.filter(pl.col("TradDt") <= cut), check_exact=True)
    # make sure the test is not passing on empty columns
    assert truncated.tail(1).select(pl.all().is_null().sum()).sum_horizontal().item() == 0
    assert not full.filter(later).is_empty()


def test_implied_vol_recovers_the_volatility_used_to_price() -> None:
    premium = price(10_000, 9_500, 0.1, RATE, 0.23, is_call=False)
    assert implied_vol(premium, 10_000, 9_500, 0.1, RATE, is_call=False) == pytest.approx(0.23, abs=1e-6)


def test_surface_reads_back_a_flat_market(market: pl.DataFrame, rates: pl.DataFrame) -> None:
    table = build_features(market, rates).drop_nulls("iv_30d_atm")
    assert table["iv_30d_atm"].to_list() == pytest.approx([VOL] * table.height, abs=0.002)
    assert table["skew_25d"].drop_nulls().abs().max() < 0.002


def test_return_never_mixes_two_contracts(market: pl.DataFrame) -> None:
    series = continuous_futures(market)
    closes = {
        (d, e): c
        for d, e, c in market.filter(pl.col("FinInstrmTp") == "IDF").select("TradDt", "XpryDt", "ClsPric").iter_rows()
    }
    days = series["TradDt"].to_list()
    for previous, today, expiry, prev_close in zip(days, days[1:], series["XpryDt"][1:], series["prev_close"][1:]):
        assert prev_close == closes[(previous, expiry)]
        assert (expiry - today).days > 4  # we have already rolled out of a nearly expired contract
