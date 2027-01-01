"""Option-market features (SPEC 3B). For each day:

1. For each useful expiry, work out the forward from put-call parity.
2. Invert Black-76 on out-of-the-money options to get their implied volatility.
3. Read off the at-the-money volatility and the 25-delta skew.
4. Blend expiries to get a constant 30-day figure.

Only options that traded that day are used, and only that day's data.
"""

from datetime import date
from math import exp, sqrt
from statistics import median

import numpy as np
import polars as pl

from nifty_regime.features.black76 import abs_delta, implied_vol
from nifty_regime.features.underlying import weekdays_left

TARGET_YEARS = 30 / 365  # the constant maturity we report, same idea as India VIX
# when only one side of 30 days has a value, it may stand in if within 15 days of 30
STAND_IN_YEARS = (15 / 365, 45 / 365)
MAX_BRACKET_DAYS = 100  # never blend in an expiry further away than this
MIN_WEEKDAYS = 3  # options about to expire give wild volatilities
MIN_PREMIUM = 0.50
PARITY_PAIRS = 3
ATM_MAX_DISTANCE = 0.05  # strikes used for at-the-money must be within 5% of the forward


def parity_forward(calls: dict, puts: dict, years: float, rate: float) -> float | None:
    """F = K + e^(rT) (C - P), median over the strikes where call and put prices are closest."""
    both = sorted(calls.keys() & puts.keys(), key=lambda k: abs(calls[k] - puts[k]))
    if len(both) < PARITY_PAIRS:
        return None
    return median(k + exp(rate * years) * (calls[k] - puts[k]) for k in both[:PARITY_PAIRS])


def smile_points(calls: dict, puts: dict, forward: float, years: float, rate: float):
    """(strike, volatility, delta) for out-of-the-money puts and calls."""
    sides = []
    for prices, is_call in ((puts, False), (calls, True)):
        points = []
        for strike, premium in sorted(prices.items()):
            if (strike > forward) != is_call:  # keep only out-of-the-money
                continue
            vol = implied_vol(premium, forward, strike, years, rate, is_call)
            if vol is not None:
                points.append((strike, vol, abs_delta(forward, strike, years, vol, is_call)))
        sides.append(points)
    return sides[0], sides[1]


def at_the_money(put_points: list, call_points: list, forward: float) -> float | None:
    """Straight line between the strike just below the forward and the one just above."""
    if not put_points or not call_points:
        return None
    low_k, low_vol, _ = put_points[-1]
    high_k, high_vol, _ = call_points[0]
    if max(forward - low_k, high_k - forward) > ATM_MAX_DISTANCE * forward:
        return None
    return low_vol + (high_vol - low_vol) * (forward - low_k) / (high_k - low_k)


def vol_at_delta(points: list, target: float = 0.25) -> float | None:
    """Volatility at a given delta, only if the traded strikes surround it."""
    ordered = sorted((delta, vol) for _, vol, delta in points)
    if len(ordered) < 2 or not ordered[0][0] <= target <= ordered[-1][0]:
        return None
    deltas, vols = zip(*ordered)
    return float(np.interp(target, deltas, vols))


def at_thirty_days(curve: list[tuple[float, float]], total_variance: bool) -> float | None:
    """Value at 30 days from (years, value) points of different expiries.

    Volatility is blended through total variance (vol squared times time); skew is blended directly.
    """
    if not curve:
        return None
    below = [p for p in curve if p[0] <= TARGET_YEARS]
    above = [p for p in curve if p[0] > TARGET_YEARS]
    if below and above:
        (t1, v1), (t2, v2) = below[-1], above[0]
        weight = (TARGET_YEARS - t1) / (t2 - t1)
        if not total_variance:
            return v1 + weight * (v2 - v1)
        w = v1**2 * t1 + weight * (v2**2 * t2 - v1**2 * t1)
        return sqrt(w / TARGET_YEARS)
    # only one side: keep that expiry's value unchanged, if it is close enough to 30 days
    nearest = below[-1] if below else above[0]
    return nearest[1] if STAND_IN_YEARS[0] <= nearest[0] <= STAND_IN_YEARS[1] else None


def read_expiry(today: date, expiry: date, rate: float, chain: tuple, future: float | None) -> dict:
    """Everything one expiry can tell us. A value stays None if too few strikes traded."""
    calls, puts = chain
    years = (expiry - today).days / 365
    result = {"years": years, "atm": None, "skew": None, "fallback": False, "parity_gap": None}
    forward = parity_forward(calls, puts, years, rate)
    if forward is None:
        forward, result["fallback"] = future, True  # the future exists for monthly expiries only
        if forward is None:
            return result
    elif future:
        result["parity_gap"] = forward / future - 1  # data-quality measure, not a feature

    put_points, call_points = smile_points(calls, puts, forward, years, rate)
    result["atm"] = at_the_money(put_points, call_points, forward)
    put25, call25 = vol_at_delta(put_points), vol_at_delta(call_points)
    if put25 is not None and call25 is not None:
        result["skew"] = put25 - call25
    return result


def one_day(today: date, rate: float, chains: dict, futures_close: dict) -> dict:
    """`chains` maps expiry -> (call prices by strike, put prices by strike)."""
    done: dict = {}  # each expiry is worked out at most once

    def read(expiry: date) -> dict:
        if expiry not in done:
            done[expiry] = read_expiry(today, expiry, rate, chains[expiry], futures_close.get(expiry))
        return done[expiry]

    expiries = sorted(chains)
    below = [e for e in reversed(expiries) if (e - today).days <= 30]  # closest to 30 days first
    above = [e for e in expiries if 30 < (e - today).days <= MAX_BRACKET_DAYS]

    def curve(name: str) -> list[tuple[float, float]]:
        """The nearest expiry on each side of 30 days that actually has this value.

        A barely traded weekly has none, so we move on to the next one.
        """
        points = []
        for side in (below, above):
            for expiry in side:
                if read(expiry)[name] is not None:
                    points.append((read(expiry)["years"], read(expiry)[name]))
                    break
        return points

    # term slope: this month's expiry minus next month's. Weeklies are skipped so the
    # feature means the same before and after weekly options began (2019)
    monthly = sorted({(e.year, e.month): e for e in expiries}.values())  # last expiry of each month
    front = [read(e)["atm"] for e in monthly[:2]]
    slope = front[0] - front[1] if len(front) == 2 and None not in front else None
    iv_30d = at_thirty_days(curve("atm"), total_variance=True)
    skew = at_thirty_days(curve("skew"), total_variance=False)
    gaps = [done[e]["parity_gap"] for e in sorted(done) if done[e]["parity_gap"] is not None]
    return {
        "TradDt": today,
        "iv_30d_atm": iv_30d,
        "skew_25d": skew,
        "iv_term_slope": slope,
        "forward_fallbacks": sum(r["fallback"] for r in done.values()),
        "parity_gap": gaps[0] if gaps else None,
    }


def surface_features(fo: pl.DataFrame, rates_by_day: pl.DataFrame) -> pl.DataFrame:
    """One row per trading day that has traded options. `rates_by_day` has TradDt and rate."""
    traded = fo.filter(
        (pl.col("FinInstrmTp") == "IDO")
        & (pl.col("TtlTradgVol") > 0)
        & (pl.col("ClsPric") >= MIN_PREMIUM)
        & (weekdays_left("TradDt", "XpryDt") >= MIN_WEEKDAYS)
    ).select("TradDt", "XpryDt", "StrkPric", "OptnTp", "ClsPric")
    # sorted so the result never depends on the order rows happen to arrive in
    traded = traded.sort("TradDt", "XpryDt", "StrkPric", "OptnTp", "ClsPric")

    # an untraded future shows a stale close, so only traded ones may stand in for the forward
    futures = fo.filter((pl.col("FinInstrmTp") == "IDF") & (pl.col("TtlTradgVol") > 0)).select("TradDt", "XpryDt", "ClsPric")
    futures_by_day: dict = {}
    for day, expiry, close in futures.iter_rows():
        futures_by_day.setdefault(day, {})[expiry] = close

    rate_of = dict(rates_by_day.select("TradDt", "rate").iter_rows())

    rows = []
    for (today,), table in traded.group_by("TradDt", maintain_order=True):
        chains: dict = {}
        for _, expiry, strike, kind, close in table.iter_rows():
            calls, puts = chains.setdefault(expiry, ({}, {}))
            (calls if kind == "CE" else puts)[strike] = close
        rows.append(one_day(today, rate_of[today], chains, futures_by_day.get(today, {})))

    schema = {
        "TradDt": pl.Date,
        "iv_30d_atm": pl.Float64,
        "skew_25d": pl.Float64,
        "iv_term_slope": pl.Float64,
        "forward_fallbacks": pl.Int64,
        "parity_gap": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)
