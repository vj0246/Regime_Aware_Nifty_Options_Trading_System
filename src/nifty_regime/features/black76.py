"""Black-76: Black-Scholes written on the forward price. A formula, nothing is trained.

F = forward, K = strike, T = years to expiry, r = continuous rate, sigma = volatility.
"""

from math import erf, exp, log, sqrt

from scipy.optimize import brentq

LOWEST_VOL, HIGHEST_VOL = 0.005, 5.0


def normal_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def d1(forward: float, strike: float, years: float, sigma: float) -> float:
    return (log(forward / strike) + 0.5 * sigma**2 * years) / (sigma * sqrt(years))


def price(forward: float, strike: float, years: float, rate: float, sigma: float, is_call: bool) -> float:
    a = d1(forward, strike, years, sigma)
    b = a - sigma * sqrt(years)
    sign = 1 if is_call else -1
    return exp(-rate * years) * sign * (forward * normal_cdf(sign * a) - strike * normal_cdf(sign * b))


def implied_vol(
    premium: float, forward: float, strike: float, years: float, rate: float, is_call: bool
) -> float | None:
    """The volatility at which the formula gives the market premium. None if no such value exists."""

    def gap(sigma: float) -> float:
        return price(forward, strike, years, rate, sigma, is_call) - premium

    if gap(LOWEST_VOL) > 0 or gap(HIGHEST_VOL) < 0:
        return None
    return brentq(gap, LOWEST_VOL, HIGHEST_VOL, xtol=1e-8)


def abs_delta(forward: float, strike: float, years: float, sigma: float, is_call: bool) -> float:
    """Size of the forward delta, between 0 and 1."""
    a = d1(forward, strike, years, sigma)
    return normal_cdf(a) if is_call else normal_cdf(-a)
