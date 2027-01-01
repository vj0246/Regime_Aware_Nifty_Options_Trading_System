"""The GARCH shock feature (SPEC 3A).

GJR-GARCH forecasts tomorrow's variance from today's:

    variance_tomorrow = omega + (alpha + gamma if today fell) * surprise^2 + beta * variance_today

The parameters are fitted on past data only, on 1 January and 1 July, and then held
fixed for six months while the formula is stepped forward one day at a time.

    garch_shock = tanh( ln( forecast volatility / last 60 days' volatility ) )

Positive: a rougher day is expected than recently. Always between -1 and 1.
"""

from datetime import date
from math import log, sqrt, tanh

import numpy as np
import polars as pl
from arch import arch_model

MIN_OBSERVATIONS = 750  # about three years; chosen by validation/garch_history.py (SPEC 3A)
SCALE = 100  # the optimiser works better with returns in percent


def refit_dates(first: date, last: date, months: tuple[int, ...]) -> list[date]:
    dates = [date(year, month, 1) for year in range(first.year, last.year + 1) for month in sorted(months)]
    return [d for d in dates if first < d <= last]


def fit(returns: np.ndarray) -> dict | None:
    """Fit on percent returns. None if the optimiser did not converge."""
    model = arch_model(returns, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
    result = model.fit(disp="off")
    if result.convergence_flag != 0:
        return None
    return dict(result.params)


def forecast_variances(returns: np.ndarray, params: dict, start_variance: float) -> np.ndarray:
    """For every day t, the variance expected on day t+1 (uses returns up to t only)."""
    out = np.empty(len(returns))
    variance = start_variance
    for i, value in enumerate(returns):
        surprise = value - params["mu"]
        reaction = params["alpha[1]"] + (params["gamma[1]"] if surprise < 0 else 0.0)
        variance = params["omega"] + reaction * surprise**2 + params["beta[1]"] * variance
        out[i] = variance
    return out


def garch_shock(
    series: pl.DataFrame,
    vol_60d: pl.DataFrame,
    refit_months: tuple[int, ...] = (1, 7),
    min_observations: int = MIN_OBSERVATIONS,
) -> pl.DataFrame:
    """`series` has TradDt and ret; `vol_60d` has TradDt and vol_60d. Returns TradDt, garch_shock."""
    known = series.sort("TradDt").drop_nulls("ret")
    days = known["TradDt"].to_list()
    returns = known["ret"].to_numpy() * SCALE
    forecast = np.full(len(days), np.nan)

    params, start = None, None
    refits = refit_dates(days[0], days[-1], refit_months) if days else []
    for number, refit in enumerate(refits):
        train = returns[[d < refit for d in days]]  # strictly before the refit date
        if len(train) >= min_observations:
            new = fit(train)
            if new is not None:  # if the fit fails, keep using the previous parameters
                params, start = new, float(np.var(train))
        if params is None:
            continue
        next_refit = refits[number + 1] if number + 1 < len(refits) else date.max
        inside = [i for i, d in enumerate(days) if refit <= d < next_refit]
        if inside:
            variances = forecast_variances(returns[: inside[-1] + 1], params, start)
            forecast[inside] = variances[inside]

    out = pl.DataFrame({"TradDt": days, "forecast": forecast}, schema={"TradDt": pl.Date, "forecast": pl.Float64})
    joined = out.join(vol_60d.select("TradDt", "vol_60d"), on="TradDt", how="left")
    shocks = [
        tanh(log(sqrt(252 * h) / SCALE / v)) if h == h and v else None  # h == h is False for NaN
        for h, v in joined.select("forecast", "vol_60d").iter_rows()
    ]
    return joined.select("TradDt").with_columns(garch_shock=pl.Series(shocks, dtype=pl.Float64))
