"""How many days of history does the GARCH feature need? Run:

    uv run python -m nifty_regime.validation.garch_history

Only data before the out-of-sample start is used, so the choice cannot be tuned to results.

Test 1 (decides): simulate returns from a GARCH whose true parameters we know, fit on the
first n days, and see how far the forecast volatility is from the true one.
Test 2 (cross-check): on real returns, fit on the latest n days and score next-day forecasts.

Pass rule, fixed before running (a convention, not a theorem): the smallest n with
median error < 5%, 95th percentile error < 10%, and failed fits < 1%.
"""

import warnings

import numpy as np
import polars as pl

from nifty_regime.config import load_settings
from nifty_regime.features.garch import SCALE, fit, forecast_variances

SIZES = (250, 500, 750, 1000, 1250, 1500)
SIMULATIONS = 300
CHECK_DAYS = 125  # forecasts compared over the six months after the fit, as in live use
MEDIAN_LIMIT, TAIL_LIMIT, FAILURE_LIMIT = 0.05, 0.10, 0.01


def simulate(params: dict, length: int, rng: np.random.Generator) -> np.ndarray:
    """Make up `length` returns that follow the model exactly, with fat-tailed surprises."""
    omega, alpha = params["omega"], params["alpha[1]"]
    gamma, beta, nu = params["gamma[1]"], params["beta[1]"], params["nu"]
    shocks = rng.standard_t(nu, length + 500) * np.sqrt((nu - 2) / nu)  # variance 1
    variance = omega / (1 - alpha - gamma / 2 - beta)
    returns = np.empty(length + 500)
    for i, z in enumerate(shocks):
        surprise = np.sqrt(variance) * z
        returns[i] = params["mu"] + surprise
        variance = omega + (alpha + (gamma if surprise < 0 else 0)) * surprise**2 + beta * variance
    return returns[500:]  # drop the first 500 so the starting value no longer matters


def recovery_test(truth: dict) -> list[dict]:
    rng = np.random.default_rng(7)
    paths = [simulate(truth, max(SIZES) + CHECK_DAYS, rng) for _ in range(SIMULATIONS)]
    results = []
    for n in SIZES:
        errors, failures = [], 0
        for path in paths:
            # every size is judged on the same days: the fit ends where the check begins
            train, end = path[max(SIZES) - n : max(SIZES)], max(SIZES) + CHECK_DAYS
            params = fit(train)
            if params is None:
                failures += 1
                continue
            start = float(np.var(train))
            used = path[max(SIZES) - n : end]
            estimate = forecast_variances(used, params, start)[-CHECK_DAYS:]
            true = forecast_variances(used, truth, start)[-CHECK_DAYS:]
            errors.append(float(np.mean(np.abs(np.sqrt(estimate / true) - 1))))
        results.append(
            {"days": n, "median": float(np.median(errors)), "p95": float(np.quantile(errors, 0.95)),
             "failed": failures / SIMULATIONS}
        )
    return results


def real_data_test(returns: np.ndarray) -> list[dict]:
    """QLIKE loss (lower is better) on the same days for every window length."""
    first = max(SIZES)
    results = []
    for n in SIZES:
        losses, failures = [], 0
        for block in range(first, len(returns), CHECK_DAYS):
            train = returns[block - n : block]
            params = fit(train)
            if params is None:
                failures += 1
                continue
            end = min(block + CHECK_DAYS, len(returns))
            # forecast made at the close of day t is scored against the return of day t+1
            variance = forecast_variances(returns[block - n : end - 1], params, float(np.var(train)))
            forecast = variance[n - 1 :]
            realised = (returns[block:end] - params["mu"]) ** 2
            losses.extend(np.log(forecast) + realised / forecast)
        results.append({"days": n, "qlike": float(np.mean(losses)), "scored": len(losses), "failed": failures})
    return results


def main() -> None:
    warnings.filterwarnings("ignore")  # the optimiser warns on short samples; failures are counted
    settings = load_settings()
    table = pl.read_parquet(settings.paths.data_root / "parquet" / "features" / "daily.parquet")
    table = table.filter(pl.col("TradDt") < settings.evaluation.oos_start).drop_nulls("ret")
    returns = table.sort("TradDt")["ret"].to_numpy() * SCALE

    truth = fit(returns)
    print(f"data: {len(returns)} returns before {settings.evaluation.oos_start}")
    print("parameters used to simulate:", {k: round(float(v), 3) for k, v in truth.items()})

    print("\ntest 1, error in forecast volatility")
    chosen = None
    for r in recovery_test(truth):
        ok = r["median"] < MEDIAN_LIMIT and r["p95"] < TAIL_LIMIT and r["failed"] < FAILURE_LIMIT
        chosen = chosen or (r["days"] if ok else None)
        print(f"  {r['days']:5d} days  median {r['median']:.1%}  95th {r['p95']:.1%}  "
              f"failed {r['failed']:.1%}  {'PASS' if ok else 'fail'}")

    print("\ntest 2, real returns (QLIKE, lower is better)")
    for r in real_data_test(returns):
        print(f"  {r['days']:5d} days  {r['qlike']:.4f}  ({r['scored']} days scored, {r['failed']} failed fits)")

    print(f"\nsmallest history passing the rule: {chosen}")


if __name__ == "__main__":
    main()
