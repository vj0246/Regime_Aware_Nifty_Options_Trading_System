# CLAUDE.md: nifty-options-regime

Causal 2-state regime detection (Continuous Jump Model) gating defined-risk NIFTY monthly option spreads, backtested at contract level on NSE bhavcopies with 2026 Indian costs. Built as a quant researcher/trader portfolio project. Full design: `docs/SPEC.md` (v2.1). The spec wins over this file.

## Stack
Python 3.12 (uv), polars, duckdb, pyarrow, numpy, pandas, scipy, arch, jumpmodels 0.1.1, hmmlearn 0.3.3, pydantic v2, pyyaml, requests, matplotlib, pytest. Native Windows. No cloud, no secrets, no env vars.

## Commands
- `uv sync`: install / refresh env
- `uv run pytest`: all tests
- `uv run pytest tests/test_no_leakage.py`: truncation-invariance gate (once features exist)

## Layout
- `config/settings.yaml`: frozen paths, ranges, eval windows, scraper settings (loaded via `nifty_regime.config.load_settings`)
- `data/` (git-ignored): `raw/` zips kept forever, `parquet/`, `cache/`, `metadata/`
- `logs/experiment_ledger.csv`: append-only trial ledger, tracked in git
- `src/nifty_regime/{ingestion,features,models,backtest,validation}`
- `docs/spec_v2.0.md`: original unvalidated idea, kept for provenance
- `docs/ARCHITECTURE.md`: one-page map; `docs/LEARN_MODELS.md`: model primer

## Data facts (verified 2026-12-22, see SPEC 2.1)
- Legacy F&O archive 2001-06-04 to 2024-07-05; UDiFF from 2024-07-08; no overlap day.
- Volume is contracts in BOTH schemas. OI is units in both.
- Untraded contract: ClsPric is stale (previous close). Mark at SttlmPric; fill only traded contracts.
- Legacy header drift: OPTION_TYP vs OPTIONTYPE.
- Legacy has no lot size: derive from traded value / (contracts x (strike + close)).
- NSE archive needs browser User-Agent + Referer; be polite (2-6 s jitter).
- Underlying = continuous near-month NIFTY futures from the F&O bhavcopy (2000-06+), not spot. Spot OHLC pre-2013 has no free official source (niftyindices API login-gated).
- India VIX: NSE `ind_close_all` file from 2013; Yahoo close 2008-03 to 2012 (Yahoo VIX OHLC is garbage, closes only).
- Risk-free rate: RBI 91-day T-bill (data/raw/rates-tbill-91.csv, downloaded by hand).

## Leakage rules (non-negotiable)
- Signal at t close executes at t+1 close.
- Fit scalers/GARCH/CJM/HMM inside training window only; refit on fixed Jan/Jul calendar.
- OOS inference: `JumpModel.predict_proba_online` and our own HMM forward filter only. Never `predict`/`predict_proba` (hmmlearn's is forward-backward smoothed).
- No weekday-rule expiries, no cross-source backfill.
- Regime-gated variants (B2, B3, M1, M2) run only after git tag `prereg-v2.1`. Log every run in the ledger.
- Use the `pit-reviewer` agent on any feature/label/backtest change before trusting results; `result-skeptic` on any good number.

## Working style
User learns while building: agree the concept first, then code with explanation of the math and data quirks. Small verifiable steps, tests first for bug fixes.
