# Specification v2.0 (the original idea), in markdown

This is the original document with its layout restored; only the rebuilt tables are lightly re-worded. It is **history, not the plan**: the current rules are in [`SPEC.md`](SPEC.md) (v2.1), which wins everywhere they differ.

## How v2.1 differs from v2.0

| Topic | v2.0 (this document) | v2.1 (current) | Why it changed |
|---|---|---|---|
| Options history | 2017 onward | 2001 onward, main test from Jul 2008 | about 198 monthly cycles and several crises instead of one |
| Underlying | Nifty spot from Jul 2008, backfilled | continuous near-month futures from 2000 | free official spot history before 2013 was not available |
| Legacy volume | multiply contracts by lot size | no rescaling | both formats count contracts; the claim was wrong |
| Lot sizes | a hand-made CSV | derived from traded value | checked against NSE's own column |
| Interest rate | T-bill from 2017 | T-bill from 2000, converted to a continuous rate | longer history |
| Option time | trading days / 252 | calendar days / 365 | trading days need future holidays |
| Untraded contracts | not handled | fill only traded ones, value at settlement price | the close price is stale without trades |
| Features | spot, plus IV and skew in M2 | 9 price, 4 option, 2 positioning | surface built from 2001; open-interest features added |
| Trading rule | fixed 0.40 / 0.60 | derived from gain, loss and cost; 0.40 / 0.60 as fallback | no reason for the fixed values |
| India VIX | hard limits at 25 and 30 | no VIX rule | 25 means something different every year |
| Entry filter | needs `vrp_20d > 0` or term slope <= 0 | not used | not listed in the v2.1 changelog |
| In stress | bear put debit spread | cash; the spreads are side experiments | they test a different idea |
| Delta, exit | 25-30 and 10-15 delta, exit 3-5 days | 25 and 10 delta, exit 5 days | one fixed choice, no room to tune |
| Liquidity guard | open interest >= 10,000 | strike traded that day | not listed in the v2.1 changelog |
| Margin | SPAN and total capital | capital equals maximum loss | defined-risk spreads |
| Benchmarks | B0, B1, B2 | adds trend rules at 20, 50 and 200 days | the model must beat simple rules |
| Pass rule | beat B1 | beat B1 and all trend rules, with numeric tests | harder and unambiguous |
| Statistics | era breakdown | bootstrap, Deflated Sharpe, overfitting and placebo tests, stress tests | rigour |
| Sealed test | none | 2025-2026 run once | an honest final check |
| 2026 NSE price rules | not covered | holdout also split at 3 Aug 2026 | closing auction introduced |

---

Master Project Specification v2.0: Regime-Aware Nifty 50 Options Trading System (Local-Only V1)

**Status:** Frozen V1 Baseline Specification (All 17 Audit Revisions Incorporated)

**Scope:** Nifty 50 Index Options (NIFTY) Only · 100% Local PC Storage (Parquet + DuckDB + Raw ZIP Backups) · Standardized Slim UDiFF Schema

## 1. Author Profile, Showcase Objective & Research Philosophy

### Author Profile & Technical Positioning

Background: B.Tech in Computer Engineering (Honors in Data Science), working locally on a Windows 11 / WSL Python engineering environment (polars, duckdb, scipy, arch, jumpmodels, pytest).

Career Objective: Targeting quantitative researcher and quantitative trader internships in India within a four-month window by building a flagship, production-grade NSE derivatives research project grounded in probability, stochastic volatility, continuous jump models, and options pricing.

### What This Project Proves to Hiring Desks:

Zero-Leakage Discipline: Every transformer, volatility filter, and regime model is strictly causal, verified by automated truncation-invariance tests rather than narrative claims.

Indian Market Microstructure Literacy: Native handling of NSE Legacy-to-UDiFF schema migration, the September 2025 Thursday-to-Tuesday expiry shift, historical NIFTY lot-size revisions, matched-forward Black-76 pricing, and post-April 2026 Indian statutory F&O taxes.

Scientific Honesty Over Curve-Fitting: Explicit tracking of every experimental trial, strict kill criteria against a naive options baseline, and willingness to document honest negative results if the statistical edge disappears under realistic slippage and gap-day drag.

### Core Thesis & Explicit Epistemic Boundary

**Core Motive:** Build a strictly causal, modular regime-detection and defined-risk options strategy engine exclusively for Nifty 50 Index Options (NIFTY).

**Honest Risk Reality:** Regime detection is a market-state and volatility barometer, not a directional crystal ball. It tells you how turbulent the environment is—not with certainty which direction tomorrow's open will gap. Consequently, the strategy's edge is treated as unproven until it outperforms a naive always-on options-selling benchmark (B1) net of post-April 2026 Indian costs and stressed bid-ask slippage.

### V1 vs. V2 Scope Boundary ("Build Small, Prove First")

**Version 1 (Active Build — Nifty Only):** Single underlying (Nifty 50), lean causal volatility features (Yang-Zhang + GJR-GARCH-t), 2-state Continuous Jump Model (CJM), continuous Black-76 options surface, one defined-risk spread switching rule, and an exact contract-level backtester.

#### Explicitly Excluded from V1 (Deferred to V2 Only If V1 Passes Kill Gate):

Cloud object storage (Cloudflare R2 / S3 / boto3 removed completely).

Multi-index sector pooling (Nifty Bank, IT, Pharma removed to eliminate false cross-asset joins).

Cash equity constituent breadth (removed from V1 to avoid unadjusted split/bonus distortions and historical Nifty 50 survivorship bias).

Stage 4 time-varying ML forecaster & soft duration cap (locked until V1 beats B1 net of costs).

Single-stock options and intraday 1-minute feeds.

### The Anti-Overfitting & Anti-Leakage Constitution (Frozen)

Strictly Causal Inference: Use .predict_proba_online() exclusively—never offline .predict() or .predict_proba().

In-Window Preprocessing Only: Fit winsorizers (DataClipperStd), scalers (StandardScalerPD), and GJR-GARCH parameters strictly inside each training fold.

Mandatory 1-Day Execution Lag: Signals computed after Day $t$ EOD close execute strictly on Day $t+1$—never at Day $t$ close.

Fixed Calendar Refits: Refit rolling/expanding models on a fixed semi-annual or quarterly schedule—never reactively after drawdowns.

Frozen Rules & Trial Ledger: Freeze all hyperparameters, cutoffs, and rules before touching out-of-sample results. Log every trial (including failures) in logs/experiment_ledger.csv. Treat 2027 live paper trading as the true uncontaminated out-of-sample test.

Options-Only Execution: Trade only defined-risk NIFTY option spreads. NIFTY futures (IDF) are ingested strictly as dividend-free forward pricing references—never traded.

## 2. V1 End-to-End Architecture Flow (100% Local PC)

```text
[STAGE 1: LOCAL INGESTION, RAW ZIP BACKUP & SLIM UDiFF NORMALIZATION]
  Nifty 50 Spot + India VIX (2008–2026) | RBI 91D T-Bill (2017–2026) | NSE F&O Bhavcopies (2017–2026)
  ──► Save Raw ZIPs Locally (Backup) ──► Normalize Legacy/UDiFF to Slim UDiFF
  ──► Retain ALL NIFTY Strikes & Futures ──► Local Zstd Parquet + Derived Calendars
                                                    │
        ┌───────────────────────────────────────────┘
        ▼ (Local DuckDB → Polars zero-copy queries)
[STAGE 2: CAUSAL FEATURE ENGINE & MATCHED-FORWARD BLACK-76 SURFACE]
  ├─► Core Spot & Vol (2008–2026, Nifty 50 Only):
  │     6 EWM Return/Sortino/Downside + 20D/60D Yang-Zhang Vol + Expanding GJR-GARCH(1,1)-t Shock
  └─► Continuous Options Surface (2017–2026, Matched Forward F_t(T)):
        30D ATM IV (Total Variance) + 25Δ Put-Call Skew + Term Slope + 20D VRP
        │
        ▼ (In-Window Winsorize ±3σ + Standardize; Verified by Truncation Invariance)
[STAGE 3: CORE REGIME ENGINE — 2-STATE CONTINUOUS JUMP MODEL (CJM)]
  ├─► Offline Initial Split Only: SparseJumpModel prunes redundant features
  └─► Walk-Forward Causal Output: Online Bear Score γ_t ∈ [0, 1] (sort_by="cumret")
        │
        ▼ [STAGE 4 LOCKED IN V1 — UNLOCKS ONLY IF V1 BEATS B1 NET OF COSTS]
[STAGE 5: EXECUTION GATE & DEFINED-RISK OPTIONS MAPPING]
  ├─► 3-Band Deadband: γ_t < 0.40 (Bull) | 0.40–0.60 (Hold) | γ_t > 0.60 (Bear) [+ Cutoff Sensitivity]
  ├─► Independent Hard Risk Cap: India VIX > 25 (No Credit Spreads, 50% Risk) | ≥ 30 (Defensive Override)
  └─► Defined-Risk Spreads: Bull Put Credit Spread vs. Bear Put Debit Spread (Roll 3–5 Trading DTE)
        │
        ▼
[STAGE 6: CONTRACT-LEVEL BACKTESTER & POST-APRIL 2026 COST ENGINE]
  Exact Contract Lookup (All Retained Strikes) + Day t+1 Fill + Gap-Day Attribution
  + Exact 2026 NSE Cost Schedule + 1×/2×/3× Slippage Stress + Margin & Total-Capital Return
  ──► Walk-Forward Ablation Ledger (B0, B1, B2, M1, M2) + Era Breakdown + Kill Decision
```

## 3. Standardized Local Data Architecture (Slim UDiFF + DuckDB)

### Local-Only Storage Strategy

Why Local Wins for V1: Zero cloud credentials, zero network latency, instant DuckDB SQL-to-Polars reads, and a modest disk footprint.

Keep Raw ZIP Backups: Downloading ~10 years of NSE F&O Bhavcopies (~2,500 trading days) with polite rate limiting takes several hours and is prone to temporary NSE blocks. Raw daily ZIPs occupy only a few GB compressed and are preserved permanently in data/raw_zips/ so schema adjustments never require re-scraping.

Keep ALL NIFTY Strikes Locally: Never pre-filter strikes to ATM ± 10 during ingestion. If NIFTY gaps or trends 10% while a spread is open, narrow pre-filtering deletes the held contract's mark-to-market price. Retaining all NIFTY strikes and futures in Zstd-compressed Parquet keeps total local Parquet size well under 1 GB while guaranteeing complete contract visibility.

### Local Directory Layout

```text
nifty-options-regime/
├── config/
│   ├── settings.yaml                    # Frozen dates, λ grid, VIX caps, 2026 cost rates, slippage multipliers
│   └── lot_sizes_history.csv            # Point-in-time NIFTY lot sizes & freeze limits
├── data/
│   ├── raw_zips/
│   │   └── fo_bhavcopy/year=YYYY/       # Permanent raw NSE ZIP archives (never deleted)
│   ├── parquet/
│   │   ├── fo_nifty_udiff/year=YYYY/month=MM/  # Standardized Slim UDiFF (ALL NIFTY IDO & IDF)
│   │   ├── nifty_spot_ohlc.parquet             # Nifty 50 Spot OHLC (2008–2026)
│   │   ├── india_vix_ohlc.parquet              # India VIX OHLC (2008–2026)
│   │   └── rbi_tbill_91d.parquet               # Weekly 91D T-Bill yield, causally ffilled (2017–2026)
│   ├── cache/
│   │   ├── options_surface_daily.parquet       # Stage 2A constant-maturity options surface
│   │   └── features_daily.parquet              # Stage 2B causal spot/vol features
│   └── metadata/
│       ├── nse_trading_calendar.csv            # Derived from actual Bhavcopy TradDt
│       └── nifty_expiry_calendar.csv           # Derived from actual Bhavcopy XpryDt
├── logs/
│   ├── download_audit.csv                      # Resumable scraper log (date, status, error, retries)
│   └── experiment_ledger.csv                   # Append-only log of EVERY model/parameter trial
├── src/
│   ├── ingestion/
│   │   ├── smoke_test_jugaad.py                # 3-date verification (2017, 2025, 2026)
│   │   ├── bhavcopy_etl.py                     # Resumable downloader + Legacy-to-UDiFF normalizer
│   │   ├── calendars.py                        # Exact trading & expiry calendar derivation
│   │   └── local_duckdb.py                     # Local Parquet DuckDB-to-Polars query helpers
│   ├── features/
│   │   ├── ohlcv_vol.py                        # EWM return/Sortino/downside + 20D/60D Yang-Zhang
│   │   ├── gjr_garch.py                        # Strictly causal expanding GJR-GARCH(1,1)-t
│   │   └── black76_surface.py                  # Matched-forward Brent IV solver & surface metrics
│   ├── models/
│   │   ├── cjm_engine.py                       # JumpModel(cont=True), SparseJumpModel, online filter
│   │   └── hmm_baseline.py                     # Online 2-state Gaussian HMM (Benchmark B2)
│   ├── backtest/
│   │   ├── strategy_gate.py                    # Deadband, VIX override, liquidity guard, delta/strike selector
│   │   ├── cost_model_2026.py                  # Exact post-April 2026 NSE cost & 1x/2x/3x slippage engine
│   │   └── engine.py                           # Contract-level spread MTM backtester & gap-day logger
│   └── validation/
│       ├── walk_forward.py                     # Fixed-calendar walk-forward orchestrator
│       └── stress_report.py                    # Ablation table, era breakdown & 4-archetype diagnostics
└── tests/
    ├── test_schema_adapter.py                  # Legacy vs UDiFF, unit scaling, holiday-echo tests
    ├── test_no_leakage.py                      # Bit-for-bit truncation invariance tests
    └── test_cost_model.py                      # Exact rupee reconciliation against Zerodha 2026 calculator
```

### V1 Master Data Inventory (4 Core Datasets + 3 Metadata Files)

| # | Dataset | Duration | Why this duration and purpose | Primary free source |
|---|---|---|---|---|
| 1 | Nifty 50 Spot OHLC | Jan 2008 – Dec 2026 (~19 yrs) | Solves the 1,500-day warm-up bottleneck: GJR-GARCH(1,1)-t and CJM have full multi-cycle history before Jan 2017 so options testing uses all 10 years instead of losing 2017–2022. | NiftyIndices / jugaad-data (index_df) or yfinance (OHLC only; ignore volume) |
| 2 | India VIX OHLC | Jan 2008 – Dec 2026 (~19 yrs) | Runs the independent hard VIX circuit breaker (VIX greater than 25 / ≥ 30) and scales slippage during stress windows. | NSE Historical VIX CSV / verified archive |
| 3 | RBI 91-Day T-Bill Yield ($r_t$) | Jan 2017 – Dec 2026 (~10 yrs) | Risk-free discount factor $e^{-rT}$ for Black-76 IV inversion. Weekly auction cut-off yield, forward-filled causally onto NSE trading dates. | RBI DBIE / NSDP |
| 4 | NSE F&O Bhavcopy (all NIFTY contracts) | Jan 2017 – Dec 2026 (~10 yrs) | Contract-level option prices for Black-76 surface construction and spread backtesting, plus all active NIFTY futures (IDF) for expiry-matched forwards $F_t(T)$. | jugaad-data (v0.37.4+, UDiFF-enabled) / direct nsearchives.nseindia.com fallback |
| 5 | Metadata files | Jan 2017 – Dec 2026 | Exact trading calendar (nse_trading_calendar.csv), exact expiry calendar (nifty_expiry_calendar.csv), and point-in-time lot sizes and freeze limits (lot_sizes_history.csv, including the revision to lot size 65 and freeze limit 1,755 / 27 lots on Zerodha as of Dec 2026). | Derived directly from ingested Bhavcopies and NSE circulars |

### Standardized Slim UDiFF Schema & Exact Polars Types

All Legacy F&O Bhavcopies (Jan 2017 – Jul 2024) are translated upward into SEBI’s UDiFF (Unified Distilled File Format) column standard. Dummy fields (Rsvd1–Rsvd4), session IDs, and remarks are dropped to keep local Parquet files lean.   

#### Table 1: fo_nifty_udiff (Slim UDiFF — Partitioned year=YYYY/month=MM)

| Slim UDiFF column | Polars type | Legacy source | Mapping and standardization rule |
|---|---|---|---|
| TradDt | Date | TIMESTAMP | ISO YYYY-MM-DD. Must equal requested download date (defeats holiday HTTP-200 echo). |
| TckrSymb | String | SYMBOL | Trimmed uppercase; filtered strictly to 'NIFTY'. |
| FinInstrmTp | String | INSTRUMENT | Translated to official UDiFF codes: OPTIDX → 'IDO', FUTIDX → 'IDF'. |
| XpryDt | Date | EXPIRY_DT | ISO YYYY-MM-DD. Never infer expiry from weekday rules. |
| StrkPric | Float64 | STRIKE_PR | Strike in INR (null for IDF futures). |
| OptnTp | String | OPTION_TYP | 'CE', 'PE', or null for IDF futures (XX mapped to null). |
| OpnPric, HghPric, LwPric, ClsPric, SttlmPric | Float64 | OPEN, HIGH, LOW, CLOSE, SETTLE_PR | Coerce "-" and blanks to null, cast to Float64. |
| UndrlygPric | Float64 | (absent in legacy) | Native in UDiFF; backfilled in legacy from Nifty 50 Spot ClsPric on TradDt. |
| TtlTradgVol | Int64 | CONTRACTS × lot_size | Critical unit normalization: UDiFF stores total traded quantity, whereas legacy stored number of contracts (lots). Multiply legacy CONTRACTS by historical NewBrdLotQty (verified against a July 2024 overlap sample) so volume has zero regime jump across 2024. |
| OpnIntrst | Int64 | OPEN_INT | Open interest in units (verify unit parity across the July 2024 switch during smoke test). |
| ChngInOpnIntrst | Int64 | CHG_IN_OI | Daily change in open interest in units. |
| NewBrdLotQty | Int32 | (from lot_sizes_history.csv) | Native in UDiFF; joined from lot_sizes_history.csv for legacy dates. |

#### Tables 2, 3 & 4: UDiFF-Aligned Auxiliary Tables

nifty_spot_ohlc.parquet & india_vix_ohlc.parquet: TradDt (Date), TckrSymb (String), OpnPric, HghPric, LwPric, ClsPric (Float64).

rbi_tbill_91d.parquet: TradDt (Date), rf_rate (Float64, stored strictly as a decimal such as 0.0650, never 6.50).

### Mandatory Stage 1 NSE Engineering Guards

Mandatory 3-Date Smoke Test First: Before batch downloading, install the latest jugaad-data (v0.37.4+ with UDiFF support and legacy fallback) and fetch exactly 3 dates—one from 2017 (Legacy), one from 2025 (UDiFF post-Sep Tuesday expiry), and one from 2026 (current UDiFF)—to inspect exact headers, units, and file behavior.

Holiday HTTP-200 Echo Guard: Always parse the internal date inside each CSV; reject and discard any response where internal_date != requested_date.

Whitespace & Dash Sanitization: Ingest raw CSV fields as strings first, strip leading/trailing whitespace from headers and values, convert "-" to null, then cast types.

Resumable Polite Scraper: Track every calendar weekday in logs/download_audit.csv (SUCCESS, HOLIDAY, FAILED). Sleep 2–12 seconds with randomized jitter, browser headers, and exponential backoff on HTTP 403/429 so multi-hour runs resume cleanly without re-fetching completed dates.

September 2025 Expiry Shift (Thursday → Tuesday): Compute time-to-expiry strictly from XpryDt mapped onto nse_trading_calendar.csv, using trading-day convention $T = \frac{\text{DTE}_{\text{trading}}}{252}$ rather than calendar days divided by 365.

## 4. Stage-by-Stage Technical Specification (V1 Core)

### Stage 1: Ingestion, Normalization & Verification

Inputs: Raw NSE F&O Bhavcopy ZIPs, Nifty 50 Spot OHLC, India VIX OHLC, RBI 91D T-Bill yields.

Filtering Rule: Keep all NIFTY IDO strikes and all NIFTY IDF expiries in fo_nifty_udiff. Deduplicate on (TradDt, TckrSymb, FinInstrmTp, XpryDt, StrkPric, OptnTp).

Mandatory Verification Assertions (Halt if Failed):

Zero duplicate composite keys.

Zero rows with XpryDt earlier than TradDt.

Post-Sep 1, 2025 expiries verify as Tuesdays (or preceding trading day on NSE holidays).

ClsPric >= 0 and OpnIntrst >= 0 across 100% of rows; zero unit jump in TtlTradgVol across the July 2024 Legacy-to-UDiFF cutover.

### Stage 2: Causal Feature Engine & Matched-Forward Black-76 Surface

#### 2A. Core Spot & Volatility Sub-Module (Nifty 50 Only, 2008–2026)All calculations use only data available up to the close of Day $t$:Lean Return & Downside Block (6 features):

Exponentially weighted mean log-returns (half-lives: 5d, 21d).

Exponentially weighted Sortino ratio (half-lives: 10d, 21d).

Log exponentially weighted downside deviation (half-lives: 5d, 21d).

Yang-Zhang Realized Volatility (vol_20d and vol_60d):

Captures overnight GIFT Nifty / global gaps alongside intraday range:$$\sigma_{\text{YZ}, N}^2 = \sigma_o^2 + k\sigma_c^2 + (1 - k)\sigma_{\text{RS}}^2, \quad k = \frac{0.34}{1.34 + \frac{N+1}{N-1}}$$where $\sigma_o^2$ is sample variance of $\ln(O_t/C_{t-1})$, $\sigma_c^2$ is sample variance of $\ln(C_t/O_t)$, and $\sigma_{\text{RS}}^2$ is the Rogers-Satchell intraday variance estimator.vol_20d: Annualized Yang-Zhang volatility with $N = 20$ ($\sqrt{252} \cdot \sigma_{\text{YZ}, 20}$).vol_60d (Explicit Definition): Annualized Yang-Zhang volatility with $N = 60$ ($\sqrt{252} \cdot \sigma_{\text{YZ}, 60}$), used as the causal baseline denominator for the GARCH shock ratio.

Strictly Causal Expanding GJR-GARCH(1,1) with Student-$t$ Innovations:

Fit via arch.arch_model(ret_pct, vol='GARCH', p=1, o=1, q=1, dist='StudentsT') on an expanding window starting from 2008 (minimum 1,500 trading days, meaning it is fully warmed up before Jan 2017).

Refit strictly on the fixed semi-annual/quarterly calendar; freeze parameters between refits and step the variance recursion forward day-by-day:$$h_t = \omega + \alpha \epsilon_{t-1}^2 + \gamma \epsilon_{t-1}^2 \mathbb{I}(\epsilon_{t-1} < 0) + \beta h_{t-1}$$Bounded causal shock feature (annualized $\sqrt{252 \cdot h_{t+1|t}}$ in decimal form matched against vol_60d_t):$$\text{garch\_shock}_t = \tanh\!\left(\ln\!\left(\frac{\sqrt{252 \cdot h_{t+1|t}}}{\text{vol\_60d}_t}\right)\right)$$

#### 2B. Continuous Options Surface Sub-Module (Black-76, 2017–2026)Expiry-Matched Forward Reference $F_t(T)$:Never apply a single near-month futures price across all expiries.

For monthly expiries matching an active IDF futures contract, use that exact expiry's IDF ClsPric as $F_t(T)$.For weekly expiries without a matching futures contract, compute the put-call parity implied forward at the most liquid ATM strike pair $(K, C, P)$:$$F_t(T) = K + e^{r_t T}(C - P)$$(averaged across the top 2–3 liquid near-ATM strikes, falling back to linear carry interpolation between spot and near-month futures if parity quotes are missing).

Black-76 IV & Analytical Delta:

Filter to liquid OTM contracts (TtlTradgVol greater than 0, ClsPric greater than 0.50; Puts for $K < F_t(T)$, Calls for $K > F_t(T)$, Put/Call average at ATM).

Invert Black-76 using scipy.optimize.brentq:

$$C = e^{-r_t T}\left[F_t(T) N(d_1) - K N(d_2)\right], \quad d_1 = \frac{\ln(F_t(T)/K) + \frac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$4 Continuous Expiry-Free Surface Variables:iv_30d_atm: Bracket $T^* = 30/252$ using nearest expiry $T_1 \le T^*$ (requiring trading $\text{DTE} \ge 3$ to exclude expiry-day gamma noise) and next expiry $T_2 > T^*$; linearly interpolate total variance $w(T) = \sigma_{\text{ATM}}^2 T$ to $T^*$, then compute $\sqrt{w(T^*)/T^*}$.skew_25d: $\text{IV}_{25\Delta\text{ Put}}(30d) - \text{IV}_{25\Delta\text{ Call}}(30d)$ interpolated in delta space.iv_term_slope: $\text{IV}_{\text{ATM, Near}} - \text{IV}_{\text{ATM, Next}}$ (negative = contango, positive = backwardation).vrp_20d: $\text{iv\_30d\_atm}_t - \text{vol\_20d}_t$.Zero-Leakage Normalization & Truncation Invariance ContractInside every walk-forward training window only: fit DataClipperStd(mul=3.0) (winsorize $\pm 3\sigma$) followed by StandardScalerPD(). Apply those frozen scalers to the out-of-sample test block.

Mandatory Unit Test (tests/test_no_leakage.py): Every feature at date $t$ must be bit-for-bit identical whether the pipeline receives data ending on $t$ or data ending on $t + 500$ (with future values randomly perturbed).

### Stage 3: Core Regime Engine (2-State Continuous Jump Model)

Library: jumpmodels (JumpModel(n_components=2, cont=True) and SparseJumpModel).

Objective: Minimize feature-space clustering distance plus quadratic state-transition penalty:$$\min_{\Theta, \Gamma} \; \frac{1}{2} \sum_{k=0}^{1} \sum_{t=1}^{T} \gamma_{t,k} \|x_t - \theta_k\|_2^2 + \lambda \sum_{t=2}^{T} (\gamma_{t,1} - \gamma_{t-1,1})^2 + \sum_{t=2}^{T} m_\lambda(\gamma_{t-1,1})$$Compact Hyperparameter Grid: Restrict $\lambda \in \{50, 100, 200, 400, 700\}$ to prevent multi-testing overfitting across India's limited crisis count. Tune $\lambda$ strictly inside an inner walk-forward split net of 2026 costs; log every run in logs/experiment_ledger.csv.

Feature Pruning: Run SparseJumpModel strictly on the initial training window to prune redundant features before out-of-sample evaluation.

Deterministic Label Lock: Fit with sort_by="cumret" so State 0 = Bull (higher cumulative return, lower vol) and State 1 = Bear/Stress across all refits.

Causal Inference: Call .predict_proba_online(X_oos) exclusively.

Refit Orientation Smoke Test (Not a Tuning Target): Verify mean_return(State 0) > mean_return(State 1) and vol(State 1) > vol(State 0) on every training fold, and confirm March 23, 2020 does not suffer an inverted state label. Never adjust $\lambda$ or features to beautify 2020.

### Stage 4: Time-Varying Forecaster & V2 Extensions (LOCKED IN V1)

Status: Do not build in V1.

Unlock Condition: Only after V1 (M1 or M2) demonstrably beats B1 net of post-April 2026 costs and 2× slippage.

Future V2 Acceptance Gate (If Unlocked): Any Stage 4 forecaster (L2-Logistic + soft_capped_age_t + corporate-action-adjusted point-in-time historical breadth) must beat both a naive persistence predictor ("tomorrow = today") and raw Stage 3 out-of-sample net Sharpe/Calmar.

### Stage 5: Execution Gate & Defined-Risk Options Strategy (V1 Single-Rule Core)

Rule 1 — 3-Band Hysteresis Deadband:$\gamma_t < 0.40$ (Bull / Calm): Deploy Bull Put Credit Spread (Sell ~25$\Delta$–30$\Delta$ Put, Buy ~10$\Delta$–15$\Delta$ Put). Entry gate: require vrp_20d greater than 0 or iv_term_slope $\le 0$.$0.40 \le \gamma_t \le 0.60$ (Neutral Deadband): Hold existing position unchanged; prevent whipsaw cost bleed.$\gamma_t > 0.60$ (Bear / Stress): Exit Bull Put Spread; deploy Bear Put Debit Spread (Buy ~45$\Delta$–50$\Delta$ Put, Sell ~20$\Delta$–25$\Delta$ Put).

Calibration & Sensitivity Audit: Because $\gamma_t$ is a penalized continuous simplex weight rather than a calibrated Bayesian probability, evaluate calibration against realized forward drawdowns and report sensitivity across neighboring deadbands (0.35/0.65, 0.40/0.60, 0.45/0.55).

Rule 2 — Independent Hard India VIX Circuit Breaker:

Lives outside the statistical model.

If $\text{VIX}_t > 25$: Prohibit all short-vega credit spreads and cut gross risk sizing by 50%.If $\text{VIX}_t \ge 30$: Force defensive mode (Bear Put Debit Spread or flat cash) regardless of $\gamma_t$.Rule 3 — Expiry Selection & Mandatory Roll:

Trade Near-Month Monthly expiries (15–35 trading DTE at entry) for deep liquidity across the entire 2017–2026 span (weekly NIFTY options only began in 2019).

Mandatory Roll: Close/roll any open position at 3–5 trading DTE to avoid expiry-day gamma/pin risk and 0.15% exercised-option STT.   Rule 4 — Overnight-Safe Sizing (No Intraday Stop-Loss Illusion):

Because VIX and regime signals evaluate only at EOD close, size every spread strictly so its full defined max loss (spread width minus net credit, or net debit paid) caps risk at 1.5%–2.0% of total allocated portfolio capital per trade.

### Stage 6: Contract-Level Backtester & Verified Post-April 2026 Cost Engine

Execution Realism:

Day $t+1$ Fills & Gap-Day Attribution: Signals generated after Day $t$ close execute on Day $t+1$. Report gap-day P&L losses (losses occurring between Day $t$ close and Day $t+1$ fill on regime-flip days) as an explicit standalone metric.

Liquidity Guard: At entry, require TtlTradgVol greater than 0 and OpnIntrst >= 10,000 (fallback to nearest liquid strike if violated). Open positions remain continuously marked-to-market because all NIFTY strikes are retained locally.

Dual Capital & Margin Reporting: Use historical point-in-time NIFTY lot sizes (including the revision to 65 qty and effective freeze limit of 1,755 / 27 lots on Zerodha as of Dec 2026). Report annualized returns and Sharpe on both (a) estimated SPAN + Exposure margin utilized and (b) total capital required to sustain the 1.5%–2.0% max-loss sizing rule.   Verified Post-April 1, 2026 NSE Options Cost Schedule (Zero Double-Counting)

| Cost component | Exact rate (post-April 1, 2026) | Applied to |
|---|---|---|
| Brokerage (discount broker) | ₹20 flat per executed order (₹40/leg round-trip; ₹80 per 2-leg spread round-trip) | Every buy and sell order |
| STT, option sale (premium) | 0.15% of sell option premium (effective Apr 1, 2026) | Sell leg only |
| STT, option exercise (ITM expiry) | 0.15% of intrinsic value on exercised long options (avoided by 3–5 DTE roll) | Exercised bought ITM options |
| NSE exchange transaction charge | 0.03553% of option premium turnover (already includes NSE IPFT contribution; do not add IPFT separately) | Both legs |
| SEBI turnover fee | ₹10 per crore (0.0001%) of premium turnover | Both legs |
| Stamp duty | 0.003% (₹300 per crore) of premium value | Buy leg only |
| GST | 18% on (brokerage + exchange transaction charge + SEBI fee) | Both legs |
| Bid-ask slippage stress test | Base (1×): 0.5% of premium (min ₹0.50/unit/leg), widened 2× when India VIX greater than 25. Mandatory stress runs at 2× and 3×. | Both legs |

(Reporting Note: All metrics are reported pre-income-tax, net of all statutory charges and slippage; Indian F&O trading profits are classified as non-speculative business income under Section 43(5) and STT is a deductible business expense.)   

## 5. Validation Protocol, Ablation Ladder & Kill Criteria

### Walk-Forward Schedule (2017–2026 Full Options OOS)

Because Nifty Spot & VIX begin in Jan 2008, GJR-GARCH(1,1)-t and CJM already possess ~2,200 trading days (~9 years) of history prior to Jan 2017.

Refit models on a fixed semi-annual calendar (Jan 1, Jul 1) expanding/rolling forward through Dec 2026, yielding a full 10-year walk-forward options evaluation window.

### V1 Mandatory Benchmarks & Ablation Matrix

| Variant | Description | Role in V1 study |
|---|---|---|
| B0 | Buy-and-hold Nifty 50 Spot | Passive equity risk/return reference |
| B1 | Naive always-on bull put credit spread (monthly roll, 3–5 DTE) | Primary kill benchmark: proves whether regime switching improves risk-adjusted returns over blind premium selling |
| B2 | Online 2-state Gaussian HMM forward filter | Classical baseline: measures whipsaw and turnover savings of CJM over vanilla HMM |
| M1 | V1 core CJM (spot OHLC + GJR-GARCH only) | Minimal parsimonious core engine |
| M2 | V1 core CJM + continuous Black-76 surface (iv_30d_atm, skew_25d) | Tests whether options-implied fear improves regime detection net of costs |

### Hard V1 Kill CriterionPass: M1 or M2 outperforms B1 out-of-sample on Net Calmar Ratio / Net Sharpe Ratio after post-April 2026 costs and remains superior under 2× slippage. Only then may V2 extensions (adjusted breadth, Stage 4) be considered.

Kill: If neither M1 nor M2 beats B1 after costs and realistic slippage, stop adding complexity immediately. Publish a clean, rigorous research post-mortem breaking down exactly why (e.g., EOD gap-day lag, high-IV debit spread entry cost, or post-2026 STT drag).

### Structural Period Breakdown & 4-Archetype Stress Diagnostics

Because NSE market microstructure changed significantly over 2017–2026 (launch of weekly options in 2019, lot-size revisions, UDiFF migration in 2024, Tuesday expiry shift in Sep 2025, 0.15% STT in Apr 2026), report metrics both overall and segmented by era:2017–2019: Pre-weekly / low-vol structural era.2020–2022: COVID VIX spike (VIX greater than 80) + 2022 global rate-hike chop.2023–2024: Sustained low-vol bull trend + UDiFF cutover + onset of late-2024 grind-down.2025–2026: Sep 2024–Mar 2025 low-VIX grind-down completion, Tuesday expiry shift, lot size 65, and post-April 2026 STT regime.2027 (Live Forward Paper Trading): Uncontaminated prospective validation.

## 6. Tech Stack & Strict 4-Phase Local Build Plan

### Minimal Python Stack (Zero Cloud Dependencies)

Data & Storage: duckdb, polars, pyarrow, jugaad-data (v0.37.4+), yfinance, pyyaml, requestsQuant & Modeling: jumpmodels, arch, scipy, numpy, pandas, hmmlearn (for Benchmark B2)Testing & Diagnostics: pytest, matplotlib

### Sequential Build Roadmap (Verify Each Gate Before Proceeding)

#### Phase 1 — Local Data & Slim UDiFF Pipeline:

Scaffold repo + config/settings.yaml + config/lot_sizes_history.csv.

Run smoke_test_jugaad.py on 3 real dates (2017, 2025, 2026) to confirm jugaad-data behavior and Legacy/UDiFF volume unit mapping.

Build resumable bhavcopy_etl.py + calendars.py + local_duckdb.py + tests/test_schema_adapter.py.

Ingest Nifty Spot + VIX (2008–2026), RBI 91D T-Bill (2017–2026), and all NIFTY F&O Bhavcopies (2017–2026) locally.

#### Phase 2 — Causal Features & Matched-Forward Black-76 Surface:

Build ohlcv_vol.py, gjr_garch.py, and black76_surface.py.

Pass tests/test_no_leakage.py (bit-for-bit truncation invariance on all features).

#### Phase 3 — Core CJM Engine & HMM Baseline:

Build cjm_engine.py and hmm_baseline.py.

Run offline SparseJumpModel pruning on initial split; verify zero label flipping and causal online inference across fixed-calendar refits.

#### Phase 4 — Contract-Level Backtester, 2026 Cost Engine & Kill Decision:

Build cost_model_2026.py + tests/test_cost_model.py (verified to the rupee against Zerodha's 2026 calculator).

Build strategy_gate.py, engine.py, walk_forward.py, and stress_report.py.

Run the full B0 / B1 / B2 / M1 / M2 ablation matrix across 1×/2×/3× slippage, era breakdowns, gap-day attribution, and deadband sensitivity—then execute the honest Kill Decision.
