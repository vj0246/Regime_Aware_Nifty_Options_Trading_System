# Regime-Aware NIFTY Options Research System: Specification v2.1

- **Status:** draft for pre-registration. Frozen at git tag `prereg-v2.1`, created before any regime-gated out-of-sample (OOS) backtest is run. After the tag, every change is a logged trial in `logs/experiment_ledger.csv`.
- **Supersedes:** v2.0 (`docs/spec_v2.0.md`). All changes and their evidence are listed in Section 10.
- **Scope:** NIFTY index options only. 100% local storage. Native Windows, Python 3.12, uv.

## 1. Research question and pre-registered hypotheses

Selling NIFTY put premium earns the variance risk premium (VRP), but its losses concentrate in a small number of stress episodes. The question is whether a strictly causal regime model can identify those episodes early enough, after realistic Indian costs, to beat simple alternatives.

| ID | Hypothesis | Role |
|----|------------|------|
| H1 | A causal 2-state Continuous Jump Model (CJM) gate that moves a monthly bull put credit spread to cash during detected stress improves net Calmar versus (a) always-on selling (B1) and (b) 20, 50 and 200-day trend gates (B3), at 2x slippage. | Primary, decides PASS/KILL |
| H2 | Adding option-implied features (ATM IV, skew, term slope, VRP) to the regime model (M2) beats spot-only features (M1). | Secondary |
| H3 | In stress, a bear put debit spread or bear call credit spread beats cash. | Ablation, never a selection target |

**Known tension, stated in advance:** VRP is commonly found to be richest just after volatility spikes, so a stress gate may exit exactly when selling is best paid. B1 winning is a legitimate, publishable result.

**Epistemic boundary:** the regime model is a market-state barometer, not a forecast of the direction of the next gap.

## 2. Data (local only)

| # | Dataset | Range | Source | Use |
|---|---------|-------|--------|-----|
| 1 | NSE F&O bhavcopy: all NIFTY index option (IDO) and index future (IDF) rows, all strikes | 2000-06 to 2026-12 | `nsearchives.nseindia.com`: legacy format to 2024-07-05, UDiFF format from 2024-07-08 | Options surface, backtest, and the continuous-futures underlying (3A). Pre-2008 data is used only for warm-up and M2 training. Raw zips are kept permanently. |
| 2 | NSE daily index close file `ind_close_all_DDMMYYYY.csv` (Nifty 50 and India VIX OHLC) | 2012-02-21 to 2026-12 | `nsearchives.nseindia.com/content/indices/` | Official India VIX, used only to check our own implied volatility. Official Nifty 50 used to validate the futures underlying and UDiFF `UndrlygPric`. |
| 3 | Yahoo chart API: `^INDIAVIX` close, `^NSEI` close | 2008-03-03 (VIX), 2007-09-17 (Nifty) to 2012-12 | `query1.finance.yahoo.com/v8/finance/chart` | Pre-2013 India VIX close only. Accepted only if, on the 2013+ overlap, Yahoo vs NSE closes differ by less than 0.5% on at least 99% of days; otherwise the pre-2013 closes are not used. |
| 4 | RBI 91-day T-bill auction cut-off yield | 2001 to 2026-12 | RBI Handbook of Statistics and Weekly Statistical Supplement, downloaded by hand | Black-76 discounting and parity forward. Weekly; on date t use the latest auction on or before t. Stored as a decimal. |
| 5 | Metadata | derived | from dataset 1 | Trading calendar, expiry calendar, lot-size history |

### 2.1 Verified schema facts (probe of 2026-12-22: 10 files, 2001 to 2026)

- **Archive coverage:** the first legacy file is 2001-06-04, the last is 2024-07-05, and the first UDiFF file is 2024-07-08. There is no overlap day: the legacy URL for 2024-07-08 returns 404.
- **Volume units:** legacy `CONTRACTS` and UDiFF `TtlTradgVol` are both counts of contracts. Check: `TtlTrfVal / (TtlTradgVol x NewBrdLotQty x ClsPric)` = 0.999, 1.003 and 1.001 on three UDiFF futures rows.
- **Open interest units:** `OPEN_INT` / `OpnIntrst` are in units (index quantity) in both schemas; OI is normally a multiple of the lot size, but not after a lot-size change, when positions of both sizes are open.
- **Untraded contracts:** OHLC = 0, `ClsPric` = the previous close carried forward (stale), and `SttlmPric` = NSE's theoretical price.
  - Example, legacy 2008-01-21 (crash day): CLOSE 525.00 vs SETTLE_PR 1229.40.
  - For traded options, ClsPric = SttlmPric.
- **Legacy header drift:** `OPTION_TYP` in most years, `OPTIONTYPE` in the 2005 sample. An alias map is required.
- **Lot size:** absent from legacy files, but recoverable.
  - Futures turnover / (contracts x close) gives about 200 (2001 to 2005), about 50 (2008), 75 (2017) and 25 (2024-07).
  - UDiFF `NewBrdLotQty` gives 25 (2024-07), 75 (2025-09) and 65 (2026-12).
  - For options, traded value / (contracts x (strike + close)) gives the lot size; for futures, traded value / (contracts x close). The median per date and expiry, snapped to the nearest real NIFTY lot size, matched `NewBrdLotQty` on 7,674 of 7,674 new-format date-expiry pairs.
  - The GCD of open interest was rejected: it disagreed with `NewBrdLotQty` on 43% of date-expiry pairs, because positions of old and new sizes mix after a change.
- **Expiry fields:** NIFTY `XpryDt` == `FininstrmActlXpryDt` on every sampled UDiFF row. We still store the actual expiry date.
- **Close is not the last trade:** UDiFF `ClsPric` != `LastPric` (e.g. 18.55 vs 18.30). Closing-price methodology is still to be confirmed from NSE documentation (believed to be the last-30-minute VWAP).
- **Spot and VIX sources:**
  - The niftyindices.com history API now redirects to a login page (HTTP 302), so it is unusable without an account.
  - The NSE `ind_close_all` file returns 404 for 2000 to 2012-01 and 200 from 2013-01-07 onward. It carries Nifty 50 and India VIX OHLC.
  - Its Nifty close on 2026-12-21 (25562.55) equals UDiFF `UndrlygPric` exactly.
- **Yahoo quality:**
  - `^NSEI` starts 2007-09-17 (too late for a 1,500-day warm-up before 2008-07).
  - `^INDIAVIX` starts 2008-03-03. Its OHLC is unreliable: in 2008, open == previous close on 101 of 202 days, and 2008-10-24 shows low == close == 45.5 against a high of 82.59. Only closes are used.

### 2.2 Slim schema `fo_nifty` (Parquet, Zstd, Hive partition `year=YYYY`)

| Column | Type | Legacy source | Rule |
|--------|------|---------------|------|
| TradDt | Date | TIMESTAMP | Must equal the requested date (guards against holiday echo files) |
| FinInstrmTp | Utf8 | INSTRUMENT | OPTIDX -> IDO, FUTIDX -> IDF |
| XpryDt | Date | EXPIRY_DT | UDiFF: `FininstrmActlXpryDt`. Never inferred from weekday rules. |
| StrkPric | Float64 | STRIKE_PR | null for IDF |
| OptnTp | Utf8 | OPTION_TYP / OPTIONTYPE | CE, PE; null for IDF (XX -> null) |
| OpnPric, HghPric, LwPric, ClsPric, SttlmPric | Float64 | OPEN, HIGH, LOW, CLOSE, SETTLE_PR | Strings stripped; "-" and blanks -> null |
| TtlTradgVol | Int64 | CONTRACTS | Contracts in both schemas (no rescale) |
| TtlTrfVal | Float64 | VAL_INLAKH x 1e5 | Turnover in INR |
| OpnIntrst, ChngInOpnIntrst | Int64 | OPEN_INT, CHG_IN_OI | Units in both schemas |
| UndrlygPric | Float64 | absent | UDiFF only; null in legacy (no cross-source backfill) |
| NewBrdLotQty | Int32 | inferred | UDiFF `NewBrdLotQty`; legacy is derived from traded value, null when the expiry did not trade that day |

All 34 UDiFF columns are stored under their NSE names. Traded means `TtlTradgVol > 0`; rows before 2024-07-08 come from the legacy format.

**2026 price-rule break:** NSE introduced a closing auction on 2026-08-03 and moved expiry settlement to a 3:00-3:30 pm VWAP on 2026-12-07 (news reports; circulars not yet checked). Published prices are used unchanged; holdout results are also reported split at 2026-08-03. See `ARCHITECTURE.md` section 8.

### 2.3 Stage 1 guards (ingestion halts on failure)

1. The file's internal date equals the requested date.
2. The key (TradDt, FinInstrmTp, XpryDt, StrkPric, OptnTp) is unique.
3. XpryDt >= TradDt.
4. ClsPric >= 0, SttlmPric >= 0 and OpnIntrst >= 0.
5. Every expiry from 2025-09-01 onward is a Tuesday, or the trading day before a Tuesday holiday.
6. Traded rows have a lot size. The traded-value estimate is used only on legacy files; its agreement with `NewBrdLotQty` was verified once on the new files.
7. **Cutover continuity:** daily NIFTY contract count, total volume and total OI show no level break across 2024-07-05 / 2024-07-08 beyond normal day-to-day variation.
8. The NSE official Nifty close agrees with UDiFF `UndrlygPric` within 0.01% on UDiFF dates.
9. **Futures underlying vs official index (2013+):** daily return correlation > 0.99, with the tracking error reported.
10. Yahoo vs NSE India VIX close: the overlap acceptance rule in Section 2, row 3.

Run with `python -m nifty_regime.ingestion.checks` (guard 1 is in `stack.py`). Accepted flaws in NSE's files: one duplicated contract (2003-10-01), expired rows on 2002-09-27, 2005-07-29 and 2008-11-28, three traded date-expiry pairs without a lot size. 2025-10-21 (Diwali special session) counts as a holiday for guard 5. Guard 9 skips days next to a missing index file.

## 3. Causal features (everything at date t uses data up to the close of t)

### 3A. Underlying and volatility (from 2000-06)

- **Underlying:** continuous NIFTY near-month futures, built from the IDF rows of dataset 1.
  - **Roll rule:** the contract held over (t-1, t] is chosen at the close of t-1: the nearest expiry with more than 5 weekdays left (weekdays, because counting trading days needs future holidays).
  - **Return:** `r_t = ln(C_t / C_{t-1})` on that same contract, so there is never a roll jump.
  - **Yang-Zhang inputs:** that contract's O, H, L, C on t and its close on t-1.
  - **Excess-return index:** `I_t = I_{t-1} exp(r_t)` is causal and needs no back-adjustment. It is the underlying for B0 and B3.
  - Futures returns are excess returns, so no risk-free rate is needed for B0.
- **EWM return block (6 features):**
  - EWM mean log return, half-lives 5 and 21.
  - EWM Sortino, half-lives 10 and 21.
  - log EWM downside deviation, half-lives 5 and 21.
- **Yang-Zhang volatility:** `vol_20d` and `vol_60d`, annualized by sqrt(252).
  - Formula: `sigma^2 = sigma_o^2 + k sigma_c^2 + (1-k) sigma_RS^2`, with `k = 0.34 / (1.34 + (N+1)/(N-1))`.
- **GJR-GARCH(1,1) with Student-t innovations** (`arch`):
  - Expanding fit from 2000, refitted only on the fixed calendar (Jan 1, Jul 1), with a minimum of 750 observations. Chosen on pre-2008-07 data by `validation/garch_history.py`: the smallest history whose simulated forecast-volatility error is below 5% (median) and 10% (95th percentile) with under 1% failed fits. Those limits are a convention.
  - Parameters are frozen between refits; the variance recursion is stepped forward daily.
  - `garch_shock_t = tanh(ln(sqrt(252 h_{t+1|t}) / vol_60d_t))`.
- **Open-price audit:** if Open == previous Close on more than 5% of a year's days, that year's overnight Yang-Zhang component is flagged as unreliable.

### 3B. Options surface (from 2001-06; traded contracts only, `TtlTradgVol > 0`, `ClsPric >= 0.50`)

Early years are thinly traded; days without enough traded strikes leave the surface features null, and the count per year is reported. `iv_30d_atm` is our own implied-volatility series and replaces India VIX as a model feature, because India VIX starts in 2008-03, too late to select features on the first training window.

- **Time to expiry:** `T = calendar days to expiry / 365` (needs no future calendar).
- **Risk-free rate:** `r_t` is the 91-day T-bill cut-off yield from the latest auction on or before t (dataset 4). Never interpolated towards a later auction. Converted from a simple yield to a continuous rate: `ln(1 + y 91/365) 365/91`.
- **Forward `F_t(T)`:**
  - Primary: the median of the put-call-parity forward `K + e^{rT}(C - P)` over the 3 traded strike pairs with the smallest |C - P|.
  - Fallback: the IDF close for the same expiry (monthly expiries only).
  - The source is stored as a flag. The parity forward vs IDF close gap on monthlies is a data-quality test.
- **Implied volatility:** Black-76, inverted with `scipy.optimize.brentq`, using OTM options only (puts for K < F, calls for K > F).
- **Surface features:**
  - `iv_30d_atm`: total variance `w = sigma^2 T` interpolated linearly in T to `T* = 30/365`, between the nearest expiry on each side that has a usable value (barely traded weeklies are skipped). With a value on one side only, it is used unchanged if that expiry is 15 to 45 days away. A surface value missing for up to 5 trading days is carried forward and flagged. Expiries with under 3 weekdays left are excluded; none beyond 100 days is blended in; the futures fallback needs the future to have traded. ATM uses the strikes either side of F, both within 5% of it. Delta is the forward delta.
  - `skew_25d`: IV(25-delta put) - IV(25-delta call) at T*, interpolated in delta space.
  - `iv_term_slope`: ATM IV(this month's expiry) - ATM IV(next month's); weeklies are skipped so the meaning is the same before and after 2019.
  - `vrp_20d`: `iv_30d_atm - vol_20d`.
- **Validation:** correlation and level gap of `iv_30d_atm` vs India VIX. VIX should sit above ATM IV because it includes the wings.

### 3C. Positioning and sentiment (from 2001-06, same bhavcopy data)

All NIFTY option expiries, as of the close of t:

- `pcr_oi`: total put open interest / total call open interest.
- `oi_chg_5d`: ln(total option open interest on t / on t-5 trading days). Open interest is in units in both formats.

Candidates for later, outside V1: overnight US VIX, participant-wise open interest.

### 3D. Normalization

`DataClipperStd(mul=3.0)` followed by `StandardScalerPD()`, both fitted inside each training window only and applied frozen to the next OOS block.

### 3E. Truncation-invariance contract (`tests/test_no_leakage.py`)

Every feature, gamma and position at date t must be bit-for-bit identical whether the pipeline receives data ending at t or at t+500, with the future values randomly perturbed.

## 4. Regime models

- **CJM:** `JumpModel(n_components=2, cont=True)`, `fit(X, ret_ser, sort_by="cumret")`, so state 0 = bull and state 1 = bear.
  - M1 features: 3A (9 features). M2 features: 3A + 3B + 3C (15 features).
- **Feature pruning:** `SparseJumpModel` is run once on the first training window (ending 2008-06-30); the kept set is frozen for all later refits.
- **Jump penalty `lambda` in {50, 100, 200, 400, 700}:** chosen at each refit using spot data only, inside the training window:
  1. Fit on the training window minus its last 4 years.
  2. Run online inference over those last 4 years.
  3. Score each lambda by the Sharpe of a 0/1 timing strategy on the continuous futures (long in bull, flat in bear, 1-day lag, 10 bps per switch).
  4. Refit the winning lambda on the full window.

  Options P&L never enters model selection.
- **Inference:** `predict_proba_online` only, run over the full history up to t. `gamma_t = P(state 1)`. Offline `predict` / `predict_proba` are banned outside training diagnostics.
- **Orientation check at every refit:** mean return(state 0) > mean return(state 1) and vol(state 1) > vol(state 0). Results are logged; lambda or features are never tuned to fix them.
- **B2 HMM:** `hmmlearn.GaussianHMM(n_components=2, covariance_type="full")` on M1 features, EM-fitted in-window.
  - Gamma comes from our own forward filter. `hmmlearn.predict_proba` runs forward-backward smoothing (verified: it calls `backward_scaling`), so it uses future data and is banned.
- **Calibration report:** gamma deciles vs realized forward 21-day maximum drawdown. Reported, never tuned.

## 5. Strategy (pre-registered)

### 5.1 Instruments

- NIFTY monthly options only, in every era; weeklies are ignored.
- **Monthly expiry:** any expiry date that also has a NIFTY IDF contract (derived from data, no weekday rule).
- **Entry expiry:** the nearest monthly with at least 15 trading DTE.

### 5.2 Gate: a derived, cost-aware threshold

At the close of t the gate asks whether entering (or keeping) a bull put spread has positive expected value.

- `p_t`: probability that a spread entered now ends in a loss, obtained by logistic regression of past spread outcomes (lost / did not lose) on `gamma_t`.
- `G`, `L`: mean profit of winning spreads and mean loss of losing spreads.
- `c`: cost of closing and reopening the spread, from the cost model.
- Staying in is worth it while `(1 - p) G > p L`. Allowing for the cost of switching:
  - RISK_ON -> RISK_OFF when `p_t > (G + c) / (G + L)`.
  - RISK_OFF -> RISK_ON when `p_t < (G - c) / (G + L)`.
  - Otherwise keep the previous state. Start state: RISK_OFF.

**No leakage:** the regression, `G` and `L` use only spreads closed before the refit date, and are refitted on the Jan / Jul calendar. Options P&L enters this calibration only, never feature or lambda selection.

**Fallback:** if the training window holds fewer than 10 losing spreads (rule of thumb of about 10 events per fitted variable), use the fixed rule A for that half-year: RISK_OFF when `gamma_t > 0.60`, RISK_ON when `gamma_t < 0.40`. The number of half-years on the fallback is reported.

**Limits, stated in advance:** the formula treats each decision as win `G` or lose `L` and ignores future switching. With few losing spreads before 2008, `p_t` is imprecise.

Rule A (0.40 / 0.60) is also run for the whole sample and reported beside C.

### 5.3 Actions

| State | Primary action | Ablations (H3) |
|-------|----------------|----------------|
| RISK_ON | Bull put credit spread: short put at delta nearest -0.25, long put at delta nearest -0.10, same monthly expiry | - |
| RISK_OFF | Cash | (a) bear put debit spread: long put at delta -0.50, short at -0.25; (b) bear call credit spread: short call at delta 0.25, long at 0.10 |

Deltas are Black-76 values at the close of t, using each contract's own implied volatility.

### 5.4 No VIX rule

There is no India VIX override. A fixed level means different things in different years: India VIX closed above 25 on 98% of days in 2008 and on none in 2016-2018 or 2023-2025 (Yahoo closes). No level could be derived, so none is used. Implied volatility reaches the model through `iv_30d_atm`; risk per trade is capped by sizing (5.6).

### 5.5 Timing and execution

- **Decision:** at the close of t, using data up to t.
- **Fill:** at the close of t+1 (`ClsPric` of a traded contract) plus slippage. No fills at the open.
- **Strike eligibility:** a strike must have traded on day t to be selected.
- **Untraded legs:** if a leg does not trade on t+1, its fill is deferred to the next day it trades, and the delay is logged.
- **Mark-to-market:** daily, at `SttlmPric`. ClsPric is never used for untraded contracts.
- **Exit and roll:** close at 5 trading DTE; if RISK_ON, re-enter the next monthly the same day.
- **No intraday stops:** the data is end-of-day only.

### 5.6 Sizing and capital

- Lots = floor(0.02 x equity_t / max_loss_per_lot).
  - Credit spread: max loss = (K_short - K_long - credit) x lot.
  - Debit spread: max loss = debit x lot.
- Two runs:
  - Research: fractional lots, compounding equity.
  - Realism: integer lots on an INR 25L account, using point-in-time lot sizes.
- Capital reserved equals max loss (defined risk), so SPAN margin is not modeled.
- No interest is earned on cash: strategy returns are treated as excess returns, which is consistent with B0 being a futures (excess-return) index.

### 5.7 Costs: the 2026 schedule applied to every era

This answers the question "deploy from 2027?". It is conservative: STT is now at its highest level. Every rate stays `UNVERIFIED` until it is reconciled against NSE/SEBI circulars and the Zerodha calculator in `tests/test_cost_model.py`.

| Component | Rate | Applied to |
|-----------|------|------------|
| Brokerage | INR 20 per executed order | Every order |
| STT, option sale | 0.15% of premium (from 2026-04-01) | Sell leg |
| NSE transaction charge | 0.03553% of premium turnover (spec v2.0 says this includes IPFT) | Both legs |
| SEBI fee | INR 10 per crore | Both legs |
| Stamp duty | 0.003% | Buy leg |
| GST | 18% on brokerage + transaction charge + SEBI fee | Both legs |
| Slippage (base 1x) | max(0.5% of premium, INR 0.50) per unit per leg | Both legs |

- **Slippage stress:** runs at 1x, 2x and 3x, plus the breakeven slippage multiple at which each variant's edge over its benchmark disappears.
- **Exercise STT:** avoided by design (exit at 5 DTE). Any exercise found in a backtest is treated as an engine bug.

### 5.8 Greek P&L attribution (per position, per day)

`dPnL = Delta dF + 0.5 Gamma dF^2 + Vega d(sigma) + Theta dt + residual`, using Black-76 Greeks at the close of t. Aggregated by regime state, by era, and for gap days (days when the regime flips and the move happens between the t close and the t+1 fill).

## 6. Validation protocol

### 6.1 Windows

- **Walk-forward:** expanding window, refit on Jan 1 and Jul 1.
- **Main OOS:** 2008-07-01 to 2024-12-31 (about 198 monthly cycles; includes Lehman 2008, the Euro crisis, the 2013 taper, 2015-16, 2018 IL&FS, COVID 2020 and 2022).
- **Sealed holdout:** 2025-01-01 to 2026-12-31. Run once, after the main-OOS kill decision, and reported whatever the outcome.
- **Live paper trading:** 2027.

### 6.2 Development discipline

- The backtest engine is debugged on synthetic unit tests and B1 only. B1 involves no model selection.
- B2, B3, M1 and M2 run for the first time after the `prereg-v2.1` tag.
- Every run is appended to the ledger with its git hash and config hash.

### 6.3 Variants

| ID | Description |
|----|-------------|
| B0 | Buy-and-hold continuous NIFTY futures, excess-return index I_t (reference only) |
| B1 | Always-on bull put spread |
| B2 | HMM gate (M1 features, our own forward filter), rule C |
| B3-20, B3-50, B3-200 | Trend gates: RISK_ON iff I_t > its 20, 50 or 200-day moving average |
| M1 | CJM gate, spot features, rule C |
| M2 | CJM gate, spot + surface + positioning features, rule C |
| M1-A, M2-A | The same with the fixed 0.40 / 0.60 rule |
| M1-a/b, M2-a/b | H3 bear-action ablations |

### 6.4 Metrics

All are net of costs and reported at 1x, 2x and 3x slippage, overall and by era.

- **Return and risk:** CAGR, annualized vol, Sharpe, Sortino, Calmar, max drawdown, CVaR 95 and CVaR 99 (daily), worst month, skew, kurtosis.
- **Behavior:** hit rate, turnover, time in market, gap-day P&L, breakeven slippage multiple.

### 6.5 Decision rule (main OOS, 2x slippage)

**PASS** requires that M1 or M2 (rule C), against B1 **and** against each of B3-20, B3-50 and B3-200, meets all of:

1. P_boot(Delta Calmar > 0) >= 0.90.
2. P_boot(Delta Sharpe > 0) >= 0.50.
3. CVaR95 is no worse.
4. Delta Calmar > 0 in at least 3 of the 5 eras.

In addition, the Deflated Sharpe Ratio of the chosen variant must be >= 0.95, with N = the number of distinct configurations in the ledger.

- **Bootstrap:** paired stationary block bootstrap (Politis-Romano), mean block length 21 days, 10,000 resamples, fixed seed.
- **KILL:** if PASS fails, stop adding complexity and publish a post-mortem (gap-day lag, costs, premium given up after spikes).
- The 0.90, 0.50 and 0.95 levels are conventions, fixed before any result.

**Eras:**
- E1: 2008-07 to 2009-12, GFC.
- E2: 2010 to 2013, Euro crisis and taper.
- E3: 2014 to 2019, bull market; weekly options launched 2019.
- E4: 2020 to 2022, COVID and the rate shock.
- E5: 2023 to 2024, low-vol bull; SEBI F&O curbs of Nov 2024.

The holdout (2025 to 2026: Tuesday expiries, lot size 65, STT 0.15%) is reported separately.

### 6.6 Robustness (reported, never used to select)

- Fixed rule A, and its neighbours 0.35/0.65 and 0.45/0.55.
- Deltas 0.30/0.15 and 0.20/0.05 (25 / 10 delta is a convention, not derived).
- Exit at 3 or 7 DTE.
- Results excluding crash windows (2008-09 to 2009-03, 2020-02 to 2020-06). The CAGR lost outside crashes is the "insurance cost".
- Leave one crisis out, one at a time.

### 6.7 Statistical tests

- **Power, stated before results:** with about 16.5 OOS years, a Sharpe difference below roughly 0.3 is unlikely to be distinguishable from zero (assumes a 0.8 correlation between strategies; recomputed with the realised correlation).
- **Multiple testing:** Deflated Sharpe Ratio, probability of backtest overfitting (CSCV), and Hansen's SPA test across all variants against B1.
- **Pairwise:** block-bootstrap intervals for Sharpe and Calmar differences.
- **Random-signal placebo:** 1,000 random gates with the same time in market and number of switches as the model; report the model's percentile.
- **Calibration:** reliability table of `p_t` against realised spread losses.

### 6.8 Stress tests

- **Historical replay:** 2008, August 2011, August 2015, March 2020, 4 June 2024.
- **Hypothetical shocks:** NIFTY -5%, -10%, -20% with implied volatility up 10 and 20 points, by full Black-76 repricing of open positions.
- **Execution:** overnight gap, slippage at 5x, one leg untradeable for several days.
- **Worst case:** longest losing streak, and the drawdown distribution from a block bootstrap of daily P&L.

## 7. Anti-leakage constitution (frozen)

1. Signals at the close of t execute at the close of t+1. No same-close execution.
2. Every fitted object (clippers, scalers, GARCH, CJM, HMM) is fitted inside the training window only, and refitted only on the fixed calendar, never reactively.
3. Only online / forward-filter inference is used OOS. No smoothing, no Viterbi, no offline `predict`.
4. No weekday-rule expiries. No cross-source backfills. No stale closes used as prices.
5. Every trial is appended to the ledger, including failures. Choices made with hindsight of known history (25 delta, lambda grid) are declared here as priors fixed before OOS.
6. Any code that touches features, labels, the backtest or evaluation is reviewed for leakage before its results are believed.

## 8. Repository layout

```
config/settings.yaml               frozen paths, date ranges, evaluation windows, scraper settings
data/  (git-ignored)               raw/ zips, parquet/, cache/, metadata/
docs/SPEC.md                       this file
logs/experiment_ledger.csv         append-only trial ledger (tracked in git)
src/nifty_regime/
  config.py                        validated settings loader
  ingestion/                       downloader, legacy/UDiFF normalizer, calendars, DuckDB helpers
  features/                        Yang-Zhang, EWM block, GJR-GARCH, Black-76 surface
  models/                          CJM wrapper, HMM baseline + forward filter
  backtest/                        gate, cost model, contract-level engine, Greek attribution
  validation/                      walk-forward, bootstrap, DSR, era and stress reports
tests/
```

## 9. Build plan

| Phase | Dates | Gate to pass before moving on |
|-------|-------|-------------------------------|
| 0. Init | 2026-12-22 | Environment installed, spec v2.1 committed |
| 1. Data | 12-23 to 12-26 | All Stage 1 guards green; full download (about 5,500 days, run overnight) |
| 2. Features | 12-27 to 12-31 | Truncation invariance green; `iv_30d_atm` vs VIX sanity check |
| 3. Regimes | 01-01 to 01-03 | Orientation checks logged; HMM forward filter matches a brute-force filter |
| 4. Backtest | 01-04 to 01-08 | Cost model reconciled to the rupee; B1 engine tests green; `prereg-v2.1` tag |
| 5. Validation | 01-09 to 01-11 | Full variant matrix run, kill decision, README with results |
| Buffer | 01-12 to 01-18 | Holdout run, polish |

## 10. Changelog vs v2.0 (with evidence)

1. **Options history extended** from 2017 to 2005 (main OOS starts 2008-07). Evidence: legacy archive coverage back to 2001; 154 NIFTY option contracts listed on 2008-01-21. Gain: about 198 monthly cycles and multiple crises in the main OOS instead of about 120 cycles and essentially one crisis.
2. **Spot history from 2000** for warm-up.
3. **Volume rescale dropped:** v2.0's "UDiFF = quantity, legacy = contracts" claim is false. Both are contracts (turnover check, Section 2.1).
4. **Untraded contracts:** ClsPric is stale when volume is 0. Fills only on traded contracts; mark-to-market at SttlmPric.
5. **Legacy header alias map** (OPTIONTYPE vs OPTION_TYP).
6. **No legacy/UDiFF overlap day**, so continuity is checked statistically across the cutover.
7. **Lot sizes derived from the data** (traded value / contracts x price) and checked against NewBrdLotQty. This replaces an earlier OI-gcd method, which failed after lot-size changes.
8. **`UndrlygPric` no longer backfilled** from spot in legacy rows; spot is joined separately.
9. **`iv_30d_atm` target corrected** from T* = 30/252 (about 42 calendar days) to 21/252 (30 calendar days, matching the VIX convention).
10. **Forward:** put-call parity for all expiries, with the IDF close as fallback and test.
11. **Bear action:** cash is primary; the debit spread and bear call credit spread become H3 ablations, since they test a different hypothesis.
12. **Baselines added:** B3 (200-DMA gate), and the VIX overlay is isolated as a uniform layer O so its effect is not credited to the regime model.
13. **HMM baseline:** hmmlearn `predict_proba` is smoothed (forward-backward), so a custom forward filter is used.
14. **Lambda selection** uses spot-only inner validation, so options P&L never enters model selection.
15. **Single pre-registered values replace v2.0's ranges:** exit at 5 DTE (was 3 to 5), deltas 25/10 (was 25-30 / 10-15). Neighbouring values are robustness checks only.
16. **Fill rule:** t+1 close, which pins down v2.0's unspecified "t+1 fill".
17. **Capital = max loss** (defined risk); SPAN estimation dropped.
18. **Statistics:** paired block bootstrap, Deflated Sharpe, era consistency, sealed 2025-26 holdout, and an explicit numeric decision rule (v2.0's "outperforms" was undefined).
19. **Greek P&L attribution** added.
20. **2026 cost schedule** applied to all eras, with every rate marked UNVERIFIED until reconciled.
21. **Tooling:** jugaad-data dropped for F&O (the direct archive downloader is verified working); Python 3.12 + uv; refits on an expanding window (v2.0 left expanding vs rolling open).
22. **Underlying = continuous near-month futures** from dataset 1 (2000-06 onward) instead of spot OHLC. Spot OHLC before 2013 has no free official source (the niftyindices API is login-gated; the NSE index file starts 2013; Yahoo starts 2007-09). The futures series is the forward that Black-76 prices off, it is tradable, and it comes from the same source as the options. It is validated against the official index from 2013.
23. **India VIX:** official NSE file from 2013; Yahoo close for 2008-03 to 2012 under an overlap acceptance test; our own `iv_30d_atm` is the fallback.
24. **T-bill series replaced by a constant 6.5%**, with a quantified sensitivity bound and a test (Section 3B). The RBI DBIE scrape costs more than the less than 0.1 vol point it could move IV.
25. **F&O ingestion starts 2000-06** (the first NIFTY futures) so the futures underlying has more than 1,500 days of warm-up before 2008-07.
26. **Real T-bill rates** replace the constant 6.5% of item 24 (the rate moved materially over the sample, and RBI's tables can be downloaded by hand).
27. **Options surface from 2001-06** (was 2005), so our own implied volatility exists well before the first training window ends; India VIX is not a model input.
28. **Positioning features added** (`pcr_oi`, `oi_chg_5d`) to M2.
30. **Gate threshold derived** from gain, loss and switching cost (rule C); fixed 0.40/0.60 kept as fallback and comparison.
31. **India VIX override removed**, with its slippage doubling; no level could be derived.
32. **Trend benchmarks** extended to 20, 50 and 200 days; statistical tests (6.7) and stress tests (6.8) added.
33. **GARCH minimum history** lowered from 1,500 to 750 observations, by the test described in 3A.
29. **Download completed (2026-12-24):** F&O files from 2000-06-12, index files from 2012-02-21, 31 weekend sessions included. Early July, August and September 2000 have missing days. This supersedes the coverage statements in Section 2.1.

## Out of scope for V1

Weekly-option strategies, other indices, single-stock options, intraday data, cash-equity breadth, ML forecasters (v2.0 Stage 4), live order routing.
