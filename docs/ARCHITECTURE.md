# Project architecture

A one-page map of the plan. The full rules are in `SPEC.md`, which wins if they differ.

**The question:** can a model that detects "calm" or "stressed" markets improve a NIFTY option-selling strategy, after real Indian costs?

## 1. The whole flow

```
 SOURCES                        STATUS
 NSE F&O bhavcopy   2000-2026   downloaded
 NSE index close    2012-2026   downloaded
 Yahoo (India VIX)  2008-2012   downloaded
 RBI 91-day T-bill  2001-2026   to download by hand
        |
        v
 [1] RAW FILES        data/raw/              never edited                 done
        |
        v
 [2] CLEAN TABLES     old format -> new format, NIFTY only               done
        |             lot size = traded value / (contracts x price)
        |             one table per year
        |
        |   <---  RBI 91-day T-bill rate (its own small table, joined by date:
        |         on each day, the latest auction on or before that day)
        v
 [3] FEATURES         numbers describing each day, past data only        done
        |
        v
 [4] REGIME MODEL     output: gamma = stress score from 0 to 1
        |
        v
 [5] TRADING RULE     calm -> sell put spread; stressed -> cash
        |
        v
 [6] BACKTEST         next-day fills, all costs, Greek P&L breakdown
        |
        v
 [7] VERDICT          does it beat the simple rules? PASS or KILL
```

## 2. What goes into the model

```
 NIFTY futures prices ----> A. returns and volatility (9)
                              - average return, Sortino, downside risk
                              - 20-day and 60-day Yang-Zhang volatility
                              - GARCH shock

 Option prices -----------> B. option market's view (4)
   + T-bill rate              - 30-day implied volatility (our own "VIX")
                              - skew: cost of crash protection
                              - term slope: near vs next expiry
                              - variance risk premium: implied minus actual

 Option open interest ----> C. positioning (2)
                              - put-call ratio
                              - 5-day change in open interest

 India VIX ---------------> not used to trade; only to check our own implied volatility.
```

The T-bill rate is not a feature. It is used to turn option prices into implied volatility (group B) and Greeks.

Every feature is scaled using the training period only.

## 3. What gets trained

| Model | What it does | Inputs | When trained |
|---|---|---|---|
| GJR-GARCH | forecasts volatility (makes one feature) | futures returns | every Jan and Jul |
| Sparse Jump Model | drops useless features | first training period | once |
| **Continuous Jump Model** (main) | calm vs stressed score | M1: A (9). M2: A+B+C (15) | every Jan and Jul |
| Hidden Markov Model | classic alternative to compare with | same as M1 | every Jan and Jul |

Black-76 is a pricing formula, not a trained model. It turns option prices into implied volatility and Greeks.

## 4. Walking forward through time

```
 train 2000 ........ Jun 2008 | test Jul-Dec 2008
 train 2000 ................ Dec 2008 | test Jan-Jun 2009
 ... the training window keeps growing ...
 main test: Jul 2008 to Dec 2024
 sealed test: 2025-2026, opened once at the end
 live paper trading: 2027
```

The model never sees the period it is being tested on.

## 5. Trading rule

```
 end of day t:  model score gamma  ->  p = chance a new spread loses
                (learned from past spreads only)

      p > (G + c) / (G + L)   ->  STRESSED
      p < (G - c) / (G + L)   ->  CALM
      in between              ->  keep the previous state

      G = usual gain, L = usual loss, c = cost of switching
      too few past losses -> fall back to gamma > 0.60 / < 0.40

 day t+1 close: trade
      CALM      sell 25-delta put, buy 10-delta put (monthly expiry)
      STRESSED  hold cash
      exit 5 trading days before expiry
```

There is no India VIX rule.

## 6. Who the model must beat

| Name | Rule |
|---|---|
| B0 | just hold NIFTY futures (reference only) |
| B1 | always sell the spread |
| B3 | sell only when NIFTY is above its 20, 50 or 200-day average (three versions) |
| B2 | Hidden Markov Model decides |
| **M1** | Jump Model, price features |
| **M2** | Jump Model, price + option + positioning features |

**PASS:** M1 or M2 beats B1 and all three B3 versions on return versus worst loss, at double slippage, and passes the statistical checks. Otherwise **KILL**, and we write up why.

Also run: luck checks (bootstrap, Deflated Sharpe, random-signal test) and stress tests (past crashes, price and volatility shocks, bad fills).

## 7. Code folders

```
src/nifty_regime/
  ingestion/    download, convert formats          steps 1-2
  features/     volatility, Black-76               step 3
  models/       jump model, HMM                    step 4
  backtest/     rule, costs, fills, Greeks         steps 5-6
  validation/   walk-forward, statistics           step 7
```

## 8. NSE price rule changes in 2026

Dates come from news reports; the NSE and SEBI circulars have not been opened.

| Period | Cash market close (feeds the NIFTY index) | Expiring F&O settles on |
|---|---|---|
| before 3 Aug 2026 | VWAP of the last 30 minutes | that close |
| 3 Aug to 4 Dec 2026 | closing auction | the auction-based close |
| from 7 Dec 2026 | closing auction, shortened to 10 minutes | VWAP 3:00 to 3:30 pm |

Trading hours of derivatives also lengthened. What it means here:

- All changes fall inside the sealed 2025-2026 test period, so training is unaffected.
- Prices are used as NSE publishes them; nothing is recalculated.
- We exit 5 days before expiry, so the settlement rule does not touch our trades.
- Daily closes before and after 3 Aug are not measured the same way. Holdout results are also reported split at that date.
