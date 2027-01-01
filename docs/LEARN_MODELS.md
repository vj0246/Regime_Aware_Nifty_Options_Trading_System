# The three models, from first principles

Read in order: GARCH, then HMM, then the jump model. Each has one worked example you can check by hand.

| Model | Question it answers | Role here |
|---|---|---|
| GJR-GARCH | How wild will tomorrow be? | makes one feature (`garch_shock`) |
| HMM | How likely is it that today is "stressed"? | the classic rival |
| Jump model | Same question, answered differently | our main model |

---

## 1. GARCH

### The problem
Calm days come in groups, and so do wild days. A 60-day average is slow: after a crash it takes weeks to react. We want a volatility estimate that reacts **today**.

### Build it step by step
Tomorrow's variance (volatility squared) is a mix of three things:

1. **a floor** (`omega`), so it never reaches zero,
2. **today's surprise**, squared (`alpha`): big moves raise it,
3. **today's variance** (`beta`): wildness persists.

```
h_tomorrow = omega + alpha * surprise² + beta * h_today
```

**GJR** adds one idea: falls scare markets more than rises, so a down day gets an extra `gamma`.

```
h_tomorrow = omega + (alpha + gamma if the day fell) * surprise² + beta * h_today
```

### Worked example
`omega = 0.02`, `alpha = 0.03`, `gamma = 0.10`, `beta = 0.90`. Returns are in percent. Today's variance is 1.0, so daily volatility is 1%.

| Today's return | Calculation | New variance | New volatility |
|---|---|---|---|
| -2% | 0.02 + 0.13 × 4 + 0.90 | 1.44 | 1.20% |
| +2% | 0.02 + 0.03 × 4 + 0.90 | 1.04 | 1.02% |
| 0% | 0.02 + 0 + 0.90 | 0.92 | 0.96% |

The same size of move matters far more downwards.

With no news, variance drifts back to a long-run level:
`omega / (1 - alpha - gamma/2 - beta)` = 0.02 / 0.02 = 1.0.

### From forecast to feature
Forecast volatility for a year is `1.20% × √252 = 19.05%`. If the last 60 days ran at 15%:

```
garch_shock = tanh( ln(19.05 / 15) ) = 0.23
```

Positive means "expect rougher than recently". `ln` makes doubling and halving symmetric; `tanh` keeps the result between -1 and 1.

### Where the four numbers come from
The computer picks the values that make the past returns **most probable** (maximum likelihood). We use a Student-t shape for the surprises, because big days happen far more often than a bell curve allows. The fit uses past data only and is redone each January and July.

---

## 2. Hidden Markov Model (HMM)

### The problem
The market has a mood, calm or stressed, that nobody can see. We only see returns. Work backwards from returns to mood.

### Two assumptions
1. **Moods persist.** Calm stays calm tomorrow with probability 0.95, stressed stays stressed with 0.90.
2. **Each mood produces its own returns.** Calm: small (volatility 0.8%). Stressed: large (2%).

### Worked example
Yesterday the chance of stress was 10%. Today NIFTY falls 3%.

**Step 1, predict** (before looking at today):
```
P(stressed) = 0.10 × 0.90 + 0.90 × 0.05 = 0.135
```
**Step 2, ask how well each mood explains a -3% day** (height of its bell curve at -3):
```
calm:     0.00044
stressed: 0.0648        about 150 times better
```
**Step 3, combine and rescale** (Bayes' rule):
```
stressed: 0.135 × 0.0648  = 0.00874
calm:     0.865 × 0.00044 = 0.00038
P(stressed) = 0.00874 / (0.00874 + 0.00038) = 0.96
```

Next day is quiet (+0.2%). The same three steps give **0.72**: one quiet day does not erase the alarm.

### The trap: filtering and smoothing
- **Filtering** (what we did): uses data up to today.
- **Smoothing** (what `hmmlearn.predict_proba` does): also uses later days to judge today.

Smoothing looks brilliant in a backtest because it has seen the future. We write the filter ourselves.

---

## 3. Jump model

### The problem
The HMM assumes a bell-shaped curve for each mood. Markets do not follow it well. Can we drop that assumption and just **group similar days**, while stopping the label from flickering?

### The idea
1. Each state has a typical day (a **centre**).
2. A day costs `½ × (distance to its state's centre)²`.
3. Every change of state costs a fixed **jump penalty** `λ`.
4. Choose the sequence of states with the lowest total cost.

### Worked example
One feature, volatility. Calm centre 12, stressed centre 30. Five days: `12, 13, 28, 14, 13`.

| Path | Day costs | Switches | Total |
|---|---|---|---|
| calm all along | 0 + 0.5 + 128 + 2 + 0.5 = 131 | 0 | 131 |
| stressed on day 3 only | 0 + 0.5 + 2 + 2 + 0.5 = 5 | 2 | 5 + 2λ |

- With `λ = 20`: 45 beats 131, so the spike counts as stress.
- With `λ = 100`: 205 loses to 131, so the spike is ignored as noise.

A larger `λ` means fewer switches. We choose `λ` on training data.

### Deciding using only the past
Keep the cheapest cost of ending in each state, one day at a time. `λ = 50`, days `12, 13, 28, 29`:

```
new cost(state) = today's cost in that state
                + the smaller of: stay (old cost) or switch (other old cost + λ)
```

| Day | x | ends calm | ends stressed | today's label |
|---|---|---|---|---|
| 1 | 12 | 0 | 162 | calm |
| 2 | 13 | 0.5 | 194.5 | calm |
| 3 | 28 | 128.5 | 52.5 | **stressed** |
| 4 | 29 | 247 | 53 | stressed |

Each row needs only the rows above it. This is `predict_proba_online`.

### Fitting the centres
Guess centres, find the cheapest path, move each centre to the average of its days, and repeat until nothing changes.

### "Continuous" and "sparse"
- **Continuous:** instead of a hard label, each day gets a score from 0 to 1 (`gamma`). Sliding slowly is cheaper than jumping. That score drives our trading rule.
- **Sparse:** gives each feature a weight and sets useless ones to zero. We run it once, on the first training period.

### Which state is "stressed"?
The model only knows state 0 and state 1. We call the one with the higher training volatility "stressed".

---

## HMM against jump model

| | HMM | Jump model |
|---|---|---|
| Assumes a return distribution | yes | no |
| Stickiness comes from | transition probabilities | the jump penalty |
| Output | probability | score from distances |
| Main weakness | wrong shape assumption, flickers | `λ` must be chosen; score is not a true probability |

The last point is why the trading rule first converts `gamma` into a probability of loss using past trades.

---

## Check yourself
1. In the GARCH table, why does -2% raise variance more than +2%?
2. Redo HMM step 1 if yesterday's chance of stress was 0.50.
3. In the jump example, at what `λ` are the two paths equal?
4. Why is smoothing not allowed in a backtest?

Answers: (1) `gamma` applies only to falls. (2) 0.475. (3) 63. (4) it uses days that had not happened yet.
