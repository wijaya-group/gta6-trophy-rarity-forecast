# GTA 6 Trophy Rarity Forecast

Forecasts every Grand Theft Auto VI trophy's earn rate on Exophase at
2026-11-26T00:00:00Z, as five quantiles (5/25/50/75/95%) per trophy, for
make.fun bounty `gta6-trophy-rarity-forecast-01`. Entry program: `main.ts`
(Node 22, standard library only, offline, deterministic).

## Run

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads every `<id>.in` in the input directory, writes `<id>.out` (≤ 65,536
bytes each): `{"trophies":[{"id":1,"q":[q05,q25,q50,q75,q95]}, ...]}`.

## Model (counts, not rates)

A rate is `earned / players-tracked`, and the two move for different reasons:
earned counts only grow as players progress, while the tracked-player
denominator grows as Exophase finds more players — so a rate can FALL while
more players earn the trophy. The program therefore:

1. **Derives counts** — `earned = rate × players_tracked / 100` per read (the
   case gives only the total `trophies_earned`), collapses consecutive
   identical reads into plateaus, and fits `log(earned)` per trophy and
   `log(players tracked)` linearly in time over the recent reads (recency
   weights, half-life 18 h; per-trophy slopes shrunk to the global mean).
2. **Forecasts the median in logit space** — a rate's logit moves by its
   excess slope (earned growth minus denominator growth) over a damped
   horizon (τ = 1.25 days). The logit form keeps a fast-rising rate from
   blowing past 100% and lets a rate fall exactly when the denominator
   outgrows the earns.
3. **Enforces the story chain** — Gone Fishing ≥ Chapter 1 ≥ … ≥ final
   mission, platinum ≤ every trophy — on the forecast counts.
4. **Handles stale pages** — Exophase refreshes in jumps, so reads can sit
   identical for hours while the true counts move underneath. When the last
   read has been unchanged for ≥ 2 h, the program adds the hidden
   launch-surge growth (the surge integrated from the plateau's start to the
   target, ~9 log units/day at release decaying with a 1-day time constant)
   and widens the spread for the refresh risk. A trophy's hidden earned
   growth scales with √rate: a trophy everyone has grows with the
   denominator, a rare one barely moves.
5. **Spreads honestly** — the logit SD combines a random-walk floor, the
   fits' residual noise, and (when stale) half the hidden jump; it widens
   with the horizon.

## Local checks

There is no local grade for this competition (the server grades); the checks
below use a proxy answer — the live Exophase rates crawled 2026-11-19 14:08
UTC, ~9–11 h after the practice targets — so absolute losses run higher than
the true practice losses (the house persistence baseline's true practice loss
is ~1.51). The relative comparison is what matters.

| program | p00 | p01 | mean |
|---|---|---|---|
| this entry | 0.92 | 0.77 | 0.84 |
| persistence baseline (starter) | 2.53 | 2.53 | 2.53 |
| trend-extension baseline | 2.53 | 2.53 | 2.53 |

On two synthetic final-like cases (realistic evolving histories over ~2.7
days, 4.5-day horizon, known truth), the entry scores 0.32 and 0.30 against
0.41 / 0.38 for persistence and 0.66 for trend-extension. Outputs are
byte-identical across runs; runtime ~0.2 s for two cases (cap: 8 s per case).
