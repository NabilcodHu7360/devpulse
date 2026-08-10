# Roadmap

Status: the descriptive model works and the generative model does not. The
adversarial evaluation (AUC 0.933) is the open problem, and permutation
importance says exactly where to spend effort.

## What the evidence says

Features ranked by drop in classifier AUC when shuffled:

| Feature | Importance | Interpretation |
|---|---|---|
| `gap_p90` | 0.0050 | long-gap magnitude is wrong |
| `n_active_days` | 0.0049 | number of working days is wrong |
| `commits_per_active_day` | 0.0010 | daily volume is wrong |
| `gap_iqr`, `frac_gt_1d` | ~0.0003 | minor |
| `gap_med`, `hour_mean`, `gap_max`, `hour_conc`, `weekend_frac` | ~0 | **already reproduced** |

The bottom five carry no signal, which is a positive result: circadian shape,
weekend behaviour, and typical gap length are captured. The top three are all
functions of the *sojourn* structure — how long active spans last and how long
absences last. The Hawkes component is not the problem. Everything below
targets the alternating-renewal layer.

## Priority 1 — sojourn distributions (highest value per hour)

The current model fits span and dormancy durations as independent log-normals
and draws them i.i.d. Three defects, in order of likely impact:

1. **No dependence between consecutive sojourns.** Real activity has regimes:
   a busy month is a run of long spans and short dormancies. Sampling i.i.d.
   destroys that, which is the obvious candidate for the `n_active_days`
   failure. Fix: a Markov chain over sojourn *lengths*, or condition each draw
   on the previous one via a copula or a simple AR structure on log-duration.
2. **Log-normal may be the wrong tail.** `gap_p90` being the top feature says
   the upper quantiles are off. Test log-normal against Weibull, gamma, and a
   Pareto tail above a threshold; compare on the upper quantiles specifically,
   not on aggregate AIC — AIC is dominated by the bulk and will happily pick a
   distribution with the wrong tail.
3. **No non-stationarity.** Contributors ramp up, plateau, and fade. A person's
   dormancy distribution in year one differs from year five. Fit sojourn
   parameters as a smooth function of time-since-first-commit and check whether
   `n_active_days` importance drops.

Expected cost: an evening for (2), a weekend for (1) and (3).

## Priority 2 — the HSMM the thresholding approximates

Replace the fixed 24h cut with a proper two-state hidden semi-Markov model:
latent active/dormant states, explicit sojourn distributions per state, Hawkes
emission in the active state, parameters by EM (forward-backward for
semi-Markov chains + a Hawkes M-step).

This subsumes Priority 1 items (1) and (3) and removes the arbitrary threshold.
It is also the largest single chunk of work in this repo — roughly 300 lines of
fiddly, easy-to-get-subtly-wrong inference code. Do Priority 1 first: if
fitting sojourns better drops the AUC substantially, the HSMM may not be worth
building.

## Priority 3 — dataset

Current dataset is small and concentrated (9 people, top contributor 25% of
commits). Concretely:

- Expand to 40–60 repos, deliberately mixing solo/hobby repos with large
  multi-maintainer projects. Do not sample by stars alone — it biases toward
  corporate repos with bot-heavy, squash-merged histories.
- Cap per-repo contribution so no single project dominates (`sympy` alone
  contributes 50k commits and would swamp everything).
- Report per-person weighting explicitly. Pooled fits are currently driven by
  the highest-volume contributor.
- Hold out whole people, not windows, for the adversarial evaluation — the
  current split risks leaking person-specific signal into training.

## Priority 4 — model comparison, properly

- Cross-validated likelihood on held-out time ranges, not just in-sample AIC.
- Parameter uncertainty: profile likelihood or a bootstrap over spans. Every α
  in this repo is a point estimate with no interval, which is a real gap.
- Sensitivity of every reported number to the 24h threshold. `model.py` has a
  `--sensitivity` flag; the results are not yet in the README.

## Explicitly out of scope

Generating commit histories for the purpose of populating someone's real
contribution graph. The point of the adversarial evaluation is to *measure* how
distinguishable synthetic activity is, and the answer so far is "very." The
simulation code exists to test the model, and stays pointed at that.

## Resolved

- ~~Dormancy threshold selected by 3-component mixture~~ — selected 3.4h, i.e.
  a lunch break. Now an explicit modelling choice with a stated default.
- ~~Span and dormancy counts did not reconcile~~ — singleton spans were dropped
  from one tally but not their adjoining gaps.
- ~~Span durations resampled empirically~~ — could not extrapolate; now fitted.
- ~~Validation only within active spans~~ — reported KS of 0.027 on data with
  the hard cases deleted. Global two-sample KS and adversarial AUC are now the
  headline metrics.
