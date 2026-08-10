# Roadmap

Status: the descriptive model works and the generative model does not. The
adversarial evaluation (AUC 0.933 originally, 0.951 on the current, larger
dataset — see README) is the open problem, and permutation importance says
exactly where to spend effort. Priority 1 items 1 and 2 (sojourn dependence,
sojourn tail distribution) are both resolved: each moved AUC by well under a
point, and `n_active_days` — 4-8x every other feature throughout — is
essentially unchanged. Two cheap fixes to the sojourn layer having failed to
close the gap now argues for the HSMM (Priority 2) over a third one (item 3,
non-stationarity) — see Resolved below for both writeups.

## What the evidence says

Features ranked by drop in classifier AUC when shuffled (original run, 7
people, log-normal-only sojourns — kept as-is for historical context; current
per-feature numbers are in the item-2 writeup under Resolved):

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

1. ~~**No dependence between consecutive sojourns.**~~ **Resolved, small
   positive effect, not the fix — see below.**
2. ~~**Log-normal may be the wrong tail.**~~ **Resolved, did not help — see
   below.**
3. **No non-stationarity.** Contributors ramp up, plateau, and fade. A person's
   dormancy distribution in year one differs from year five. Fit sojourn
   parameters as a smooth function of time-since-first-commit and check whether
   `n_active_days` importance drops. **Now the top item in this section** —
   items 1 and 2 both moved AUC by less than half a point each; between the
   two of them `n_active_days` dropped from 0.0276 to 0.0256 (item 1) with
   item 2 having had no measurable effect on it at all. Non-stationarity is
   what's left of the original three explanations, and per Priority 2's own
   framing, two failed cheap fixes now argue for building the HSMM instead of
   trying a third one.

Expected cost: was "an evening for (2), a weekend for (1) and (3)" — actual
cost for (1) and (2) combined was about that, for roughly a point and a half
of combined AUC movement. See Resolved below for both writeups.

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
- ~~Priority 1 item 2: sojourn tail distribution~~ — **tail misspecification
  was not the problem.** `fit_positive()` (`model.py`) now fits four candidate
  distributions per sojourn (lognormal, Weibull, gamma, and a new
  gamma-body/generalised-Pareto-tail splice, `SplicedGPD`) and selects among
  them by an Anderson-Darling statistic (tail-sensitive, unlike KS) instead of
  aggregate AIC; both selections are kept on the fit object
  (`best_aic`/`best_tail`) and written to `model_v2.csv` per person so the
  change is auditable, not silent.

  Effect, measured on identical Hawkes fits so the comparison isolates the
  selection rule (dataset: the current 12 qualifying people, not the 7 the
  0.933 headline was recorded on):

  | Sojourn selection | Adversarial AUC | `gap_p90` importance | `n_active_days` importance |
  |---|---|---|---|
  | AIC (old rule, 4 candidates) | 0.960 | 0.0065 (3rd) | 0.0244 (1st) |
  | Anderson-Darling (new rule) | 0.957 | 0.0032 (4th) | 0.0238 (1st) |

  AD selection roughly halves `gap_p90`'s importance — the tail fit is
  measurably better where it was supposed to be better — but AUC does not
  move (Δ = -0.003, inside the noise of a 5-replicate simulation and 5-fold
  CV) because `n_active_days` is 4-8x larger than `gap_p90` in both
  conditions and is completely untouched by which sojourn distribution wins.
  Also worth noting: dormancy duration selects log-normal under **both**
  criteria for all 12 people — the tail-weighted criterion had a real
  candidate (`gpd_tail`) available and still didn't take it for the
  distribution that actually generates the long absences. Only span duration
  selection moved (11/12 people, mostly to gamma or the GPD splice), and span
  duration is the smaller contributor to `gap_p90`.

  Per the decision this item's brief laid out: AUC barely moving rules out
  the simpler explanation and promotes **Priority 1 item 1** (no dependence
  between consecutive sojourns) to the top of the list. `n_active_days` — the
  feature this repo's own regime-structure argument predicted would be hit —
  is exactly the one that hasn't budged.

  Caveat: the 0.933 → ~0.96 shift is not evidence of a regression introduced
  here. It shows up identically under the old AIC rule on the same data, so
  it's attributable to the dataset growing from 7 to 12 people (more repos
  configured since that number was recorded), not to this change.

- ~~Priority 1 item 1: no dependence between consecutive sojourns~~ — **small
  effect in the predicted direction, not the fix.** `model.py` gained
  `fit_ar1_dependence()` and `ar1_step()`: each span duration is now
  correlated with the previous span duration (same for dormancies) via a
  Gaussian copula — transform each duration through its already-fitted
  marginal CDF to a uniform, then through the standard-normal quantile
  function to a z-score, then fit a single lag-1 autocorrelation rho on the
  z-sequence. Simulation draws the next z as `rho*z_prev + sqrt(1-rho^2)*noise`
  instead of a fresh independent draw, then maps back through the marginal's
  PPF. `rho=0` recovers the old i.i.d. behaviour exactly, which is what
  `--dependence=iid` selects for A/B comparison against the new default
  `--dependence=ar1`.

  The dependence is real and consistent: fit on all 12 people, rho_span
  ranged 0.045–0.239 (median 0.130) and rho_dormancy ranged 0.112–0.409
  (median 0.268), positive for every single person, and dormancy dependence
  consistently stronger than span dependence. That's the "regimes persist"
  hypothesis, confirmed empirically, not assumed.

  Effect, measured on identical Hawkes and marginal fits so the comparison
  isolates dependence on/off:

  | Sojourn draws | Adversarial AUC | `n_active_days` | `gap_p90` | `commits_per_active_day` |
  |---|---|---|---|---|
  | i.i.d. (`--dependence=iid`) | 0.955 | 0.0276 (1st) | 0.0078 | 0.0017 |
  | AR(1) copula (`--dependence=ar1`, new default) | 0.951 | 0.0256 (1st) | 0.0060 | 0.0133 |

  AUC moves by -0.004 and `n_active_days` drops about 7% relative — both in
  the predicted direction, both too small to call this the fix. Worse:
  `commits_per_active_day` got 8x more informative. Interpretation: making
  span/dormancy durations autocorrelate in isolation doesn't reproduce a
  coherent "busy day" the way real regimes do — real high-commit days
  presumably come from the SAME underlying state driving span length,
  dormancy length, and within-span commit rate together, whereas this fix
  only correlates the two sojourn *durations* with their own past, leaving
  the Hawkes background rate μ fixed regardless of regime. A long AR(1)-drawn
  span doesn't necessarily contain more commits than a short one at the same
  rate, so span-length clustering doesn't reliably produce day-to-day volume
  clustering that matches real data.

  Combined with item 2 (also resolved, also a small move in the right
  direction, also not the fix): two independently-motivated, cheap
  refinements to the sojourn layer together move AUC by roughly a point and a
  half (0.960 → 0.951) and leave `n_active_days` -- still 4-8x the next
  feature -- almost exactly where it started. Per Priority 2's own framing
  ("if fitting sojourns better drops the AUC substantially, the HSMM may not
  be worth building"): it hasn't, so the HSMM -- a single latent regime state
  driving Hawkes rate AND both sojourn distributions jointly, rather than
  three separately-fit pieces -- is next.
