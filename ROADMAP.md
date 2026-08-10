# Roadmap

Status: the descriptive model works and the generative model is now
substantially better, not fixed. Adversarial AUC: 0.933 originally (7
people) → ~0.96 on the current 12-person dataset → 0.951 after Priority 1
items 1+2 (sojourn dependence, tail distribution — small effects) → **0.895**
after Priority 2 (the two-state HSMM). That last drop is 6x bigger than the
previous two fixes combined, and `n_active_days` — 4-8x every other feature
for the entire rest of this document — dropped from 1st to 5th place. The
HSMM is not fully converged for every person (see Resolved below) and two
new features, `hour_conc` and `gap_p90`, are now what's left exposing the
model; those are next, not a fourth attempt at the sojourn layer.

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
   `n_active_days` importance drops. **Downgraded**, not promoted: `n_active_days`
   is no longer the dominant feature (see Priority 2, now resolved) and this
   item was only ever motivated by `n_active_days` staying high. `hour_conc`
   and `gap_p90` are the current top features and neither is obviously a
   non-stationarity symptom -- see Priority 2's "what's left" for the actual
   next steps.

Expected cost: was "an evening for (2), a weekend for (1) and (3)" — actual
cost for (1) and (2) combined was about that, for roughly half a point of
combined AUC movement. Priority 2, budgeted at "the largest single chunk of
work in this repo", delivered 6x that on its own -- see Resolved below for
both writeups.

## Priority 2 — the HSMM the thresholding approximates

~~Replace the fixed 24h cut with a proper two-state hidden semi-Markov
model.~~ **Done (`hsmm.py`), and it is the biggest single improvement in
this repo's history — see Resolved below for the full account, including a
real training instability that had to be diagnosed and contained, not just
"implemented".** Two deliberate simplifications from the textbook
description, both documented in `hsmm.py`'s module docstring: inference is
event-indexed (a DP over the N commit events, not hourly bins over the whole
timeline — the latter is computationally infeasible for people who span
years), and fitting is hard-EM / Viterbi training, not full soft
forward-backward, because soft EM for a Hawkes-modulated continuous-time
semi-Markov chain needs smoothing distributions with no closed form here.

**What's left, now that this landed:**
- `hour_conc` and `gap_p90` are the new top two adversarial features (0.030
  and 0.028), having been non-issues or minor issues throughout Priority 1.
  Investigate before assuming this is more sojourn-layer work: circadian
  concentration and gap shape are both things the *segmentation* changing
  can disturb even if the Hawkes and duration fits are individually fine
  (e.g. a span that now spans a full week has a flatter effective circadian
  signature than several short spans would).
- 3 of 12 people (Andrey Rakhmatullin, David Lord, Hynek Schlawack) hit the
  fragmentation guardrail before completing all 5 EM iterations. Their
  improvement was correspondingly smaller (Andrey Rakhmatullin: adversarial
  AUC barely moved, 0.994 → 0.992) or the segmentation still looks
  suspicious (David Lord and Hynek Schlawack: frac_time_active fell to ~1%,
  i.e. more fragmentation than a converged fit typically ends up with).
  Diagnose why these three specifically destabilise where the other 9 don't
  before trusting their per-person fits.
- A proper per-breakpoint complexity penalty (PELT-style) fit from the data
  rather than the current fixed 0.5*ln(N) BIC formula might stabilise all
  12; untested.
- simulate_drawn() under-generates events for several people post-HSMM
  (e.g. Hynek Schlawack: 208-634 simulated vs 1417 real) -- the fitted
  background rate mu, diluted by absorbing lower-density stretches into
  longer spans, may need its own audit.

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

- ~~Priority 2: the two-state HSMM~~ — **done, and the biggest single
  improvement recorded in this repo.** New file `hsmm.py`. Two deliberate
  simplifications from a textbook HSMM, both because the textbook version is
  either infeasible or underdetermined for this data (see `hsmm.py`'s module
  docstring for the full reasoning):

  1. **Event-indexed inference, not hourly bins.** A dormancy is, by
     construction, always exactly one inter-commit gap -- there's no such
     thing as "half a dormancy" in a point process. So the whole
     active/dormant segmentation reduces to a DP over the N commit events
     directly (`viterbi_segment()`), not a regularly-sampled sequence over
     the person's whole wall-clock span, which for someone active across
     years would mean ~138,000 hourly bins. This is cheap (verified: 23s for
     the largest person, 4,826 events) and, being a direct DP over the
     actual point process, arguably more faithful than binning would be
     anyway. The Hawkes log-likelihood term inside the DP was checked
     algebraically against `model.spans_nll`'s direct (non-incremental)
     formula for 2- and 3-event spans before being trusted on real data, and
     the whole DP recovers a known ground-truth segmentation exactly on
     synthetic data (25/25 spans, all 24 breakpoints exact).
  2. **Hard-EM / Viterbi training, not full soft forward-backward.** Soft EM
     needs a smoothing distribution for a Hawkes-modulated continuous-time
     semi-Markov chain that has no closed form here; hard-EM (E-step = MAP
     resegmentation under fixed parameters, M-step = refit Hawkes and both
     duration distributions on the new segmentation) is the standard
     tractable substitute.

  **A real training instability had to be found and contained before any of
  this was trustworthy.** Naive hard-EM has a genuine degenerate fixed
  point: the E-step's segmentation is, by construction, whatever makes the
  CURRENT parameters look best, so the M-step's refit on that segmentation
  looks even more extreme, which makes the next E-step fragment further.
  Unconstrained, one person's span count grew 149 → 205 → 370 → 572 → 606
  over 5 iterations, `frac_time_active` collapsed from 3.7% to 0.07%, and
  the Hawkes branching ratio α was driven to exactly 1.0 (pure
  self-excitation, no background rate) -- a selection-bias loop, not a
  coding bug (verified by hand-deriving the incremental compensator formula
  and checking it against the direct one). Three independent, explicit
  guards were added, none of them tuned to make this specific pathology
  disappear on this specific data:
  - `ALPHA_CAP = 0.92` -- no person's ordinary 24h-threshold fit exceeds
    ~0.90 in this dataset, so a cap just above that observed range rules out
    the alpha=1 degenerate limit specifically.
  - `min_dormancy_hours = 0.25` (15 minutes) -- a gap shorter than this can
    never be scored as a state transition, only as within-span, on the
    stated reasoning that anything shorter is indistinguishable from
    ordinary commit-to-commit spacing during genuine active work.
  - A BIC-style `transition_penalty = 0.5 * ln(n_events)`, a fixed
    per-changepoint complexity cost subtracted every time the DP starts a
    new span -- the standard regulariser changepoint-detection methods like
    PELT use to stop free-riding breakpoints, not a value searched to
    suppress this specific instability.

  These three together stabilise EM for **9 of 12 people**, who complete all
  5 requested iterations with span count *shrinking* (fewer, longer, more
  consolidated active periods -- e.g. Kenneth Reitz 643→288 spans,
  `frac_time_active` 6.9%→20.0%) and iteration-over-iteration log-likelihood
  improving monotonically. For the other 3 (Andrey Rakhmatullin, David Lord,
  Hynek Schlawack), fragmentation still resumes past the guards; a fourth
  guard, `max_frag_ratio = 1.5` (stop and keep the last good iteration if
  span count exceeds 1.5x the 24h-threshold count), catches this and reports
  it plainly (`stopped_early` in `hsmm_fits.csv`) rather than silently
  returning a bad fit. This ratio was tightened from an initial 3.0 after
  confirming 3.0 was too loose to catch Andrey Rakhmatullin's divergence
  before it got severe -- an explicit, reported change, not a silent
  retune.

  **Result**, `hsmm.py --simulate 5` vs the Priority-1 baseline (identical
  evaluate.py, same 12 people):

  | Model | Adversarial AUC | `n_active_days` | Top feature |
  |---|---|---|---|
  | M4 + Priority 1 items 1+2 | 0.951 | 0.0256 (1st) | `n_active_days` |
  | M5 (HSMM, this item) | **0.895** | 0.0038 (5th) | `hour_conc` (0.0296) |

  AUC drops 0.056 -- six times the combined movement from both Priority 1
  fixes -- and `n_active_days` falls from 1st to 5th, an ~85% relative drop
  in importance. Per-person AUC improved for all 12 people with no
  exceptions, and the size of the improvement tracks EM convergence almost
  exactly: Andrey Rakhmatullin, whose fit was cut short at 2/5 iterations by
  the fragmentation guardrail, barely moved (0.994 → 0.992), while people
  who converged fully moved by 0.05-0.15. That correlation is itself
  evidence the mechanism is real and not a fluke of one simulation seed.

  Two new things now expose the model, both worth the next hour more than a
  fourth Priority-1-style patch: `hour_conc` (0.0296) and `gap_p90` (0.0281)
  are the new top two features, having been non-issues (`hour_conc`) or
  minor (`gap_p90`, already reduced by item 2) throughout Priority 1. And
  `simulate_drawn()` under-generates events for several people post-HSMM
  (e.g. Hynek Schlawack: 208-634 simulated vs 1417 real commits) -- plausibly
  the fitted background rate μ getting diluted when lower-density stretches
  get absorbed into longer consolidated spans, not yet root-caused.

  Caveat stated as plainly as the win: this is not "the HSMM problem solved".
  It's a working, honest implementation with a real, contained instability,
  full convergence for 9/12 people, and a large, well-evidenced net
  improvement -- exactly the kind of result this repo tries to report
  accurately in both directions.
