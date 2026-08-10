# Roadmap

Status: the descriptive model works and the generative model is now
substantially better, not fixed. Adversarial AUC: 0.933 originally (7
people) → ~0.96 on the current 12-person dataset → 0.951 after Priority 1
items 1+2 (sojourn dependence, tail distribution — small effects) → 0.895
after Priority 2 (the two-state HSMM) → 0.909 after fixing
`simulate_drawn()`'s mean-matching bug (event counts much more accurate,
but AUC ticked up and `gap_p90` got worse, not better — see Resolved) →
0.890 after fixing the EM convergence guard (`penalty_scale` 0.5 → 1.0),
which also got all 12 people fully converging for the first time (was
9/12) and roughly halved `gap_p90`'s importance (0.043 → 0.021, now below
its original post-HSMM value). Two more attempts to close the remaining
`gap_p90`/`hour_conc` gap this session **both failed and stayed at
0.890/0.895** — no code shipped from this round — but one of them
falsifies last session's truncation hypothesis, and both narrow down what
the real cause probably is (see Priority 2, "hybrid simulator, round 2").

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
- ~~simulate_drawn() under-generates events for several people post-HSMM.~~
  **Resolved (partially) — see below.** Root cause was `fit_positive()`'s
  Anderson-Darling selection not weighting the mean, fixed with a
  mean-matching override. Event counts are now much closer to real, but this
  did **not** fix `gap_p90`/`hour_conc` — see the next item, which is now
  the real remaining problem.
- ~~3 of 12 people (Andrey Rakhmatullin, David Lord, Hynek Schlawack) hit the
  fragmentation guardrail before completing all 5 EM iterations.~~
  **Resolved — see below.** `penalty_scale` (the BIC-style per-transition
  penalty) was 0.5, the textbook constant; testing showed it was too weak
  specifically for the smaller-N people in this dataset. Raised to 1.0
  (tested directly against both the 3 non-converging people and 2 controls
  before adopting) and now all 12 people complete 5/5 EM iterations. This
  was the "PELT-style penalty, untested" item below — it's now tested, and
  a scale change was enough; a fully data-fit penalty formula was not
  needed.
- `gap_p90` and `hour_conc` are still the top two adversarial features, and
  are now the last known open problem in the generative model. Improved
  substantially once the convergence fix landed (`gap_p90` 0.043 → 0.021,
  `hour_conc` flat), but two more targeted fix attempts this session both
  failed to move it further, and one of them **falsifies the leading
  hypothesis from the previous session** — see the "hybrid simulator,
  round 2" writeup below for the full account. Current best understanding:
  it is not the truncate-to-`n_target` step (tested directly, removing it
  doesn't move `gap_p90`) and not a fixable choice of fixed dormancy
  threshold for the self-consistent simulator (there isn't a valid one —
  the DP's within-span/dormancy boundary is provably not reducible to a
  single cutoff for this data, see below). Best remaining hypothesis,
  untested: independent (even AR(1)-correlated) per-dormancy sampling from
  one fitted marginal cannot reproduce genuine REGIME-level clustering of
  extreme absences (a real multi-month quiet stretch behaving as one
  correlated low-activity period, not one long i.i.d.-ish draw) the way
  real developer behavior does. That would need a bigger change than a
  simulator patch — a third latent state, or regime-duration modelling on
  top of the existing two-state HSMM — and is flagged as future work, not
  attempted this session.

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

- ~~simulate_drawn() under-generation, post-HSMM.~~ **Root cause found and
  fixed for the mean-matching part; a second, deeper problem was found
  underneath it and is not fixed.**

  `fit_positive()` selects among candidate distributions by Anderson-Darling
  statistic (tail-weighted goodness-of-fit, chosen in Priority 1 item 2
  specifically to fix upper-quantile accuracy). AD does not weight the
  *mean* -- it's a sorted-quantile-difference statistic, roughly equal
  weight everywhere. For several people's HSMM-derived span durations (which
  are more heavy-tailed than the old fixed-threshold spans, since the DP
  consolidates what used to be several short spans into one skewed long
  one), the AD-preferred distribution's mean was badly wrong even though its
  tail shape looked fine: Hynek Schlawack's spans selected Weibull with
  mean 0.43h fitted vs 1.62h empirical, a 73% error. `simulate_drawn()`
  draws span/dormancy durations from these fits to decide how much total
  active time to generate, so a wrong mean directly caused under-generation
  (208-634 simulated vs 1417 real for that person).

  Fix: `fit_positive()` now also fits `mean_err` per candidate (relative
  error between the fitted distribution's mean and the empirical mean,
  using a Monte Carlo estimate for `SplicedGPD` since it has no closed
  form) and falls back from the AD-best candidate to the mean-error-best
  candidate whenever the AD-best's `mean_err > 0.20` (`MEAN_ERR_OVERRIDE_THRESHOLD`,
  a stated tolerance, not tuned to any one person). The override is
  reported per-fit (`mean_override`, alongside the existing
  `selection_changed`/`best_aic`/`best_tail` audit fields), same pattern as
  every other selection change in this repo. Verified before the full rerun
  by loading cached per-person fits directly: triggers correctly (Hynek
  Schlawack span: weibull, mean_err 0.733 → gamma, mean_err 0.0; 5/6 spot-
  checked people needed the override) and does *not* over-trigger on
  already-well-matched cases (Chris Smith: gamma both before and after,
  mean_err 0.0 throughout).

  **Result on the full 12-person rerun** (same cached HSMM segmentations --
  this only touches marginal fitting, not the expensive DP/EM step):

  | | Mean abs. event-count error | Adversarial AUC | `gap_p90` | `hour_conc` |
  |---|---|---|---|---|
  | Before (post-HSMM, buggy mean) | large, some people 15-45% under | 0.895 | 0.028 (2nd) | 0.030 (1st) |
  | After (mean-matching override) | 11.8% | **0.909** | **0.043 (1st)** | 0.015 (2nd) |

  Event-count accuracy improved substantially and unambiguously: 3 of 12
  people now hit their real event count exactly on every replicate run,
  and the worst remaining case (David Lord) is -24% instead of the ~-75%
  seen pre-fix. But AUC went *up*, not down, and `gap_p90` got *more*
  dominant. That rules out the hypothesis that under-generation was the
  cause of `gap_p90`/`hour_conc`'s rise -- it wasn't. Digging into *why*
  `gap_p90` got worse surfaced the real mechanism, written up under
  Priority 2's "what's left" above: `simulate_drawn()`'s truncate-to-
  `n_target` step distorts temporal density independently of whether the
  marginal means are right, and fixing the mean just made the truncation
  path (rather than the exhaustion path) the more common one, which made
  that distortion more visible, not less.

  Reported the same way as every other result in this document: the fix is
  real and worth keeping (event counts are the right thing to get right
  regardless of what it does to one adversarial metric), but it did not
  solve the problem it was originally suspected of causing.

- ~~3 of 12 people (Andrey Rakhmatullin, David Lord, Hynek Schlawack) don't
  fully converge under hard-EM.~~ **Fixed by raising `penalty_scale`
  0.5 → 1.0, tested directly rather than assumed.**

  First, diagnosed why these three and not the other 9, by inspecting each
  person's `em_history` iteration-by-iteration (n_spans, alpha, beta) rather
  than guessing from the aggregate symptom. Two distinct routes to the same
  fragmentation pathology showed up:
  - Andrey Rakhmatullin and Hynek Schlawack hit `ALPHA_CAP` (0.92) within
    1-2 iterations and kept fragmenting anyway (Hynek Schlawack: alpha
    0.77 → 0.86 → 0.92, pinned, while n_spans kept climbing 461 → 506 →
    559 → 641 → 688) -- the cap stops alpha=1 specifically but does nothing
    once a fit is pinned just below it.
  - David Lord fragmented *without* alpha approaching the cap at all
    (stayed ~0.44-0.50 throughout) while beta climbed instead (7.3 → 9.0) --
    a different mechanism, faster-decaying/denser sub-clusters rather than
    higher branching ratio, that the alpha cap can't see at all.

  Neither pattern is unique to small people in general (Armin Ronacher and
  Matthew Rocklin are comparably small and converge fine), but all three
  problem people ARE among the smaller-N people in the dataset (991-1417
  events, vs 1005-4826 across all 12), where `transition_penalty =
  penalty_scale * ln(N)` is weakest in absolute terms -- exactly the gap
  the "PELT-style, data-fit penalty" idea flagged as untested was meant to
  close. Tested the cheaper hypothesis first: is a fixed SCALE change
  enough, without a fully data-fit penalty formula? Reran `fit_hsmm` at
  `penalty_scale=1.0` for all 3 problem people plus 2 already-converging
  controls (Chris Smith, Kenneth Reitz) before touching the default:

  | Person | Before (0.5) | After (1.0) |
  |---|---|---|
  | Andrey Rakhmatullin | diverges past iter 2 (guardrail), alpha pinned 0.92 | 5/5 iters, 321→136 spans, alpha 0.90→0.65 |
  | David Lord | diverges past iter 4 (guardrail), alpha ~0.50 | 5/5 iters, 323→138 spans, alpha stabilises ~0.55 |
  | Hynek Schlawack | diverges past iter 4 (guardrail), alpha pinned 0.92 | 5/5 iters, 461→222 spans, alpha 0.77→0.68 |
  | Chris Smith (control) | 5/5 iters, 361 spans final, small iter4/5 wobble | 5/5 iters, 281 spans final, monotonic, no wobble |
  | Kenneth Reitz (control) | 5/5 iters, 288 spans final | 5/5 iters, 201 spans final, last 2 iters IDENTICAL (201/0.675 both) |

  All 3 problem people fully converge, and both controls converge *more*
  cleanly, not worse -- no evidence of over-penalising into an
  under-segmented fit. Adopted 1.0 as the new default and reran EM for all
  12 people (fresh fit from the 24h warm start, not a patch to the old
  segmentation):

  | | Converged (5/5 iters) | Adversarial AUC | `gap_p90` |
  |---|---|---|---|
  | penalty_scale=0.5 (old) | 9/12 | 0.909 (post mean-fix) | 0.043 (1st) |
  | penalty_scale=1.0 (new) | **12/12** | **0.890** | **0.021** |

  Every person's `frac_active` is now noticeably higher than the 24h
  threshold's starting point (e.g. Kenneth Reitz 6.9% → 25.7%, Andrey
  Rakhmatullin 4.0% → 24.3%) -- consolidation happening cleanly across the
  board, not just for the people that were already easy. `gap_p90`
  importance is now BELOW its original post-HSMM value (0.043 → 0.021, vs
  0.028 before the mean-matching fix even started) -- fixing convergence
  helped the feature that fixing the mean-matching bug made worse, which
  is itself evidence the two problems (marginal-mean accuracy vs
  segmentation quality) were genuinely separate, not the same root cause
  wearing two names. Event-count accuracy: mean absolute error 15.9%,
  slightly worse than the mean-fix-only run's 11.8% -- expected, since a
  materially different (better) segmentation changes what the span/
  dormancy fits' means actually are; not a regression in the fix, a side
  effect of the segmentation actually being different now.

  `max_frag_ratio`'s stopping rule is not currently hit by anyone at
  `penalty_scale=1.0`, but is kept rather than removed -- it was derived
  independently of this specific value and protects against a future
  person or dataset needing it. `data/hsmm_fits.csv` and
  `data/hsmm_simulations.pkl` reflect the new default; rerun via
  `hsmm.py --simulate 5` (now uses `penalty_scale=1.0` by default) to
  reproduce.

- **Hybrid simulator, round 2: two more attempts at `gap_p90`/`hour_conc`,
  both negative, no code shipped.** The previous session's diagnosis was
  that `simulate_drawn()`'s truncate-to-`n_target` step compresses events
  into less real time than actually elapsed, and that the self-consistent
  `simulate()` (which never truncates) was unsafe because a fixed dormancy
  threshold `D=24` caused self-exciting runaway. Both parts of that
  diagnosis were retested directly this session, now that the EM
  convergence fix above has pulled every person's alpha well clear of the
  cap (max 0.78 of 12, vs several previously pinned at 0.92):

  1. **Re-tested `simulate()` with `D=24` now that alpha is safe.** No
     runaway this time (confirms the EM fix removed that specific risk),
     but broad *under*-generation instead (e.g. Andrey Rakhmatullin: 500
     simulated vs 991 real). Root cause, checked directly: a fixed `D`
     cannot approximate the DP's actual within-span/dormancy boundary for
     this data. Computed each person's largest gap the DP still called
     "within span" (188-288h) against their smallest gap called a
     "dormancy" (2.7-28h) -- **these ranges overlap substantially**, e.g.
     Andrey Rakhmatullin's DP called a 3.79h gap a dormancy in one place
     and a 242.65h gap within-span in another. The DP's actual decision
     rule is a joint likelihood tradeoff (Hawkes fit + duration fit +
     transition penalty, looking ahead up to `max_span_hours`), genuinely
     not reducible to any single cutoff -- not "we haven't found the right
     D yet", but "no D exists that separates these classes for this
     person". `simulate()` is not adoptable for HSMM models without a
     different (non-threshold) online decision rule, which is a materially
     bigger project than a simulator patch and was not attempted.
  2. **Tested `simulate_drawn()` with truncation removed** (`n_target=None`
     instead of cropping to the real count) -- the specific mechanism the
     previous session's diagnosis pointed at. Real-vs-simulated `gap_p90`
     barely moved (e.g. Hynek Schlawack: 0.617h gap with truncation, 0.617h
     without -- identical to 3 decimal places) and adversarial AUC was
     marginally *worse* (0.895 vs 0.890 with truncation kept). **This
     falsifies the truncation hypothesis**: temporal compression from
     capping the array to `n_target` is not what's driving `gap_p90`.
     Truncation is left in place (no reason to remove it; it isn't the
     problem and the untruncated version is not better).

  Net effect of this session's investigation: two specific, previously-
  plausible mechanisms ruled out with direct tests, not just abandoned.
  Best remaining hypothesis (stated as a hypothesis, not re-tested): the
  entire family of "draw the next span/dormancy duration from a fitted
  marginal, i.i.d. or lag-1-correlated" generators -- `simulate_drawn()`
  included -- may be structurally unable to reproduce genuine regime-level
  clustering in real absence behaviour (a multi-month quiet stretch as one
  correlated low-activity period, not a single long draw from a duration
  distribution). Testing that would mean modelling regime duration
  directly, e.g. a third latent state or explicit run-length structure on
  top of the existing two-state HSMM -- a bigger change than anything
  attempted so far in this repo, flagged for a future session rather than
  rushed.
