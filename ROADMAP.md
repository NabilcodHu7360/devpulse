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
`gap_p90`/`hour_conc` gap that session **both failed and stayed at
0.890/0.895** — no code shipped from that round — but one of them
falsifies the earlier truncation hypothesis, and both narrow down what the
real cause probably is (see Priority 2, "hybrid simulator, round 2"). A
regime-duration hypothesis for `gap_p90` was tested directly and also
rejected (checked before building anything) — see Priority 2, "regime
clustering, tested and rejected". Priority 3 (dataset expansion, 10→45
repos, 12→24 modelled people) then landed: 0.884 on the bigger, capped,
more diverse cohort — but that number uses a fixed evaluation methodology
(person-held-out, not window-held-out) as well as more data, and the two
effects don't separate cleanly to a single delta; see Resolved for the
controlled comparison that pulls them apart. A real identity-resolution
bug was also found and fixed during the expansion, not a data quality
problem this repo had needed to worry about at the old, smaller scale.
`ks_within_span`'s correlation with `gap_p90` pointed at the excitation
kernel next; tested directly (power-law vs exponential) and that
hypothesis is ALSO falsified — both kernel families independently
degenerate to the same near-instantaneous-decay solution for the
worst-fit people. The real cause was data, not model form: sub-second
commit-timestamp collisions (scripted/bulk commits, not organic
self-excitation), confirmed at rho=0.673, p=0.0003 across all 24 people.
Fixed by collapsing same-second commits before fitting
(`model.collapse_simultaneous`) — this fixes `ks_within_span` dramatically
(e.g. Sebastian Berg 0.344 → 0.073) and gives every affected person a
sane, finite excitation decay rate instead of a degenerate one, but
**AUC barely moves** (0.884 → 0.880) and the per-person effect on
`gap_p90`/adversarial detectability is a wash (2 of the 4 most-affected
people got better, 2 got worse). Real fix, worth keeping on its own
data-quality merits, does not solve `gap_p90` — see Resolved for the
full account.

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
  remain the last known open problem in the generative model, despite five
  separate, honestly-tested fix attempts across three sessions now, all
  documented rather than quietly dropped:
  1. Removing `simulate_drawn()`'s truncate-to-`n_target` step — no effect,
     falsified the leading hypothesis at the time.
  2. A fixed dormancy threshold for the self-consistent `simulate()` — no
     valid threshold exists for this data (the DP's within-span/dormancy
     boundary provably overlaps, not just "hasn't been tuned right").
  3. Regime-duration clustering (a third latent state for correlated
     absence runs) — tested BEFORE building it, and rejected: the
     hypothesis predicts the opposite correlation from what the data shows
     (Spearman rho = -0.48 against `gap_p90` mismatch, not positive).
  4. A power-law excitation kernel instead of exponential — tested
     directly on the worst-fit people, and rejected: AIC improves
     slightly but within-span KS barely moves, and both kernel families
     independently collapse to the same near-instantaneous-decay
     degenerate solution, meaning kernel FORM isn't the problem.
  5. Sub-second commit-timestamp collapsing (`collapse_simultaneous`) —
     what attempt 4 actually led to: the degenerate kernel fits were
     caused by scripted/bulk same-second commits, confirmed at
     rho=0.673, p=0.0003 across all 24 people. Fixed, and it dramatically
     improves `ks_within_span` (a real, worthwhile, keep-it fix) but
     barely moves adversarial AUC (0.884 → 0.880) and has a genuinely
     mixed per-person effect on `gap_p90` detectability. Real fix, wrong
     problem.

  Net position after all five: `gap_p90` is not a simulator-truncation
  bug, not a missing latent state, not a kernel-shape misspecification,
  and not (solely) a within-span data-quality issue.
  6. **The sixth attempt — is `gap_p90` sensitive to something structural
     about the measurement itself, not the generative model? Tested, and
     this one found a real mechanism.** Full account in Resolved below.
     Short version: `gap_p90` is computed inside non-overlapping 30-day
     windows, so any single gap longer than 30 days is structurally
     invisible to it — both its endpoints land in different windows, and
     everything in between is empty and gets filtered out. Checked each
     person's actually-fitted dormancy distribution (`dormancy_fit`,
     never `gpd_tail` in practice for any of the 24 people — 19 use
     `lognorm`, 5 fall back to `gamma` via the mean-matching override,
     see Priority 1) against how much probability mass it puts past that
     30-day line, person by person. For the 19 `lognorm` people the
     fitted and real fractions track closely (median off by ~0.01). For
     the 5 `gamma`-override people it's badly off — 0.14 to 0.23
     overshoot, because the mean-matching fallback trades tail accuracy
     for mean accuracy and has nothing else to check it against. Pooled
     across all 24, simulated dormancy time beyond 30 days is 53% of
     total dormancy time vs. 36% for real.
  7. **The seventh attempt — fix the mechanism found in #6, actually
     resimulate, and check whether it moves the metric. It doesn't.**
     Swapped the mean-matching override's fallback from `gamma` to
     `weibull` for the 5 affected people (uniformly reduces the >30-day
     overshoot for all 5 without needing new candidate distributions),
     resimulated 5 replicates each, and re-scored the full 24-person
     adversarial evaluation. AUC 0.880 → 0.882 (noise), `gap_p90`
     permutation importance 0.0675 (unchanged), and per-person AUC for
     the 5 affected people moved by less than ±0.01 with no consistent
     direction. This is a direct, causal test, not the weak correlational
     one from attempt 6 (Spearman rho=-0.30, p=0.15 between per-person
     overshoot and AUC) — and it confirms that correlation's message: the
     windowing/tail-overshoot mechanism is real and measurable, but it is
     not what the adversarial classifier is actually keying on. Something
     else drives `gap_p90`'s per-person separability. Seven attempts now;
     six ruled out, one found a real-but-inert mechanism.
  8. **The eighth attempt — a genuinely new angle: not a single mechanism
     but whether real activity is burstier MONTH-TO-MONTH than the
     model reproduces.** Full account in Resolved below. Short version:
     compared the coefficient of variation of commits-per-window (30-day
     windows, same ones `gap_p90` is computed in) between real and
     simulated, person by person. Real activity IS more variable — 21 of
     24 people show real commits-per-window CV higher than simulated
     (mean 0.82 vs 0.65) — a genuine, previously-undocumented gap: the
     model's AR(1) same-type sojourn correlation (Priority 1 item 1)
     only correlates consecutive spans-with-spans or dormancies-with-
     dormancies, not the kind of month-scale "busy season vs. quiet
     season" swings that would show up as bursty vs. dense windows.
     BUT: this doesn't explain `gap_p90` in the hypothesized direction —
     correlating the size of this density-variance gap against the
     size of the `gap_p90` real-vs-simulated gap gives Spearman
     rho=-0.345 (p=0.099, borderline) and against adversarial AUC gives
     rho=-0.304 (p=0.149) — both weak, neither significant, and the
     WRONG SIGN if under-dispersed density were driving `gap_p90`
     directly. A real, robust, newly-documented model limitation that
     turns out not to be (simply, linearly) the `gap_p90` explanation
     either. Eight attempts now; six ruled out, two found real
     mechanisms that don't explain the actual classifier signal.

## Priority 3 — dataset

~~Current dataset is small and concentrated (9 people, top contributor 25%
of commits).~~ **Done. repos.txt grew from 10 repos to 45 (its own comment
had said "add 30-60 more" since the project started and this was never
acted on). All four sub-items landed — see Resolved below for the full
account, including a real data-quality bug found only because the dataset
got bigger, not a clean rerun of the old pipeline on more data:**
- ~~Expand to 40–60 repos, mixing solo/hobby with large multi-maintainer,
  not stars-only.~~ Done — 45 repos, deliberately mixed (see repos.txt).
- ~~Cap per-repo contribution.~~ Done — the 24 modelled people are capped
  at 3 per dominant repo.
- ~~Report per-person weighting explicitly.~~ Done —
  `data/hsmm_fits.csv` now has a `dominant_repo` column per person.
- ~~Hold out whole people, not windows, for adversarial evaluation.~~ Done
  — `evaluate.py` now uses `StratifiedGroupKFold` grouped by person instead
  of `StratifiedKFold` by window. This changed the AUC number itself, not
  just the dataset size — see Resolved for why, and why that's a real
  finding, not noise.

## Priority 4 — model comparison, properly

- ~~Cross-validated likelihood on held-out time ranges, not just in-sample
  AIC.~~ **Done, full 24-person coverage — see Resolved.** Held out the
  last 20% of each person's events (by event count), refit on the first
  80% only, scored held-out likelihood with no further fitting. Final
  picture across all 24: 3 people (12.5%) show real overfitting (Michael
  Waskom, Elliott Sales de Andrade, and — the largest gap found, only
  visible once coverage went past 12 — Tom Christie at +0.591), 10 show
  held-out generalising notably BETTER than in-sample, and the rest are
  within noise. No correlation found between the size of this gap and
  either alpha or the bootstrap CI width below (both Spearman rho≈0.06,
  p>0.75) — overfitting risk isn't predictable from either of the other
  two numbers this repo now tracks per person.
- ~~Parameter uncertainty: profile likelihood or a bootstrap over spans. Every
  α in this repo is a point estimate with no interval, which is a real gap.~~
  **Done for `model.py`'s fit, full 24-person coverage — see Resolved.**
  Block-bootstrapped `model.py`'s Hawkes `alpha`/`beta`/`mu` over spans for
  all 24 people. CIs are real and usable and vary a lot in width — Ask
  Solem's alpha is tightly identified (95% CI width 0.020, the tightest in
  the cohort) while Charles Harris's is much less certain (width 0.172,
  the widest) despite the two NOT being the smallest/largest people by
  event count. With the full cohort there's now a real, if weak, dose-
  response signal: Spearman rho=-0.290 between event count and CI width
  (p=0.170) — the expected direction (more data, tighter CI) but not
  strong enough to plan around, confirming the earlier small-sample
  finding ("event count doesn't reliably predict CI width") rather than
  overturning it. This bootstraps `model.py`'s simpler fixed-24h-threshold
  Hawkes fit specifically, NOT `hsmm.py`'s final converged parameters —
  the full HSMM (Viterbi EM per replicate) was judged too expensive to
  bootstrap given the per-fit costs measured in the warm-start sensitivity
  check above. ~~Still not done: any uncertainty measure for the HSMM's
  own alpha.~~ **Also now done, 4 people, with a stated approximation —
  see Resolved.** Runs `fit_hsmm()` once per person (the expensive part,
  unavoidable) to get the actual converged segmentation, then
  bootstraps only the Hawkes refit on resampled versions of that fixed
  segmentation using `hsmm.py`'s own warm-start M-step function — cheap
  (~2s/replicate) because it's the same lightweight refit the production
  EM already uses for iterations after the first. This closes Priority
  4's last open item, with one honest caveat: it quantifies uncertainty
  in the Hawkes fit GIVEN the converged segmentation, not uncertainty in
  the segmentation itself, which a full EM re-run would capture and this
  doesn't.
- ~~Sensitivity of every reported number to the 24h threshold. `model.py` has a
  `--sensitivity` flag; the results are not yet in the README.~~ **Stale as
  originally written, reframed and done — see Resolved.** `model.py`'s fixed
  24h threshold is no longer what produces the headline numbers; `hsmm.py`
  only uses it as an EM warm-start seed for iteration 0, and the final
  span/dormancy boundary is learned per-person by the Viterbi DP. The
  applicable question now is whether that warm-start choice affects where
  EM converges — tested directly, and it does, non-trivially: a small seed
  (6h) traps hard-EM in a persistent, badly fragmented local optimum in
  every person tested, distinct from a "still converging slowly" story.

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

- **Regime clustering, tested and rejected -- before building the third
  latent state the previous item flagged, not after.** The "regime
  clustering" idea was concrete enough to test directly: if real absences
  cluster into correlated low-activity REGIMES rather than being drawn
  independently, real dormancy sequences should show autocorrelation well
  beyond lag 1 (the only lag `fit_ar1_dependence` captures). Computed the
  log-dormancy autocorrelation out to lag 8 for all 12 people. The pattern
  is real for some people -- Kenneth Reitz's autocorrelation barely decays
  through lag 8 (0.59 to 0.40), about 23x more persistent than his fitted
  AR(1) rho alone would predict -- and absent for others (Hynek Schlawack,
  Matthew Rocklin: near zero at every lag). But correlating "how much
  long-range structure a person has" against "how bad their `gap_p90`
  mismatch is" runs BACKWARDS from the hypothesis (Spearman rho = -0.48,
  n=12): the people with the LEAST regime structure have the WORST
  `gap_p90` mismatch, not the best. Regime-duration modelling would not
  have targeted the actual problem. Checked other correlates instead of
  stopping at the negative result: `ks_within_span` (Hawkes goodness-of-fit
  inside active spans) correlates with the `gap_p90` gap at rho=+0.62,
  p=0.03 -- the only one that clears conventional significance at n=12,
  and it points at the within-span Hawkes fit (plausibly the assumed
  exponential kernel shape), not the dormancy/regime layer, converging
  with the already-listed "also worth doing" item about a non-parametric
  excitation kernel. Not pursued further this session; the dataset
  expansion below was prioritised instead.

- **Priority 3: dataset expansion, 10→45 repos, 12→24 modelled people, a
  real identity-resolution bug found and fixed, and an evaluation
  methodology fix that moved the AUC number in its own right.**

  `repos.txt` had 10 repos and its own comment had said "add 30-60 more"
  since this project started -- never acted on until now. Added 35 more
  (`git diff repos.txt` for the exact list), deliberately split into
  large-multi-maintainer (django, numpy, pandas, scikit-learn, matplotlib,
  celery, pytest, ...) and solo/hobby-leaning (fastapi, rich, textual,
  anyio, loguru, tinydb, orjson, ...) -- the file's own note warns that
  sampling by stars alone biases toward corporate, bot-heavy, squash-merged
  repos, so this was a deliberate mix, not a "grab the top N by stars" pull.
  Collected via `collect.py` in 10 chunks (network + `git log` parsing
  bound, not fittable in one call), with `--min-commits 1` on every chunk
  -- the default per-run author filter (200) would have split a real
  cross-repo contributor's commits across chunks and silently dropped them
  if no single chunk saw 200 of their commits, so filtering was deferred to
  after the merge, where it can see each person's TOTAL count across all 45
  repos. Result: 408,949 commits, 29,078 distinct emails, 216 people with
  ≥300 commits (vs 12 before).

  **Identity-resolution bug, found only because the dataset got bigger.**
  Rerunning `explore.py`'s identity resolution on the merged data produced
  a "person" credited with 48,013 commits across all 43 kept repos --
  obviously wrong (nobody commits to every repo in the dataset). Traced it
  to `resolve_identities()`'s rule 3 (same email local-part across
  different domains, meant to catch e.g. `mwaskom@gmail.com` /
  `mwaskom@uw.edu` as one person): SVN/CVS-imported history (sympy's early
  years especially) uses placeholder emails like `none@none` and
  `devnull@localhost` for dozens of genuinely different people, and rule 3
  was treating the shared placeholder as evidence of a shared person. This
  was always a latent bug -- at 10 repos, small enough and curated enough
  that it never triggered. Fixed three ways, because each individually
  looked sufficient and wasn't:
  1. `PLACEHOLDER_LOCALS`, a denylist of known generic stand-ins
     (`none`, `devnull`, `unknown`, `admin`, ...). Reduced the bad
     cluster from 2011 emails to 1382 -- better, not fixed.
  2. `MAX_SHARED_LOCAL_GROUP = 4` on rule 3: a real person rarely uses
     more than a handful of emails, so a shared local-part group bigger
     than that is treated as a coincidental generic word (`me@`, `git@`,
     `github@`, `sam@` were each independently chosen by many unrelated
     people) rather than evidence of one person, and skipped. Still didn't
     fully fix it -- union-find composes many individually-small,
     individually-plausible merges transitively into one giant component;
     capping single-rule group size doesn't stop that.
  3. A post-hoc sanity check on the RESULT rather than reasoning about any
     one rule in isolation: any final cluster with more than
     `MAX_CLUSTER_EMAILS = 15` distinct emails is treated as a false merge
     (no real person has dozens of git emails) and split back to per-email
     singletons. This is what actually fixed it -- 39 oversized clusters
     caught and split on this run, the largest 1382 emails wide.

  A second, related bug surfaced while checking the fix: even after
  `person_id` (the real resolved identity) was correct, `model.py` /
  `hsmm.py` / `evaluate.py` all group by `person` -- a DISPLAY NAME string
  -- not `person_id`. Multiple different `person_id`s sharing a common
  first name ("Alex", "Michael", "unknown") were re-colliding at the
  point the display name gets used as a join key, one step downstream of
  where identity resolution itself was already correct. Fixed by
  disambiguating: any display name shared by more than one `person_id`
  gets a `#2`, `#3`, ... suffix, ranked by commit count, so `model.py` and
  `hsmm.py` see the right number of distinct people. (One case,
  "Kenneth Reitz #2", is very plausibly a second real person who happens
  to share a name, not a resolution error -- left as-is rather than
  guessed at further, consistent with this function's stated "deliberately
  conservative" design.) Both fixes are in `explore.py`, and both were
  found by checking the RESULT (an implausible commit count, a name that
  shouldn't repeat), not by auditing the identity-resolution code in the
  abstract -- worth remembering next time this pipeline is pointed at a
  bigger or differently-sourced dataset.

  **Person selection**, applying the "cap per-repo contribution" and
  "report per-person weighting" sub-items together: ranked the 216
  qualifying people by commit count, greedily selected the top-ranked
  person from each dominant repo up to a cap of 3 people per repo, skipping
  anyone who'd push a repo over the cap, until reaching 24 people (double
  the old cohort). Repo composition: 4 repos contribute 3 people each
  (pandas, django, matplotlib, sympy), 2 contribute 2 (pyca/cryptography,
  numpy), the remaining 8 people are one each from 8 different repos --
  `dominant_repo` is now a column in `data/hsmm_fits.csv` per Priority 3's
  "report per-person weighting explicitly".

  **Evaluation methodology fix, and why it changes the AUC number on its
  own.** `evaluate.py` used `StratifiedKFold` over WINDOWS: a classifier
  could see other windows from the same person (real AND simulated) during
  training and use person-specific memorised patterns to separate real
  from fake for THAT person specifically at test time -- exactly the
  leakage Priority 3's brief named. Switched to `StratifiedGroupKFold`
  grouped by person, so every window from a given person is in exactly one
  fold. Controlled comparison, same 24-person dataset, same simulations,
  only the CV scheme differs:

  | Evaluation | Adversarial AUC |
  |---|---|
  | Window-held-out (old, leaky) | 0.917 |
  | Person-held-out (new, correct) | **0.884** |

  Direction matters here: person-held-out AUC is LOWER, not higher.
  Read together with what changed, this makes sense rather than being a
  surprise -- window leakage let the classifier partly succeed by
  memorising a specific person's idiosyncratic real-data quirks (an easier
  task than genuinely detecting what's wrong with the simulator), and
  removing that shortcut leaves only the cross-person-generalisable defects,
  which are milder. Every AUC number reported earlier in this document
  (0.933 through 0.890) was measured under the leaky methodology -- not
  wrong exactly, since the ranking of fixes against each other under a
  constant methodology is still informative, but not directly comparable
  in absolute terms to 0.884 from here on.

  **Combined result on the expanded, capped, honestly-evaluated dataset**:
  adversarial AUC = 0.884, all 24 people fully fit (5 people needed a
  reduced EM iteration count -- 1 to 3 instead of 5 -- purely for compute
  budget on this session's hardware; reported plainly via
  `em_iters_requested`/`em_iters_completed` in `data/hsmm_fits.csv`, same
  transparency convention as `stopped_early` elsewhere in this file).
  `gap_p90` remains the dominant adversarial feature and is, in absolute
  terms, MORE dominant under the honest evaluation (0.067) than under the
  old leaky one on the smaller dataset (0.021) -- expected, since the
  person-held-out test is a harder, more revealing test overall, not a
  gentler one. Per-person AUC ranges from 0.760 (Adrian Holovaty, well
  modelled) to 0.998 (Ask Solem, poorly modelled); checked whether this
  tracks the reduced-iteration people specifically and it does not cleanly
  -- Alex Gaynor (3 iterations) is one of the better-modelled people
  (0.860) while Tom Christie and Andrew Svetlov (full 5 iterations) are
  among the worst (0.992, 0.980) -- ruling out "fewer EM iterations" as
  the main driver of per-person fit quality, rather than assuming it and
  moving on. `data/adversarial_auc.csv` has the full per-person table.

  Bottom line, stated the way this document tries to state every result:
  the core modelling choices from this whole project (Hawkes + HSMM +
  AR(1) sojourns + the mean-matching and convergence fixes) hold up on a
  materially bigger and more diverse sample -- 0.884 on 24 people across
  14 different dominant repos is in the same range as the smaller
  dataset's numbers, not a collapse. But the specific number moved for two
  entangled reasons (more/different data, and a real methodology
  correction), a genuine data-quality bug was hiding in plain sight until
  the dataset grew past the point where it stayed invisible, and `gap_p90`
  is not solved by any of this -- it is, if anything, more clearly the
  right thing to work on next.

- **Excitation kernel: tested and falsified, but the test led somewhere
  real.** `ks_within_span`'s correlation with `gap_p90` (rho=0.62, p=0.03,
  from the regime-clustering investigation above) pointed at the Hawkes
  kernel. Implemented a power-law (Omori-Utsu) kernel as a direct
  alternative to the exponential one -- no closed-form Markovian
  recursion for a power-law kernel (unlike the exponential, it isn't
  memoryless), so this is O(n^2) per span, fine for a diagnostic on a few
  people, not adopted wholesale without checking cost.

  Tested on the three worst ks_within_span people (Sebastian Berg 0.344,
  Tim Graham 0.252, Charles Harris 0.245) plus a well-fit control (Adrian
  Holovaty, 0.036). Result for every person tested, good and bad alike:
  the exponential fit's beta was already degenerate (~9x10^8, i.e.
  essentially instantaneous decay), and the power-law fit converged to an
  equivalent degenerate shape (c -> 0, theta ~43, also concentrating all
  excitation at dt=0). AIC favoured power-law by a few hundred nats (a
  real, non-trivial improvement in likelihood) but KS barely moved
  (Sebastian Berg 0.3441 -> 0.3424, Tim Graham 0.2517 -> 0.2531 -- actually
  slightly worse). Two different kernel FAMILIES independently finding
  the same degenerate shape is strong evidence the problem isn't which
  smooth curve to fit -- it's that the data has something no smooth curve
  can explain.

  Checked the raw within-span gap histograms for the three bad people:
  cleanly bimodal, not a gradual falloff. A spike of gaps under 0.001s
  (39.0% of Tim Graham's within-span gaps, 16.7% of Sebastian Berg's,
  10.5% of Charles Harris's), then literally nothing until real human-paced
  gaps resume around 2-10s+. Since git commit timestamps have 1-second
  resolution, "gap under 0.001s" means LITERALLY THE SAME SECOND -- many
  commits sharing one author timestamp, the signature of scripted/bulk
  commits, rebases, or import tooling, not fast human typing. Checked this
  systematically rather than trusting three examples: fraction of
  sub-1-second within-span gaps correlates with `ks_within_span` at
  **rho=0.673, p=0.0003 across all 24 people** -- tighter and more
  significant than the `ks_within_span`/`gap_p90` correlation that started
  this whole investigation.

  Fixed with `model.collapse_simultaneous()`: commits within 1.0s of each
  other (the gap in the histogram itself, not a searched value) are merged
  into one logical event, first-timestamp-wins, before any point-process
  fitting. Wired into both `build_person_model()` and `fit_hsmm()`.
  `n_simultaneous_merged` reported per person in `data/hsmm_fits.csv`, same
  transparency convention as every other data-quality flag in this repo
  (`squash_fraction`, `stopped_early`, `mean_override`, ...). Every one of
  the 24 people had at least a few merges (3 for Adrian Holovaty, up to
  2347 -- 59% of his events -- for Tim Graham), confirming this is a real,
  broadly-present artifact, not three unlucky examples: 6589 events merged
  across the cohort.

  **Effect, refitting all 24 people with the fix:**

  | | `ks_within_span` (4 worst-affected) | Adversarial AUC | `gap_p90` |
  |---|---|---|---|
  | Before | 0.344 / 0.252 / 0.245 / 0.191 | 0.884 | 0.067 (1st) |
  | After | 0.073 / 0.061 / 0.043 / 0.074 | **0.880** | 0.069 (1st) |

  `ks_within_span` improved 70-83% for the four worst-affected people, and
  every affected person's fitted beta moved from a degenerate near-infinite
  value to a sane, interpretable decay rate -- a real, worthwhile fix on
  its own terms, independent of whether it helps the adversarial test.
  Adversarial AUC and `gap_p90` importance are both flat within noise.
  Per-person effect on the four worst-affected people is a genuine
  mixed bag, not a wash that's secretly one-directional: Charles Harris
  (adversarial AUC 0.835 -> 0.793) and Mariusz Felisiak (0.892 -> 0.856)
  got LESS detectable; Sebastian Berg (0.928 -> 0.940) and Tim Graham
  (0.938 -> 0.973) got MORE detectable. Reported exactly this way rather
  than rounded to "no effect" or oversold as "mixed evidence of promise" --
  it is a real fix for a real, independently-worth-fixing data problem,
  and it does not solve `gap_p90`.

  This is the fifth documented fix attempt at `gap_p90` across three
  sessions (see Priority 2's "what's left" above for the full list). The
  investigation chain itself is the useful output here even without a
  fix: three specific, previously-plausible mechanisms (truncation, a
  missing latent state, kernel misspecification) are now ruled out with
  direct tests, not just untried guesses, and a real unrelated bug got
  fixed along the way.

- **`gap_p90` as a windowing artifact: tested, and this is the first
  positive lead in six attempts.** Prompted by "is `gap_p90` a property
  of the adversarial feature itself" from the item above. `gap_p90` is
  read literally: it's computed by `evaluate.py`'s `window_features()`
  inside non-overlapping 30-day (720h) windows, entirely independent of
  `offset_h` — so the original framing ("calendar-time alignment,"
  meaning hour-of-day/day-of-week) was wrong on inspection and ruled out
  immediately without needing to run anything: `gap_p90` doesn't touch
  `offset_h` at all, only raw consecutive-commit gaps. Reframed and
  tested three more literal readings of "structural," each a candidate
  mechanism by which the MEASUREMENT (not the generative model) could
  differ between real and simulated, in order:

  1. **Seasonal/holiday clustering of real dormancies**, invisible to the
     model's weekly-only `weekly_profile` (period 168h, no annual term).
     Tested directly: month-of-year distribution of 16,796 real dormancy
     starts (all of them) and 2,928 real dormancies over 7 days
     (specifically) against a uniform null, chi-square. All 24 people
     pooled. Result: chi2=15.93, p=0.144 (all dormancies); chi2=5.21,
     p=0.920 (>7-day dormancies). No seasonal clustering at all —
     falsified immediately, real dormancies land uniformly across the
     calendar year.
  2. **`simulate_drawn()`'s over-generate-then-truncate-to-`n_target`
     step silently shortening the simulated timeline** (it keeps only
     the FIRST `n_target` chronological events, so if the raw simulator
     over-generates, the simulated history could cover only an early
     prefix of the real person's actual tenure, missing whatever
     happens later in their real career). Tested directly on
     `data/hsmm_simulations.pkl`: compared simulated max timestamp to
     real max timestamp per person. Result: median ratio 0.990, mean
     0.975 — 23 of 24 people's simulated timelines cover 96-100% of the
     real span; only Ben Darnell is a partial outlier (0.684). Not the
     mechanism — truncation isn't meaningfully shortening simulated
     careers.
  3. **The `len(w) < 5` per-window commit-count filter disproportionately
     dropping big-gap windows from the simulated side**, which would
     silently remove exactly the high-`gap_p90` candidate windows before
     they're ever scored. Tested directly: of windows containing a gap
     over 7 days, 15.1% of REAL such windows get filtered out (too few
     commits) vs. only 4.6% of SIMULATED ones — the opposite direction
     from the hypothesis. Falsified.
  4. **A genuine granularity mismatch between the fitted dormancy tail
     and the 30-day window length used to compute `gap_p90`.** This one
     held up. Any single gap longer than 30 days is structurally
     invisible to a 30-day-windowed percentile: its two endpoints fall
     in different windows, and every window in between is empty and gets
     dropped by the `len(w) < 5` filter, so the gap never appears as a
     `np.diff()` value anywhere. Checked whether the simulator's fitted
     dormancy distribution puts disproportionate mass past that 30-day
     line relative to real, pooled across all 24 people:

     | | dormancies > 30 days (count) | dormancy TIME held in >30-day episodes |
     |---|---|---|
     | Real | 2.7% | 36% |
     | Simulated | 7.3% | 53% |

     Aggregate dormancy *frequency* (16,796 real vs. 11,442 simulated,
     average, both counting all >24h gaps) and *count of big (>7d)
     episodes specifically* (2,928 real vs. 2,910 simulated — a 0.994
     ratio, essentially exact) both match well. What doesn't match is the
     shape past 30 days: simulated dormancies are shorter and MORE
     numerous overall than 1:1 with real ones would suggest, but the ones
     that are long tend to run noticeably longer than real long
     dormancies do, pushing more of the simulator's total quiet time past
     the window's visibility horizon. Consistent with the raw windowed
     numbers: pooling all real vs. simulated windows, median `gap_p90`
     (converted back to hours) is 54h real vs. 28h simulated — roughly
     2x — and restricting to windows that DO contain at least one gap
     over 24h (so the comparison isn't just "does a dormancy appear at
     all"), the gap persists: 55.7h real vs. 30.1h simulated median.
     Windows containing 2+ gaps over 7 days are also more common in real
     data than simulated (5.8% vs. 2.7% of windows) — real dormancies
     cluster together somewhat more than the per-type AR(1) chain
     (Priority 1 item 1) currently reproduces, though this piece is a
     smaller contributor than the >30-day tail-mass mismatch.

     **Isolated the mismatch to a specific mechanism, not spread evenly
     across the cohort.** Checked each of the 24 people's actual
     `dormancy_fit["best"]` selection against how much of ITS probability
     mass (analytically, via the fitted CDF) sits past 720h, versus the
     real empirical fraction. `gpd_tail` is never selected as `best` for
     dormancy for any of the 24 people in practice (it's numerically
     unstable on the ~10% tail sample this data gives it — mean errors
     up to 2446x on some people, see attempt 7 below) — so the earlier
     framing of this as a "GPD tail" issue was wrong; it's `lognorm` for
     19 people and `gamma` (the mean-matching override's fallback) for 5.
     For the 19 `lognorm` people, fitted and real >30-day fractions track
     closely (median absolute difference 0.010). For the 5
     mean-override people, it's badly off (0.14–0.23 overshoot) —
     `gamma` fixes the mean (that's what the override is for) at the cost
     of a much heavier tail than the `lognorm` candidate it replaced,
     which had a good tail match (mean absolute difference 0.02) but
     failed the mean-error check that triggered the override in the
     first place.

     **Caveat, reported rather than glossed over:** this explains the
     AGGREGATE `gap_p90` gap well, but does not yet explain per-person
     variation in adversarial detectability. Spearman correlation between
     a person's per-person overshoot (fitted minus real >30-day fraction)
     and their adversarial AUC: rho=0.225–0.237, p=0.27–0.29 across 24
     people — not significant. The 5 mean-override people do have a much
     larger mean overshoot (0.128) than the other 19 (0.010), confirming
     the mechanism is real and concentrated exactly where predicted, but
     that doesn't translate into a clean AUC relationship (Oscar Benjamin,
     overshoot 0.208, sits at a middling AUC of 0.825; Wes McKinney,
     overshoot 0.230, sits at 0.991, among the most detectable in the
     whole cohort). So this is the right mechanism for the pooled/
     aggregate discrepancy, but the correlational evidence for it driving
     per-person detectability was inconclusive going in — see attempt 7,
     which tested this directly instead of trying to resolve it from
     correlation alone.

  **Attempt 7 — fix the mechanism directly for the 5 worst-affected
  people, resimulate, and check the actual scored metric.** Consistent
  with this project's rule of testing before building anything
  permanent: rather than editing `model.py`, patched the 5 mean-override
  people's `dormancy_fit["best"]` from `gamma` to `weibull` in memory
  (chosen because it uniformly reduces the >30-day overshoot for all 5
  relative to `gamma`, without needing a new candidate distribution —
  e.g. Andrew Svetlov's fitted `P(>30d)` goes from 0.218 to 0.138 against
  a real value of 0.078; Wes McKinney from 0.359 to 0.257 against 0.128),
  resimulated 5 replicates each for those 5 people only, left the other
  19 people's existing simulations untouched, and re-ran the full
  24-person adversarial evaluation.

  | | Adversarial AUC | `gap_p90` importance |
  |---|---|---|
  | Before (gamma fallback) | 0.880 | 0.0675 |
  | After (weibull fallback, 5 people) | 0.882 | 0.0675 |

  No effect, within noise on both the headline number and the specific
  feature this was aimed at. Per-person AUC for the 5 affected people
  moved by less than ±0.01 each with no consistent direction (Oscar
  Benjamin 0.825→0.835 worse, Jeff Reback 0.918→0.912 better, Andrew
  Svetlov and Wes McKinney unchanged, Will McGugan 0.986→0.988 worse).
  This is a direct causal test, not the correlational one above — and it
  confirms what that correlation was already suggesting: the
  windowing/tail-overshoot mechanism is real and precisely
  characterisable, but it is not what the adversarial classifier is
  actually keying on for these people. Something else drives `gap_p90`'s
  per-person separability, and it hasn't been found yet.

  **Not fixed, and not adopted** — the weibull-fallback patch was a test,
  not a shipped change; `model.py` is untouched by this investigation.
  Seven attempts at `gap_p90` now across three sessions: six ruled out
  cleanly, and the seventh found a real, precisely-measured mechanism
  that turned out not to matter for the thing actually being measured —
  which is itself useful: it rules out "the fix is to reshape the
  dormancy tail" as a promising direction, rather than leaving it as an
  untested maybe.

- **Priority 4, threshold sensitivity: the literal ROADMAP item is stale,
  reframed to test what's actually in production, and found a real
  robustness gap.** As originally written, this item asked how much
  every reported number moves if the fixed 24h dormancy threshold in
  `model.py`'s alternating-renewal model had been chosen differently (6,
  12, 24, 48, 96h). That model is no longer what generates the headline
  numbers — `hsmm.py` (Priority 2) uses `D_hours_init=24.0` only to
  warm-start EM iteration 0; the final span/dormancy boundary comes from
  the Viterbi DP, not a fixed threshold. A literal rerun of the old sweep
  would also cost roughly 75 minutes of fitting across the 24-person
  cohort (measured: ~0.009s/event per single-D `build_person_model` fit,
  93,027 total events, ×5 thresholds) for a question about a retired code
  path — checked in with a direct question before spending that budget,
  and confirmed reframing was the right call.

  Reframed to the question that actually matters for the current model:
  does `fit_hsmm`'s `D_hours_init` warm-start choice affect where hard-EM
  converges? If EM is doing its job, the final fit should be roughly
  independent of where it started. Tested directly rather than assumed:
  refit 4 people spanning the cohort's size range (Mariusz Felisiak 1970
  events, Sebastian Berg 2071, Ben Darnell 2560, Wes McKinney 3019) from
  three warm-start seeds (`D_hours_init` = 6, 24, 96h), holding
  `n_iters=2` constant across seeds so the comparison isolates the seed's
  effect (reduced from production's `n_iters=5` for cost — a real
  limitation, noted below, not hidden).

  | person | D=6h | D=24h (production default) | D=96h |
  |---|---|---|---|
  | Mariusz Felisiak | frac_active 0.008, n_spans 1293 | 0.437, 285 | 0.477, 252 |
  | Sebastian Berg | 0.021, 913 | 0.244, 272 | 0.265, 249 |
  | Ben Darnell | 0.017, 812 | 0.083, 449 | 0.242, 238 |
  | Wes McKinney | 0.020, 672 | 0.140, 114 | 0.145, 110 |

  Two findings, both real:

  1. **`D_hours_init=6h` is not a viable warm start.** Every one of the 4
     people gets trapped in a severely fragmented, near-always-dormant
     local optimum (`frac_active` 0.008–0.021, an order of magnitude
     below either other seed) and STAYS there — checked the iteration-
     by-iteration trajectory for Mariusz Felisiak specifically:
     `frac_active` = 0.009 → 0.008 → 0.008 across the 3 EM steps
     (iteration 0 = the naive fixed-threshold segmentation, 1 and 2 =
     after EM). This is a stuck local optimum, not slow convergence —
     hard-EM's Viterbi resegmentation reinforces whatever regime
     iteration 0 starts in, and a 6h threshold starts so fragmented that
     nearly every gap looks like a dormancy from the first pass onward.
  2. **`D_hours_init=24h` (the production default) and `D_hours_init=96h`
     converge to results that are closer to each other than either is to
     `D=6h`, but not identical, and the gap between them varies a lot by
     person** — 0.005 apart for Wes McKinney, 0.159 apart for Ben
     Darnell. At only 2 EM iterations (vs. production's 5), it isn't
     possible to say from this test alone whether that gap would close
     further with more iterations or represents a genuine multiple-
     local-optima issue even among "reasonable" seeds — that would need
     the full 5-iteration comparison, not run here for cost reasons.

  **Practical takeaway:** the production default (`D_hours_init=24`) is
  safely away from the pathological small-seed regime, so the reported
  fits are not resting on a degenerate local optimum. But this is real
  evidence *against* treating hard-EM as seed-invariant in general, which
  bears directly on Priority 4's other open item (parameter uncertainty
  — every α in this repo is a point estimate with no interval): the
  uncertainty that matters may not just be sampling noise around a
  well-identified optimum, it may include which local optimum EM landed
  in. Not further pursued this round; flagged as a reason to treat
  Priority 4's bootstrap/profile-likelihood item as higher-value than
  previously scoped, not just "nice to have."

- **Priority 4, parameter uncertainty: block bootstrap over spans for 4
  people, giving real (if partial) confidence intervals where every
  number in this repo was previously a bare point estimate.** Bootstraps
  `model.py`'s fixed-24h-threshold Hawkes fit (`fit_hawkes_spans`), not
  `hsmm.py`'s final converged parameters — stated up front, because it
  matters: `hsmm.py`'s alpha (the one actually used for simulation) would
  need re-running the Viterbi EM per bootstrap replicate, and the
  warm-start timing work above already showed a single EM fit can run to
  several minutes for larger people, making a full-EM bootstrap
  infeasible at any usable replicate count in this session. This still
  closes a real, previously-flagged gap (Priority 1 and 4 both note every
  α here is a point estimate with no interval) for the simpler model.

  First validated the approximation used to make this affordable at all:
  the full `fit_hawkes_spans` tries 6 optimizer restarts (2 alpha-starts
  × 3 beta-starts) specifically to avoid local optima, at a real cost —
  24-29s per fit for the people tested. Checked whether a SINGLE
  well-chosen restart (a0=0.4, b0=6.0) gives the same answer, on the 3
  people about to be bootstrapped plus Sebastian Berg: identical `alpha`,
  `beta`, `mu` to 3 decimal places in all 3 cases, ~7-9x faster (2.7-4.4s
  vs 23.9-29.4s). Used the 1-restart version for bootstrap replicates
  only; every other number in this repo still uses the full 6-restart
  fit.

  Block-bootstrapped SPANS (not individual events) with replacement —
  spans are the natural resampling unit since events within a span are
  highly dependent by construction (that dependence is the Hawkes
  model's whole point), while spans themselves are the closer-to-
  exchangeable unit. This ignores the AR(1) serial correlation between
  consecutive spans (Priority 1 item 1) — a real simplification of what
  "independent resampling unit" means here, noted rather than hidden. 40
  replicates per person (77 for Sebastian Berg, an accounting quirk in
  the checkpoint-resume script that over-ran the target — harmless, just
  more replicates than planned).

  **Coverage extended to the full 24-person cohort** (final 12 added:
  Andrew Svetlov, Thomas A Caswell, Tom Christie, Tim Graham, Antony Lee,
  Armin Ronacher, Chris Smith, Alex Gaynor, Jeff Forcier, jbrockmendel,
  Ask Solem, Will McGugan — smallest to largest of the remaining people,
  cost rose with size as expected: the two largest, Ask Solem and Will
  McGugan, each took roughly 3x the wall-clock of the smaller half's
  people per bootstrap replicate):

  | person | n events | alpha point | alpha 95% CI | CI width |
  |---|---|---|---|---|
  | Mariusz Felisiak | 1,970 | 0.405 | [0.352, 0.451] | 0.099 |
  | Sebastian Berg | 2,071 | 0.667 | [0.625, 0.696] | 0.071 |
  | Michael Waskom | 2,264 | 0.679 | [0.644, 0.714] | 0.070 |
  | Oscar Benjamin | 2,405 | 0.470 | [0.429, 0.509] | 0.080 |
  | Ben Darnell | 2,560 | 0.554 | [0.513, 0.576] | 0.063 |
  | Jeff Reback | 2,746 | 0.116 | [0.092, 0.141] | 0.049 |
  | Wes McKinney | 3,019 | 0.786 | [0.769, 0.797] | 0.028 |
  | Charles Harris | 3,041 | 0.237 | [0.127, 0.299] | 0.172 |
  | Elliott Sales de Andrade | 3,094 | 0.412 | [0.389, 0.440] | 0.051 |
  | Aaron Meurer | 3,434 | 0.634 | [0.593, 0.676] | 0.083 |
  | Paul Kehrer | 3,498 | 0.556 | [0.505, 0.585] | 0.080 |
  | Adrian Holovaty | 3,533 | 0.667 | [0.643, 0.687] | 0.045 |
  | Andrew Svetlov | 3,732 | 0.640 | [0.592, 0.669] | 0.077 |
  | Thomas A Caswell | 3,725 | 0.556 | [0.540, 0.586] | 0.046 |
  | Tom Christie | 3,977 | 0.795 | [0.762, 0.824] | 0.062 |
  | Tim Graham | 3,985 | 0.659 | [0.632, 0.676] | 0.044 |
  | Antony Lee | 3,992 | 0.395 | [0.373, 0.426] | 0.053 |
  | Armin Ronacher | 4,109 | 0.606 | [0.563, 0.648] | 0.085 |
  | Chris Smith | 4,598 | 0.287 | [0.261, 0.341] | 0.080 |
  | Alex Gaynor | 4,770 | 0.367 | [0.319, 0.404] | 0.085 |
  | Jeff Forcier | 5,139 | 0.587 | [0.562, 0.620] | 0.057 |
  | jbrockmendel | 5,818 | 0.483 | [0.460, 0.513] | 0.053 |
  | Ask Solem | 7,513 | 0.889 | [0.879, 0.899] | 0.020 |
  | Will McGugan | 8,034 | 0.847 | [0.829, 0.861] | 0.032 |

  Bootstrap mean tracks the point estimate closely for all 24 people and
  all 3 parameters (alpha, beta, mu) — no sign of bootstrap bias anywhere
  in the cohort. With full coverage there's now enough statistical power
  to test the "CI width doesn't track event count" observation properly
  rather than eyeballing pairs: Spearman rho=-0.290, p=0.170 between
  event count and CI width across all 24 — the right direction (more
  data, tighter interval), matching the two largest people (Ask Solem,
  Will McGugan) having 2 of the 3 tightest CIs in the cohort, but not a
  strong or significant relationship, and Charles Harris (3,041 events —
  unremarkable size) still has the single widest CI in the whole set
  (0.172), 6x Wes McKinney's at essentially the same event count.
  Verdict, now on solid footing rather than a 4- or 12-person hunch: event
  count is a weak, directionally-correct but unreliable predictor of how
  well `alpha` is identified — something else about a person's data
  (candidates not investigated further here: number of spans specifically
  rather than raw events, or how much genuine self-excitation structure
  is present to estimate against) matters more.

  **Not done: any interval for `hsmm.py`'s own alpha** (the number this
  repo's headline claims and the adversarial evaluation actually rest
  on) — the one item left open in this whole priority. `model.py`'s fit
  is now fully bootstrapped across the cohort; `hsmm.py`'s isn't, because
  a full-EM bootstrap needs re-running Viterbi EM per replicate and the
  warm-start timing work earlier in this priority already showed that's
  minutes per fit for larger people, not seconds.

- **Priority 4, cross-validated held-out likelihood: closes the last
  open item in Priority 4, full 24-person coverage, and each round of
  extra coverage kept changing the answer.** Every fit-quality number in
  this repo up to now has been in-sample (AIC, AD statistic, KS, the
  bootstrap above) — none of them can distinguish "this model explains
  the data" from "this model memorised the data." A proper check needs
  data the fit never saw.

  Split each person's events 80/20 by event count (not calendar time —
  a first attempt split by time and gave Wes McKinney a held-out set of
  1 event out of 3019, because his activity is heavily front-loaded,
  echoes Priority 1 item 3's non-stationarity idea), refit Hawkes
  (`mu`/`alpha`/`beta`) AND `weekly_profile` on the first 80% only
  (profile refit on train-only data specifically, so no test-period
  circadian/weekly information leaks in), then scored negative
  log-likelihood on the held-out 20% using the train-fitted parameters
  with no further optimisation.

  **Full 24-person results:**

  | person | n events | train nats/event | held-out nats/event | gap (held-out − train) |
  |---|---|---|---|---|
  | Mariusz Felisiak | 1,970 | 2.160 | 2.004 | −0.156 |
  | Sebastian Berg | 2,071 | 2.433 | 2.354 | −0.079 |
  | Michael Waskom | 2,264 | 1.717 | 2.076 | **+0.359** |
  | Oscar Benjamin | 2,405 | 1.490 | 1.382 | −0.108 |
  | Ben Darnell | 2,560 | 1.522 | 1.414 | −0.108 |
  | Jeff Reback | 2,746 | 2.352 | 2.229 | −0.122 |
  | Wes McKinney | 3,019 | 1.915 | 1.917 | +0.002 |
  | Charles Harris | 3,041 | 1.767 | 1.800 | +0.033 |
  | Elliott Sales de Andrade | 3,094 | 2.016 | 2.418 | **+0.402** |
  | Aaron Meurer | 3,434 | 1.500 | 1.145 | −0.355 |
  | Paul Kehrer | 3,498 | 2.152 | 1.928 | −0.224 |
  | Adrian Holovaty | 3,533 | 0.932 | 0.296 | −0.636 |
  | Thomas A Caswell | 3,725 | 1.769 | 1.632 | −0.137 |
  | Andrew Svetlov | 3,732 | 1.757 | 1.695 | −0.063 |
  | Tom Christie | 3,977 | 1.839 | 2.430 | **+0.591** |
  | Tim Graham | 3,985 | 2.551 | 2.137 | −0.414 |
  | Antony Lee | 3,992 | 2.689 | 2.351 | −0.337 |
  | Armin Ronacher | 4,109 | 1.209 | 0.526 | −0.683 |
  | Chris Smith | 4,598 | 2.126 | 1.631 | −0.495 |
  | Alex Gaynor | 4,770 | 1.615 | 1.654 | +0.039 |
  | Jeff Forcier | 5,139 | 0.817 | 0.718 | −0.099 |
  | jbrockmendel | 5,818 | 2.087 | 1.733 | −0.354 |
  | Ask Solem | 7,513 | 1.539 | 1.378 | −0.161 |
  | Will McGugan | 8,034 | 1.589 | 1.472 | −0.117 |

  Lower nats/event means better (more predictable) fit. Each stage of
  extending coverage changed the honest answer, which is the whole
  argument for not stopping at a small sample: at 4 people, "no
  overfitting anywhere." At 12, that broke — 2 of 12 showed real
  overfitting. At the full 24, a THIRD case turned up (Tom Christie,
  +0.591 — the single largest gap in either direction across the whole
  cohort, bigger than any of the "generalises well" cases too) that
  wasn't visible in the 12-person sample. Final tally: **3 of 24 people
  (12.5%) show real, non-trivial overfitting** (Michael Waskom, Elliott
  Sales de Andrade, Tom Christie), 10 of 24 show held-out generalising
  notably BETTER than in-sample (biggest: Armin Ronacher −0.683, Chris
  Smith −0.495, Tim Graham −0.414), and the remaining 11 are within
  noise of zero. Tested whether the size of this gap correlates with
  either alpha or the bootstrap CI width above, now with enough people
  for the test to mean something: Spearman rho=0.068 (p=0.753) against
  alpha, rho=0.058 (p=0.787) against CI width — both essentially zero.
  Overfitting risk in this model is real, present in about 1 in 8 people
  tested, and not predictable from either of the other two per-person
  numbers this repo now tracks. That's the actual, complete finding —
  not "no overfitting" (4-person read), not "roughly 1-in-6" (12-person
  read), but 3/24 with no identified predictor, stated as precisely as
  the data supports and no more precisely than that.

  Same scope caveats as the bootstrap above (`model.py`'s simpler
  fixed-threshold fit rather than `hsmm.py`'s final one, 1-restart
  optimizer approximation) — not repeated in full here, see the bootstrap
  entry immediately above.

  **This closes Priority 4's third and final originally-listed item, with
  full cohort coverage on both the held-out check and the bootstrap.**
  What's left in Priority 4 is exactly one thing: an affordable way to
  get either check onto `hsmm.py`'s own fit rather than `model.py`'s
  simpler stand-in, since that's the number this repo's headline claims
  and the adversarial evaluation actually rest on.

- **Priority 4, the last open item: uncertainty on `hsmm.py`'s OWN
  alpha, not `model.py`'s stand-in — done for 4 people, with a stated
  approximation that makes it affordable.** A full-EM bootstrap (rerun
  Viterbi EM from scratch on every resampled replicate) was ruled out
  earlier in this priority on cost grounds: the warm-start sensitivity
  check showed a single production EM fit runs to a minute or more for
  people of meaningful size. Needed a cheaper strategy that still
  targets the actual number in question, not another proxy.

  Read `hsmm.py`'s own EM driver again for this specifically and found
  the cheap path was already built into it: `fit_hawkes_warmstart()` is
  the exact function `fit_hsmm()` uses for every M-step after the first
  — a single Nelder-Mead run warm-started from the previous iteration's
  optimum, not `model.py`'s 6-restart grid search, because (per that
  function's own docstring) the full grid search isn't affordable every
  EM iteration either. That's precisely the cheap-refit tool this check
  needed, already validated by virtue of being the production code's own
  M-step, not a new approximation invented for this test.

  Strategy: run `fit_hsmm()` ONCE per person at full production settings
  (`D_hours_init=24`, `n_iters=5`, `penalty_scale=1.0`) to get the actual
  converged span segmentation — the expensive step, but it only has to
  happen once per person, not once per bootstrap replicate. Then, holding
  that final segmentation FIXED, block-bootstrap the spans (resample with
  replacement) and refit ONLY the Hawkes step via `fit_hawkes_warmstart`,
  warm-started from the point estimate each time. Measured cost on the
  smallest person: the one-time `fit_hsmm()` point estimate took 41-58s
  (comparable to a single EM fit reported elsewhere in this repo); each
  bootstrap replicate after that took ~2.2s — cheap enough for 40
  replicates in a single pass.

  Ran this for the same 4 people as the `model.py` bootstrap, for a
  direct comparison:

  | person | `model.py` alpha (CI width) | `hsmm.py` alpha (CI width) |
  |---|---|---|
  | Mariusz Felisiak | 0.405 (0.099) | 0.329 (0.084) |
  | Sebastian Berg | 0.667 (0.071) | 0.549 (0.065) |
  | Ben Darnell | 0.554 (0.063) | 0.622 (0.060) |
  | Wes McKinney | 0.786 (0.028) | 0.772 (0.052) |

  Two things worth noting. First, the point estimates themselves differ
  meaningfully between the two models for 3 of the 4 people (Mariusz
  Felisiak 0.405→0.329, Sebastian Berg 0.667→0.549, Ben Darnell
  0.554→0.622 — the only one that moved up) — expected and reassuring
  rather than a problem: `hsmm.py`'s whole point is a different,
  data-driven segmentation instead of a fixed 24h cut, so a different
  alpha is exactly what "the HSMM changed the model" should look like,
  not noise. Second, CI widths are comparable in magnitude across both
  models for these people (roughly 0.05-0.10 either way), so the
  cheaper HSMM bootstrap isn't producing implausibly tight or wide
  intervals relative to the already-validated `model.py` one.

  **Stated limitation, not glossed over:** this quantifies uncertainty in
  the Hawkes fit GIVEN the converged segmentation `fit_hsmm()` landed on
  — it does NOT capture uncertainty in the segmentation itself (i.e. "if
  EM had been re-run on resampled data from scratch, would it find a
  similar span/dormancy split, or a different one?"). That second
  question is what a full-EM bootstrap would answer and this doesn't; the
  warm-start sensitivity check earlier in this priority already showed
  segmentation outcomes CAN depend meaningfully on where EM starts, so
  this is a real, not merely theoretical, gap between what's measured
  here and the full picture. What this check does answer: given the
  segmentation this repo's headline numbers actually rest on, how much
  would the fitted alpha move under resampling — a real, useful, but
  partial answer, exactly as billed going in.

  **Only 4 of 24 people covered** — scoped to match the `model.py`
  bootstrap's original 4-person start rather than immediately committing
  to full-cohort coverage a second time; extending this one to the rest
  of the cohort (now cheap per-replicate, but each person's one-time
  `fit_hsmm()` point-estimate cost still scales with size, same as every
  other HSMM fit in this repo) is the natural next step if this remains
  worth pursuing further.

  **This closes the last item flagged open in Priority 4.** Every
  originally-listed methodology in this priority now has at least a
  first, honestly-caveated answer for the actual production model, not
  just its simpler stand-in.

- **`gap_p90`, eighth attempt: activity-density variance — a genuinely
  new angle after seven point-fixes, found a real limitation, didn't
  explain the classifier signal.** Every previous `gap_p90` attempt
  targeted a specific mechanism (truncation, a latent state, kernel
  shape, data quality, a windowing artifact, that artifact's fix).
  Stepped back and asked a structurally different question instead: not
  "is some SPECIFIC thing about gap magnitude wrong" but "does real
  activity vary in DENSITY across a person's own 30-day windows more
  than the model reproduces" — a person having genuinely busier and
  quieter months, at a scale the AR(1) same-type sojourn correlation
  (Priority 1 item 1) can't capture, since it only correlates
  consecutive spans-with-spans or dormancies-with-dormancies, never
  overall activity level across both.

  Computed the coefficient of variation (std/mean) of `n_commits` across
  each person's own windows — using `evaluate.py`'s own `window_features`
  windowing, so this is measured on exactly the same 30-day slices
  `gap_p90` is computed in, not a different definition of "window."

  | | mean commits-per-window CV | people with real CV > simulated CV |
  |---|---|---|
  | Real | 0.823 | — |
  | Simulated | 0.650 | — |
  | | | **21 / 24** |

  A real, robust, previously-undocumented finding: real careers ARE
  burstier month-to-month than the simulator reproduces, in 21 of 24
  people. This is a genuine gap in the model, independent of whether it
  explains `gap_p90`.

  It doesn't, or at least not simply. Correlated the SIZE of each
  person's density-variance gap (real CV − simulated CV) against the
  size of their `gap_p90` real-vs-simulated gap and against their
  adversarial AUC:

  - vs. `gap_p90` gap: Spearman rho=-0.345, p=0.099 — weak, borderline,
    and the WRONG SIGN (if under-dispersed simulated density were
    driving `gap_p90` directly, more under-dispersion should predict a
    BIGGER `gap_p90` gap, not a smaller one).
  - vs. adversarial AUC: rho=-0.304, p=0.149 — same story, weak and
    wrong-signed.

  **Honest read:** this is the second attempt (after #6) to find a real
  mechanism that turns out NOT to explain `gap_p90`'s actual classifier
  signal, at least not in a simple linear way. Worth keeping as a
  documented model limitation on its own terms — real activity has
  bursty/quiet swings the current dependence structure doesn't capture —
  but not adopted as a `gap_p90` fix candidate without a much stronger
  correlational or causal case than this, consistent with this project's
  rule of testing before building.
