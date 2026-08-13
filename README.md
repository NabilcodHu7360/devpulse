# Commit Timing: a point-process model of developer activity

License: AGPL v3 &middot; [Citation](CITATION.cff)

A reproducible research pipeline for modelling the timing structure of
individual developers' commit histories, mined from public GitHub
repositories. The pipeline combines self-exciting (Hawkes) point processes
with a learned two-state hidden semi-Markov model (HSMM) for
active/dormant segmentation, and validates every model not just by
goodness-of-fit but by an adversarial classifier that tries to tell real
commit histories from simulated ones.

**Scope:** this repository analyzes commit *timestamps* (when commits
happen), not commit *content* or code changes. It mines public commit
metadata via `git log` on cloned repositories; it does not read or store
source diffs.

## Overview

How do real developers commit? Not "how often" — what is the *shape* of the
process? This repo mines commit histories from public repositories, fits a
sequence of point-process models to individual developers' timing, and tests
them by simulation.

The short answer: commit timing is strongly self-exciting with an excitation
half-life of roughly 10–40 minutes, and it used to be punctuated by absences
no self-exciting process could generate on its own. The first part was easy
to model. The second wasn't — until a proper latent-state model (a two-state
hidden semi-Markov chain, M5) closed most of that gap. This repo documents
both how the simple version failed and what it took to fix it.

## Key capabilities

- Git commit-history mining with bot filtering and squash/rebase-workflow
  detection (`collect.py`)
- Author identity resolution across emails and display names, with
  false-merge detection (`explore.py`)
- Five progressively more capable timing models: Poisson, inhomogeneous
  Poisson, modulated Hawkes, Hawkes + fixed dormancy threshold, and a
  two-state HSMM with Hawkes emission (`fit_hawkes.py`, `model.py`,
  `hsmm.py`)
- Simulation-based validation: an adversarial gradient-boosted classifier
  trained to distinguish real commit histories from model-simulated ones,
  held out by person (`evaluate.py`)
- Parameter-uncertainty quantification: block bootstrap over spans and
  cross-validated held-out likelihood, covering the full 24-person cohort
- Every negative result — falsified hypotheses, fixes that didn't move
  the target metric, mechanisms found but not causal — documented with
  the same rigor as positive findings (`ROADMAP.md`)

## Software architecture

This is a command-line research pipeline, not a service: each stage is a
standalone script that reads/writes to `data/` and `figs/`, run in
sequence.

```
collect.py       clone repos, parse git log, filter bots and squash workflows
explore.py       identity resolution, burstiness stats, session segmentation
fit_hawkes.py    M1 Poisson -> M2 inhomogeneous Poisson -> M3 modulated Hawkes
model.py         M4 alternating renewal: Hawkes + fixed 24h dormancy threshold
hsmm.py          M5 two-state hidden semi-Markov model: learned active/dormant
                 segmentation, Hawkes emission in the active state
evaluate.py      adversarial evaluation: can a classifier tell real from fake?
```

## Repository layout

```
proj_activity/
|-- collect.py          Commit-history mining (stage 1)
|-- explore.py           Identity resolution, session segmentation (stage 2)
|-- fit_hawkes.py        Poisson -> Hawkes model family (stage 3)
|-- model.py             Hawkes + fixed-threshold dormancy model (stage 4)
|-- hsmm.py               Two-state HSMM, the production model (stage 5)
|-- evaluate.py          Adversarial real-vs-simulated evaluation (stage 6)
|-- repos.txt            List of source repositories to mine
|-- data/                Mined commit data (parquet); gitignored
|-- cache/                 Intermediate fit caches; gitignored
|-- figs/                Generated figures; gitignored
|-- README.md            This file
|-- ROADMAP.md           Full evidence log: every attempt, positive and negative
|-- LICENSE              GNU AGPL v3 or later
|-- CITATION.cff         Citation metadata
|-- CODE_OF_CONDUCT.md   Contributor Covenant
|-- CONTRIBUTING.md      Contribution conventions for this repo
`-- SECURITY.md          Vulnerability reporting policy
```

## Installation

Requirements:

```
pandas pyarrow numpy scipy matplotlib scikit-learn
```

Plus `git` on `PATH` (used to clone and read commit history from source
repositories).

```
git clone https://github.com/NabilcodHu7360/devpulse.git
cd devpulse
pip install pandas pyarrow numpy scipy matplotlib scikit-learn
```

## Running the pipeline

```bash
python collect.py --repos repos.txt --out data
python explore.py --data data --figs figs
python fit_hawkes.py --data data --figs figs
python model.py --data data --figs figs --simulate 5
python hsmm.py --data data --figs figs --simulate 5
python evaluate.py --data data --figs figs
```

## Headline results

| Finding | Value |
|---|---|
| Branching ratio α (commits triggered per commit) | 0.44 – 0.87 |
| Excitation half-life | 3.6 – 22 min |
| KS statistic, Poisson → Hawkes | 0.38–0.78 → 0.08–0.15 |
| KS within active spans (best model) | 0.03 – 0.14 |
| Adversarial AUC, M4 (fixed 24h threshold) | 0.951 (was 0.933) |
| Adversarial AUC, M5 (two-state HSMM) | 0.895 |
| Adversarial AUC, M5 + mean-matching fix | 0.909 |
| Adversarial AUC, M5 + EM convergence fix | 0.890 |
| Adversarial AUC, 24 people / 45 repos, held out by person | 0.884 |
| **+ sub-second commit-collapsing fix (see below)** | **0.880** |

The last two rows aren't directly comparable to the ones above — see
below, the number changed for entangled reasons, not one clean fix each
time — and the very last row is barely different from the one above it: a
real, worthwhile data-quality fix that didn't move this particular number.

That AUC column is the one that matters. A gradient-boosted classifier
separates simulated histories from real ones despite excellent goodness-of-fit
statistics — less separably than it used to, though. The 0.933 → ~0.96 shift
is mostly a dataset-size artifact (7 → 12 qualifying people since 0.933 was
recorded), not a regression. Two targeted fixes to the sojourn layer (better
tail distributions, dependence between consecutive sojourns — `ROADMAP.md`
Resolved, Priority 1) then brought AUC to 0.951, a small, real improvement
that left `n_active_days` — the single largest detection feature throughout —
essentially unchanged. Replacing the fixed 24h dormancy threshold with a
proper two-state HSMM (`hsmm.py`, Priority 2) did far more: AUC to 0.895 and
`n_active_days` from 1st to 5th place in feature importance, six times the
combined movement of both sojourn-layer fixes. A follow-up fix to the
sojourn-duration fitter (`fit_positive()` now checks that the selected
distribution matches the empirical *mean*, not just its tail shape)
substantially fixed under-generation of simulated events — but raised AUC
slightly rather than lowering it, and made `gap_p90` *more* dominant, not
less, ruling out under-generation as `gap_p90`/`hour_conc`'s cause. Digging
into why led to the EM convergence guard: 3 of 12 people weren't fully
converging (a training instability, found and contained but not solved at
the time). Diagnosed as a `penalty_scale` that was too weak for the
smaller-N people specifically; doubling it (0.5 → 1.0, tested against both
the failing people and working controls before adopting) got all 12 people
to converge, AUC to 0.890, and `gap_p90` importance roughly halved (0.043 →
0.021) — below its original post-HSMM value. `hour_conc`/`gap_p90` are
still the top two features. Two further fix attempts both came back
negative: removing `simulate_drawn()`'s truncation didn't move `gap_p90`
at all (falsifying that hypothesis), and switching to the truncation-free
`simulate()` no longer causes runaway now that alpha is under control, but
under-generates broadly instead, because there's no single dormancy
threshold that separates "within span" from "dormancy" for this data — the
two classes' gap-length ranges provably overlap. Current best guess is a
structurally different problem: independent (even correlated) per-
dormancy sampling can't reproduce genuine regime-level clustering of
absences the way real behaviour does — tested directly and also ruled out
(see below). See `ROADMAP.md` Resolved for every comparison table and the
full root-cause writeups.

The regime-clustering guess was checked before building anything: real
dormancy autocorrelation does persist well past lag 1 for some people
(Kenneth Reitz's barely decays through lag 8), but correlating that
persistence against how bad each person's `gap_p90` mismatch is runs
BACKWARDS from the hypothesis (Spearman ρ = -0.48) — the least-structured
people have the worst mismatch, not the most-structured ones. A different
correlate came back significant instead: `ks_within_span` (ρ = +0.62,
p = 0.03), pointing at the within-span Hawkes fit rather than the
dormancy layer.

That result is what prompted Priority 3 (dataset expansion) instead of a
third latent state: `repos.txt` had said "add 30-60 more" since this
project started and never had. Grew it from 10 repos to 45, deliberately
mixing large multi-maintainer projects with solo/hobby-leaning ones, and
modelled 24 people (capped at 3 per dominant repo, up from 12 uncapped).
That surfaced a real bug: identity resolution merged 2066 emails into one
fake "person" spanning every repo in the dataset, via `none@none` /
`devnull@localhost` SVN-import placeholders and ordinary short local-parts
(`me@`, `git@`, `github@`) that many unrelated people happened to share —
invisible at 10 repos, unmissable at 45. Fixed with a denylist, a
group-size cap, and (the part that actually worked) a post-hoc check that
splits any implausibly large cluster back to singletons rather than
trusting any single rule. `evaluate.py` was also fixed to hold out whole
people, not windows (Priority 3's methodology item) — on the same 24-person
dataset, that alone moves AUC from 0.917 (window-held-out, leaky) to 0.884
(person-held-out, honest), in the opposite direction leakage would
predict: the classifier was partly succeeding by memorising person-specific
quirks, and removing that shortcut leaves a MILDER, more general defect.
Net result: the model's core choices hold up on a bigger, more diverse,
capped sample (0.884 across 14 different dominant repos, not a collapse),
`gap_p90` is still the dominant feature and more clearly the next thing to
work on, and the identity-resolution fix matters independently of any of
this project's modelling questions. Full account in `ROADMAP.md` Resolved.

The `ks_within_span` lead was followed up directly: implemented a
power-law excitation kernel as an alternative to the exponential one and
tested it on the worst-fit people. Falsified too — AIC improves slightly,
but within-span KS barely moves, and both kernel families independently
collapse to the same degenerate near-instantaneous-decay solution. That
degeneracy was the real clue: these people's within-span gap histograms
are cleanly bimodal, a spike of exact-zero-second gaps (multiple commits
sharing one git author timestamp — 39% of Tim Graham's within-span gaps,
17% of Sebastian Berg's) and then nothing until real human-paced gaps
resume. Checked systematically, not just on the bad examples: fraction of
sub-second gaps correlates with `ks_within_span` at ρ = 0.673, p = 0.0003
across all 24 people — tighter than the correlation that started this
whole thread. Same-second commits are almost certainly scripted or bulk
operations, not typing speed. Fixed by collapsing them into one logical
event before fitting (`model.collapse_simultaneous()`), which improves
`ks_within_span` dramatically for the affected people (e.g. Sebastian
Berg 0.344 → 0.073) and replaces degenerate near-infinite decay rates
with sane, interpretable ones — a real fix, worth keeping on data-quality
grounds alone. But adversarial AUC barely moves (0.884 → 0.880) and the
per-person effect on `gap_p90` detectability is a genuine mixed bag (two
of the four most-affected people got harder to detect, two got easier).
Real fix, not the `gap_p90` fix. Five separate, honestly-tested mechanisms
for `gap_p90` across three sessions are now ruled out this way — see
`ROADMAP.md` Resolved, Priority 2, for the full list and what's left
untried.

The model went from a good *description* and a poor *generator* to a
meaningfully better generator, and the gap between description and
generation — while smaller — is still the main result here.

## What each stage found

**Data collection.** Sampling is the hard part, not parsing. Repos using
squash-merge or rebase workflows have had their original commit timing
overwritten — the fraction of commits whose author and committer timestamps
differ by over a minute detects this, and repos above 50% are dropped
(`tqdm/tqdm` failed this check). Bots are filtered by name and email pattern.
Author-local timezone is recovered from the git commit offset, without which
all circadian structure smears into a flat 24-hour distribution.

**Identity resolution.** Keying on email splits one person across addresses;
keying on name merges distinct people. A union-find over three rules
(normalised name match, email local-part matching a name form, shared local-part
across domains) merged `mwaskom` / `Michael Waskom` and two Kenneth Reitz
identities. Gaps must be recomputed *after* merging, since merging changes
which commits are adjacent.

**Session segmentation.** Log-gap distributions are bimodal, so the antimode of
a fitted 2-component mixture gives a per-person session threshold rather than
the conventional arbitrary 90 minutes. Derived thresholds range from 64 to
1,728 minutes — a 27× spread, meaning any universal threshold is wrong for most
individuals. Where the components overlap (separation < 0.8) the antimode is
unstable and the code falls back to a quantile, reporting which authors this
affected.

**Model comparison.** Every author sits far from the Poisson point in the
burstiness–memory plane (burstiness 0.34–0.83, memory 0.03–0.60). Adding
circadian modulation to a Poisson model made AIC *worse* for several authors —
real structure does not help a model that is misspecified elsewhere.
The Hawkes process cuts KS statistics by 5–8×.

**Where Hawkes breaks.** Time-rescaling QQ plots track the diagonal to roughly
the 95th percentile, then peel upward for every single author, in the same
direction: long gaps are systematically underestimated. One background rate
cannot represent a person who is absent for three weeks.

**The HSMM (M5).** Letting the model choose its own active/dormant
segmentation instead of imposing a 24h cutoff mostly agreed with the fixed
threshold in direction but not in degree: for 9 of 12 people it converged on
*fewer, longer* active spans than the threshold found (e.g. Kenneth Reitz:
6.9% of time active under the 24h rule → 20.0% under the HSMM), meaning the
threshold was cutting some genuinely continuous active stretches into
several artificially separate ones. See "Negative results" below for what it
took to get there.

## Negative results, kept deliberately

These were mistakes made during development. They are more instructive than the
things that worked, so they are documented rather than quietly fixed.

**1. A threshold that measured lunch and was named dormancy.**
The first attempt picked the dormancy threshold as the antimode of a
3-component log-gap mixture. It selected **3.4 hours** and reported
`frac_time_dormant = 99%`. Both are technically correct and useless: at K=3 the
"overnight" and "away for a month" regimes are not separable, and a 3-hour
threshold makes every night's sleep an absence. The threshold is now an
explicit modelling choice (default 24h) with a `--sensitivity` mode reporting
how much conclusions move across 6/12/24/48/96 hours.

**2. Good KS on an exam with the hard questions removed.**
Within-span KS reached 0.027 — near-perfect — while the simulator was visibly
missing the entire long-gap lobe of the distribution. The reason: the KS test
was run *within active spans*, i.e. on data with the long gaps deleted. A
goodness-of-fit statistic computed on the subset a model handles well is not
evidence about the model. This is why `evaluate.py` exists.

**3. Two ways to simulate, both wrong, in informative directions.**
- *Drawn spans* (`--sim-mode drawn`): span duration sampled from a fitted
  distribution, events generated inside it. Over-generates by ~7×, because span
  length and event count are the same underlying process and sampling them
  independently double-counts.
- *Endogenous spans* (`--sim-mode endogenous`): the span ends when the process
  goes quiet for longer than D. Over-generates by ~90×, and the reason is the
  interesting part — within a span the fitted background rate produces a commit
  every few minutes, so a 24-hour endogenous silence essentially never occurs.
  **The process cannot generate its own absences.**

That second failure is an argument by elimination: span termination is
*exogenous*. It is not a decay of the excitation, it is a person leaving. Which
means the correct model needs a latent state, not a cleverer threshold.

**6. Hard-EM's degenerate fixed point: giving the model freedom made it too
free.** Building that latent-state model (`hsmm.py`) meant replacing the 24h
threshold with a learned active/dormant segmentation (a DP over the actual
commit events, not hourly bins — infeasible at this timeline length, see
`hsmm.py`'s docstring). The first working version of that DP, run without
any guardrails, did not converge — it diverged. Each E-step's segmentation
is, by construction, whatever makes the *current* Hawkes and duration fits
look best, so refitting on that segmentation looks even more extreme, which
fragments the next E-step's segmentation further. One person's span count
grew 149 → 205 → 370 → 572 → 606 over 5 iterations, `frac_time_active`
collapsed from 3.7% to 0.07%, and the Hawkes branching ratio was driven to
exactly 1.0 — pure self-excitation, zero background rate. Not a coding bug:
the DP's incremental Hawkes log-likelihood was verified by hand against the
direct formula first, and the divergence is a real selection-bias loop
(jointly choosing which data to score a model on *and* the model's own
parameters is a well-known way to overfit). Fixed with three independent,
explicitly-justified guards — a branching-ratio cap grounded in this
dataset's own observed range (not tuned to suppress the instability), a
15-minute floor below which a gap can never be scored as a state
transition, and a BIC-style per-transition complexity penalty, the standard
regulariser changepoint-detection methods use for exactly this failure mode
— plus a fragmentation-ratio stopping rule as a stated last resort for the
people the first three guards don't fully stabilise. With the BIC penalty
at its textbook constant, 9 of 12 people converged cleanly and 3 still hit
the stopping rule. Diagnosed (not guessed) why those three specifically:
`em_history` showed two distinct routes to the same pathology — two people
pinned at the alpha cap and kept fragmenting anyway, one person fragmented
without alpha approaching the cap at all (beta climbed instead). All three
were among the smaller-N people in the dataset, where a penalty that only
scales with ln(N) is weakest in absolute terms. Doubling the penalty scale
(0.5 → 1.0), tested against the 3 failing people and 2 already-converging
controls before adopting, got all 12 people to converge — and the controls
converged *more* cleanly, not worse. Full account, including why each
guard's value is what it is, in `ROADMAP.md` Resolved.

**4. A better-fitting tail that didn't fix anything.**
`gap_p90` was the single strongest adversarial-classifier feature, which
pointed at the sojourn distributions' upper tail. `fit_positive()` was
extended with a fourth candidate (gamma body + generalised-Pareto tail above
the 90th percentile, `SplicedGPD` in `model.py`) and model selection was
switched from aggregate AIC to an Anderson-Darling statistic, which weights
the tail instead of the bulk. Measured on identical Hawkes fits so only the
selection rule differs: AUC 0.960 → 0.957, `gap_p90` importance 0.0065 →
0.0032. The tail fit is measurably better (`gap_p90` importance roughly
halved) and it doesn't matter, because `n_active_days` — 4-8× larger than
`gap_p90` in both conditions — never moves. Also notable: dormancy duration
(the distribution that actually generates the long absences, as opposed to
span duration) selected log-normal under both AIC and Anderson-Darling for
every one of the 12 people, even with a real heavy-tailed alternative on
offer. The defect isn't which distribution family gets fit — it's that
sojourns are drawn independently at all. See `ROADMAP.md`, Resolved, item 2,
for the full table.

**5. Correlating sojourns with themselves wasn't enough either.**
Item 4's own conclusion was tested directly: `model.py` now fits a lag-1
autocorrelation (`fit_ar1_dependence`) per person, separately for the span
sequence and the dormancy sequence, via a Gaussian copula, and simulation
draws each new duration correlated with the previous duration of the same
type (`ar1_step`) instead of independently. The dependence is real — every
one of the 12 people has positive rho for both span (0.05-0.24) and dormancy
(0.11-0.41), dormancy consistently more autocorrelated than span, exactly the
"regimes persist" pattern the theory predicted. Measured on identical Hawkes
and marginal fits so only dependence on/off differs: AUC 0.955 → 0.951,
`n_active_days` importance 0.0276 → 0.0256 (down about 7%). Right direction,
still nowhere near enough — and `commits_per_active_day` got *worse*, 0.0017
→ 0.0133, roughly 8x. Best guess why: correlating span and dormancy
*durations* with their own past doesn't reproduce a coherent busy day the way
real regimes do, because the Hawkes background rate μ is fixed regardless of
which regime a span belongs to. A long span drawn from the AR(1) chain isn't
necessarily busier, just longer, so span-length clustering doesn't reliably
produce the commit-volume clustering real "busy months" have. Two
independently-motivated, individually-cheap fixes to the sojourn layer (this
one and item 4) together move AUC by about a point and a half and leave the
dominant feature almost exactly where it started — see `ROADMAP.md`,
Resolved, item 1, for the comparison table. That result is what promotes the
HSMM (a single latent state driving Hawkes rate and both sojourn
distributions together, rather than three separately-fit pieces) over a third
cheap fix.

**7. Fixing under-generation raised AUC instead of lowering it.**
Post-HSMM, `simulate_drawn()` was under-generating events for several
people (one: 208-634 simulated vs 1417 real). Root cause: `fit_positive()`
selects by Anderson-Darling statistic, which is tail-weighted but doesn't
specifically weight the *mean* — for HSMM's more heavy-tailed span
durations, the AD-preferred distribution's mean was badly wrong even
though its tail shape looked fine (one person: Weibull mean 0.43h fitted
vs 1.62h empirical, 73% error), and `simulate_drawn()` uses that mean to
decide how much total active time to generate. Fixed with a mean-matching
override: fall back from the AD-best candidate to whichever candidate best
matches the empirical mean when the AD-best's mean is off by more than
20%, reported per-fit (`mean_override`) same as every other selection
change in this repo. Event-count accuracy improved substantially (mean
absolute error 11.8%, several people now exact) — but adversarial AUC went
*up*, 0.895 → 0.909, and `gap_p90` became *more* dominant (0.028 → 0.043),
not less. That result rules out under-generation as the cause of
`gap_p90`/`hour_conc`, and digging into why surfaced a different,
structural cause: `simulate_drawn()` truncates over-long simulated
sequences to match the real event *count*, which squeezes that many events
into less real time than the person actually used — shrinking gaps and
inflating hour-of-day concentration regardless of whether the marginal
means are right. The people whose simulations hit the truncation path on
every replicate run are exactly the people with the worst `gap_p90` gaps.
Switching to the self-consistent simulator (`simulate()`, which doesn't
truncate) was tried as a fix and rejected: it needs a fixed dormancy
threshold HSMM doesn't have, and approximating one caused self-exciting
runaway (up to 367,620 simulated events for one person) for people whose
HSMM-fit branching ratio sits near the cap, since that simulator has no
span-length ceiling the way the DP does. Full account, comparison table,
and the specific evidence chain in `ROADMAP.md` Resolved.

**8. The EM convergence gap wasn't diagnosed until the em_history trace was
read, not just the symptom.** 3 of 12 people (negative result 6) were
hitting the fragmentation stopping rule instead of converging. Reading each
person's iteration-by-iteration trace (n_spans, alpha, beta) rather than
guessing from the aggregate symptom found two distinct routes to the same
pathology: two people pinned at the alpha cap and fragmented past it
anyway, one person fragmented with alpha nowhere near the cap (beta
climbed instead — faster-decaying sub-clusters, not higher self-excitation).
All three were among the smaller-N people in the dataset, where
`penalty_scale * ln(N)` is weakest in absolute terms. Tested the cheap
hypothesis first — is a scale change enough, without a fully data-fit
penalty? Reran at `penalty_scale=1.0` for the 3 failing people plus 2
already-converging controls before touching the default: all 3 fixed,
both controls converged *more* cleanly (not worse — one control's last two
EM iterations became numerically identical, evidence of a real fixed point
rather than early stopping). Adopted as the new default, reran all 12:
12/12 converge (was 9/12), AUC 0.909 → 0.890, `gap_p90` importance roughly
halved (0.043 → 0.021, now below its original post-HSMM value). Full
account and both comparison tables in `ROADMAP.md` Resolved.

**9. Two more attempts at `gap_p90`, both negative — but they ruled things
out, not just failed.** With alpha now safely under the cap for everyone
(negative result 8), the self-consistent `simulate()` (no truncation, the
suspected culprit from negative result 7) was retested with a fixed
dormancy threshold `D=24`. No more runaway — but broad under-generation
instead, and checking why showed there's no valid fixed `D` for this data:
the largest gap the HSMM's DP still called "within a span" (188-288h,
person-dependent) *overlaps* the smallest gap it called a "dormancy"
(2.7-28h) for the same people. The boundary genuinely isn't a threshold;
it's a joint likelihood decision the DP makes with lookahead, which a
real-time simulator can't replicate with a single cutoff. Separately,
`simulate_drawn()`'s truncate-to-real-count step — last session's leading
hypothesis for what was causing `gap_p90` — was tested directly by turning
it off. `gap_p90` barely moved (matched to 3 decimal places for the
clearest earlier case) and AUC got marginally worse, not better. **That
hypothesis is now falsified.** Current best guess, untested: the whole
family of "draw the next duration from a fitted marginal" simulators may
be structurally unable to reproduce real regime-level clustering of
absences (a quiet quarter behaving like one correlated low-activity
period, not a single long duration draw) — testing that means modelling
regime duration directly, a bigger change than a simulator patch, flagged
for later rather than rushed. No code shipped from this round; both
experiments are recorded because ruling out two specific, previously
plausible mechanisms is real progress even without a fix. Full account in
`ROADMAP.md` Resolved.

**10. Regime clustering, checked before building a third latent state, not
after.** The natural next step for `gap_p90` looked like modelling
regime-level absence clustering explicitly. Tested the premise first:
real dormancy autocorrelation does persist past lag 1 for some people, but
correlating "how much long-range structure a person has" against "how bad
their `gap_p90` mismatch is" runs backwards from the hypothesis (Spearman
ρ = -0.48, n=12) — least-structured people have the worst mismatch, not
the most-structured ones. A different, statistically significant correlate
(`ks_within_span`, ρ = +0.62, p = 0.03) points at the within-span Hawkes
fit instead. Building the regime model would have targeted the wrong
layer; not built.

**11. A real identity-resolution bug, invisible at 10 repos, unmissable at
45.** Expanding the dataset (Priority 3) merged 2066 distinct emails into
one fake "person" spanning every repo, via SVN-import placeholder emails
(`none@none`, `devnull@localhost`) and ordinary short local-parts (`me@`,
`git@`) that many unrelated people happened to share — `resolve_identities()`'s
rule 3 (shared email local-part = shared person) had no way to tell a
placeholder or a coincidence from a real multi-domain alias. Two per-rule
guards each looked sufficient and weren't (union-find composes many small,
individually-plausible merges into one giant component); what actually
fixed it was a post-hoc check on the RESULT — any cluster bigger than 15
emails is treated as a false merge and split back to singletons, no real
person has that many git emails. A second bug, one step downstream, was
found the same way: `model.py`/`hsmm.py`/`evaluate.py` all group by
display NAME, not the resolved identity, so distinct people sharing a
common first name ("Alex", "Michael") were re-colliding after resolution
was already correct. Fixed by disambiguating repeated display names.
Neither bug mattered at the old 10-repo scale; both were found by checking
outputs for implausible results, not by auditing the resolution code in
the abstract.

**12. A real data-quality fix that doesn't solve the problem it was
chasing.** The `ks_within_span`/`gap_p90` correlate (negative result 10)
pointed at the excitation kernel. Implemented a power-law alternative to
the exponential kernel and tested it directly on the worst-fit people —
falsified: AIC improves marginally, KS barely moves, and both kernel
families independently collapse to the same near-instantaneous-decay
degenerate fit. That degenerate shape was the actual clue: these people's
within-span gaps are cleanly bimodal, a spike of exact-zero-second gaps
(same git author timestamp, up to 59% of one person's events) with
nothing in between before real human-paced gaps resume — checked
systematically (ρ = 0.673, p = 0.0003 across all 24 people, tighter than
the correlation that started this thread), not assumed from a few
examples. Fixed by collapsing same-second commits into one event before
fitting. Dramatically improves `ks_within_span` and replaces degenerate
beta values with sane ones — worth keeping on its own — but adversarial
AUC barely moves (0.884 → 0.880) and the effect on individual people's
`gap_p90` detectability is genuinely mixed, not secretly one-directional.
Fifth documented `gap_p90` fix attempt across three sessions, fifth to
come back negative on the actual target while still teaching something
real along the way.

## Roadmap

**Done: the two-state hidden semi-Markov model** (`hsmm.py`, negative result
6 above, `ROADMAP.md` Resolved for the full account) — by far the largest
improvement in this repo, AUC 0.951 → 0.895, `n_active_days` from the
dominant detection feature to 5th place.

**Also done: fixed `simulate_drawn()`'s under-generation** (negative result
7) — a mean-matching override in `fit_positive()`. Event counts are much
closer to real now, but this was not the cause of `gap_p90`/`hour_conc`'s
rise; it ruled that hypothesis out and pointed at a deeper, structural
cause instead.

**Also done: fixed the EM convergence gap** (negative result 8) — raised
`penalty_scale` 0.5 → 1.0 after diagnosing why those specific 3 people
destabilised. All 12 people now converge, and `gap_p90` importance dropped
substantially as a side effect.

**Tried and ruled out (negative result 9): two `gap_p90` fix attempts,
both negative.** Turning off `simulate_drawn()`'s truncation didn't move
`gap_p90` at all (falsifies the earlier truncation hypothesis). Switching
to the truncation-free `simulate()` no longer causes runaway (fixed as a
side effect of the EM convergence fix), but under-generates broadly
instead, because HSMM's within-span/dormancy boundary is not reducible to
any single fixed threshold for this data (demonstrated, not assumed — the
two classes' gap-length ranges overlap for the same people).

**Also ruled out (negative result 10): regime-duration clustering.**
Checked before building a third latent state — real long-range dormancy
autocorrelation exists for some people but correlates BACKWARDS with
`gap_p90` mismatch severity (Spearman ρ = -0.48). `ks_within_span`
(within-span Hawkes fit quality) is the significant correlate instead
(ρ = +0.62, p = 0.03), pointing at the excitation kernel, not the
dormancy layer.

**Done: Priority 3, dataset expansion** (negative result 11 for the
identity-resolution bug found along the way) — 10→45 repos, 12→24 modelled
people, per-repo cap, per-person weighting reported, and `evaluate.py`
fixed to hold out whole people. AUC 0.884 on the bigger, honestly-evaluated
sample — not directly comparable to earlier numbers (two things changed
at once: more/different data, and a real methodology fix that itself moved
AUC from 0.917 to 0.884 on identical data) but the core modelling choices
hold up.

**Also done: fixed a real data-quality bug in the excitation fit**
(negative result 12) — same-second commit timestamps (scripted/bulk
commits) were dragging every affected person's fitted decay rate toward a
degenerate near-instantaneous value. Collapsing them into one event per
burst fixes `ks_within_span` dramatically and gives sane, interpretable
Hawkes parameters. Does not solve `gap_p90` (AUC 0.884 → 0.880, essentially
flat) — the fifth documented fix attempt at `gap_p90` to come back
negative on the actual target.

**Also done: found a real mechanism behind `gap_p90`, then tested a fix
for it directly — and the fix doesn't help** (negative result 13) —
tested whether `gap_p90` is sensitive to how it's *measured* rather than
any generative mechanism. Partly: `gap_p90` is computed inside
non-overlapping 30-day windows, so any gap longer than 30 days is
structurally invisible to it (both endpoints land in different windows,
and the empty windows between them get filtered out). Checked each
person's actually-fitted dormancy distribution against how much
probability mass it puts past that 30-day line: for the 19 people whose
best fit is lognormal, fitted and real tail mass track closely; for the 5
people where a mean-matching safeguard falls back to a gamma fit instead
(see negative result 6), the fallback fixes the mean at the cost of a
much heavier tail than the lognormal fit it replaced — 0.14 to 0.23
overshoot vs. real. Pooled across all 24, simulated dormancy time beyond
30 days is 53% of total dormancy time vs. 36% for real, and pooled
`gap_p90` reflects it: 54h real vs. 28h simulated median, persisting
(55.7h vs. 30.1h) even restricted to windows that already contain a
dormancy. Two other structural readings were tested and ruled out first:
seasonal/holiday clustering of real dormancies (chi-square vs. uniform
month-of-year, p=0.14–0.92 — no clustering) and the simulator's
truncate-to-`n_target` step silently shortening simulated timelines
(median simulated/real span ratio 0.99 — not happening).

Then tested the fix directly rather than trying to resolve it from
correlation alone: patched the 5 affected people's dormancy fallback from
gamma to weibull (which uniformly shrinks the >30-day overshoot),
resimulated just those 5 people, and re-ran the full 24-person
adversarial evaluation. AUC 0.880 → 0.882 (noise), `gap_p90` importance
unchanged (0.0675), and per-person AUC for the 5 affected people moved by
under ±0.01 each with no consistent direction. A real, precisely-located
mechanism that turns out not to be what the classifier is actually
keying on. Not adopted — this was a test, not a shipped change. Full
account in `ROADMAP.md` Resolved, Priority 2.

**Also done: an eighth attempt, a genuinely different angle — real
activity is burstier month-to-month than the model reproduces, but that
doesn't explain `gap_p90` either.** Every earlier attempt targeted one
specific mechanism. This one asked a structurally different question:
does a person's activity DENSITY vary across their own 30-day windows
more in real data than in simulated — genuinely busier and quieter
months, at a scale the AR(1) same-type sojourn correlation (Priority 1
item 1) can't capture, since it only correlates consecutive
spans-with-spans or dormancies-with-dormancies, never overall activity
level across both. Measured the coefficient of variation of
commits-per-window, same 30-day windows `gap_p90` uses: real mean CV
0.823 vs. simulated 0.650, with **21 of 24 people** showing real CV
higher than simulated. A real, robust, previously-undocumented model
limitation. But correlating the size of that gap against `gap_p90`'s
real-vs-simulated gap gives Spearman rho=-0.345 (p=0.099) and against
adversarial AUC gives rho=-0.304 (p=0.149) — both weak, neither
significant, and the wrong sign if under-dispersed density were driving
`gap_p90` directly. Second attempt (after the windowing mechanism) to
find something real that doesn't explain the actual classifier signal.
Not adopted as a fix; kept as a documented limitation on its own terms.
Full account in `ROADMAP.md` Resolved, Priority 2.

**Next:** `gap_p90`/`hour_conc` remain the top two adversarial features
after eight separate, honestly-tested attempts (truncation, a fixed
dormancy threshold, a third latent state, a power-law kernel, sub-second
commit collapsing, the windowing-granularity mechanism, a direct fix for
that mechanism, and activity-density variance — see `ROADMAP.md`
Resolved, Priority 2, for the full list). Six are cleanly ruled out; two
found real mechanisms that turned out not to move the actual scored
metric. No untried concrete lead remains from this line of investigation
— the next step would need to be a different kind of question about
`gap_p90` again, not another variation on density/timing mechanisms. The
non-stationarity idea from Priority 1 item 3 (a contributor's dormancy
distribution in year one differs from year five) is downgraded, not
cancelled: it was only motivated by `n_active_days` staying high, and
that's no longer the case.

**Also done: the "24h threshold sensitivity" item was stale, reframed,
and found a real robustness gap.** As originally scoped this asked how
much every reported number moves across `model.py`'s fixed 24h dormancy
threshold (6/12/24/48/96h) — but that model no longer produces the
headline numbers. `hsmm.py` only uses 24h to warm-start EM iteration 0;
the final boundary is learned per-person by the Viterbi DP. Reframed to
the question that matters now: does the warm-start choice affect where
EM converges? Refit 4 people spanning the cohort's size range from three
seeds (6h/24h/96h), 2 EM iterations each (reduced from production's 5
for cost, noted honestly). Result: a 6h seed traps every person tested in
a severely fragmented, near-always-dormant local optimum (`frac_active`
0.008–0.021, stuck there from iteration 0 onward, not slowly converging)
— not a viable warm start. The production default (24h) and a 96h seed
converge closer to each other, but not identically, and by varying
amounts per person (0.005 to 0.159 apart in `frac_active`). Takeaway:
the 24h default is safely clear of the pathological regime, so existing
fits aren't resting on a degenerate optimum, but hard-EM is not
seed-invariant — real evidence that the "point estimate, no interval"
gap in Priority 4 may include which local optimum EM landed in, not just
sampling noise. Full account in `ROADMAP.md` Resolved, Priority 4.

**Also done: a first confidence interval on the Hawkes `alpha` this repo
had only ever reported as a bare point estimate — now covering the full
24-person cohort.** Block-bootstrapped `model.py`'s Hawkes fit over spans
(resample spans with replacement, refit) for every modelled person.
Validated the approximation first: the full fit uses 6 optimizer restarts
to avoid local optima at real cost (24-29s per fit for smaller people,
more for larger ones); a single well-chosen restart gave an identical
answer on every person checked, ~7-9x faster, so that's what the 40
bootstrap replicates per person used (every other number in this repo
still uses the full 6-restart fit).

| person | events | alpha point | alpha 95% CI | CI width |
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
every parameter — no sign of bias anywhere. With full coverage there's
now enough power to test "CI width doesn't track event count" properly:
Spearman rho=-0.290 (p=0.170) between event count and CI width — the
right direction (the two largest people, Ask Solem and Will McGugan, do
have 2 of the 3 tightest CIs) but not a strong or significant
relationship. Charles Harris (3,041 events, unremarkable size) still has
the single widest CI in the cohort (0.172), 6x Wes McKinney's at
essentially the same event count. Verdict on solid footing now: event
count is a weak, directionally-correct but unreliable predictor of how
well `alpha` is identified. Important scope limit, stated rather than
glossed over: this bootstraps `model.py`'s simpler fixed-24h-threshold
Hawkes fit, not `hsmm.py`'s own converged alpha (the number this repo's
headline claims actually rest on) — a full-EM bootstrap was judged too
expensive given the per-fit costs measured in the warm-start check
above. Full account in `ROADMAP.md` Resolved, Priority 4.

**Also done: cross-validated held-out likelihood, now covering the full
24-person cohort — and each round of added coverage changed the
conclusion.** Every fit-quality number in this repo before now was
in-sample; none of them (AIC, the AD statistic, KS, even the bootstrap
above) can tell "explains the data" apart from "memorised the data."
Split each person's events 80/20 by event count (a first attempt split
by calendar time and hit a real snag: Wes McKinney's last 20% of TIME
contained 1 event out of 3019, because his activity is heavily
front-loaded — a genuine data property, echoes the Priority 1 item 3
non-stationarity idea), refit on the first 80% only (Hawkes params AND
`weekly_profile`, so nothing from the held-out period leaks in), scored
held-out likelihood with no further fitting:

| person | events | train nats/event | held-out nats/event | gap |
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

Lower is better. This is the clearest case in this whole project for not
stopping at a small sample: at 4 people, "no overfitting anywhere." At
12, that broke — 2 of 12 real overfitting cases. At the full 24, a THIRD
turned up (Tom Christie, +0.591 — the single largest gap in either
direction in the whole cohort) that the 12-person sample missed
entirely. Final count: **3 of 24 (12.5%) show real overfitting**
(Michael Waskom, Elliott Sales de Andrade, Tom Christie), 10 of 24
generalise notably better than in-sample, the rest are within noise.
Tested for a link between this gap and either alpha or the bootstrap CI
width, now with enough people for it to mean something: both essentially
zero (Spearman rho=0.068, p=0.753 and rho=0.058, p=0.787). Overfitting
here is real, affects about 1 in 8 people, and isn't predictable from
either of the other two numbers this repo tracks per person — that's the
complete, final-coverage answer, not the 4-person or 12-person read.
Full account in `ROADMAP.md` Resolved, Priority 4.

**Also done: uncertainty on `hsmm.py`'s OWN alpha — the number this
repo's headline claims actually rest on, not `model.py`'s stand-in —
closing the last open item in Priority 4.** A full-EM bootstrap (rerun
Viterbi EM from scratch per replicate) was ruled out earlier on cost
grounds. Found a cheaper path already built into `hsmm.py`: its own EM
uses a single warm-started Nelder-Mead refit (`fit_hawkes_warmstart`,
not `model.py`'s 6-restart grid) for every M-step after the first, for
exactly the same reason — the full grid search isn't affordable every EM
iteration either. Reused that production function directly: run
`fit_hsmm()` once per person to get the actual converged segmentation
(the expensive part, ~41-58s, but only once), then block-bootstrap the
spans and refit ONLY the Hawkes step with `fit_hawkes_warmstart` — ~2.2s
per replicate, cheap enough for 40 replicates in one pass.

Ran this for the same 4 people as the `model.py` bootstrap, for a direct
comparison:

| person | `model.py` alpha (CI width) | `hsmm.py` alpha (CI width) |
|---|---|---|
| Mariusz Felisiak | 0.405 (0.099) | 0.329 (0.084) |
| Sebastian Berg | 0.667 (0.071) | 0.549 (0.065) |
| Ben Darnell | 0.554 (0.063) | 0.622 (0.060) |
| Wes McKinney | 0.786 (0.028) | 0.772 (0.052) |

Point estimates differ meaningfully for 3 of 4 people — expected, not a
problem: `hsmm.py`'s whole point is a different, data-driven
segmentation instead of a fixed 24h cut, so a different alpha is exactly
what "the HSMM changed the model" should look like. CI widths are
comparable in magnitude to the `model.py` bootstrap either way, so this
cheaper method isn't producing implausible intervals.

**Stated limitation:** this quantifies uncertainty in the Hawkes fit
GIVEN the converged segmentation — not uncertainty in the segmentation
itself, which the warm-start sensitivity check earlier showed CAN depend
on where EM starts. A full-EM bootstrap would capture that; this
doesn't. What it does answer: given the segmentation this repo's numbers
actually rest on, how much would alpha move under resampling — real and
useful, but partial, as billed. Only 4 of 24 people covered so far. Full
account in `ROADMAP.md` Resolved, Priority 4.

Also worth doing:
- Extending the `hsmm.py` bootstrap above from 4 to more of the cohort —
  now cheap per replicate, but each person's one-time segmentation cost
  still scales with size like every other HSMM fit in this repo.
- Model commit size jointly with timing — larger diffs plausibly follow longer
  gaps, and the current model ignores marks entirely.
- The 3 largest people in the expanded cohort (Ask Solem, Will McGugan,
  Tim Graham) got fewer EM iterations than the rest (1-3 instead of 5),
  purely for compute budget — not shown to matter for fit quality (see
  Priority 3 in `ROADMAP.md` Resolved) but untested whether more iterations
  would change that.

## Known limitations

Results come from 45 public Python repositories (up from 10), deliberately
mixed between large multi-maintainer projects (django, numpy, pandas,
scikit-learn, matplotlib, celery, ...) and solo/hobby-leaning ones
(fastapi, rich, textual, anyio, loguru, ...), with the 24 modelled people
capped at 3 per dominant repo so no single project dominates the sample.
Still unrepresentative in obvious ways: every person here is a maintainer
of a popular open-source project rather than an employee, they work
asynchronously across timezones, and their commit discipline is better
than average. Nothing here should be read as a claim about developers
generally. The pipeline is the contribution; the parameter values are
illustrative.

`gap_p90`/`hour_conc` (long-gap and hour-of-day concentration features)
remain detectable by the adversarial classifier after eight separate,
honestly-tested fix attempts — see `ROADMAP.md` Resolved, Priority 2, for
the full evidence chain. This is a stated, current limitation of the
simulator, not a hidden one.

Parameter-uncertainty coverage (bootstrap CIs, held-out likelihood) is
complete for `model.py`'s simpler fixed-threshold Hawkes fit across all 24
people; the equivalent uncertainty for `hsmm.py`'s own converged alpha
(the number the headline results actually rest on) currently covers only
4 of 24 people, for cost reasons stated in `ROADMAP.md` Priority 4.

## Citation

Citation metadata is provided in `CITATION.cff`. If you use this pipeline
or its findings, please cite it via GitHub's "Cite this repository"
feature or the metadata in that file.

## Project governance and attribution

- `LICENSE`: GNU AGPL v3 or later
- `CITATION.cff`: citation metadata
- `CODE_OF_CONDUCT.md`: Contributor Covenant v2.1
- `CONTRIBUTING.md`: contribution conventions specific to this repo
- `SECURITY.md`: vulnerability reporting policy

## Author

Nabil ([NabilcodHu7360](https://github.com/NabilcodHu7360))

## Acknowledgments

Built on ideas from [Shpota/github-activity-generator](https://github.com/Shpota/github-activity-generator).

## Contributing

Contributions are welcome. Review `CONTRIBUTING.md` before opening a pull
request — this repo has specific conventions (test hypotheses before
building, document negative results, evidence-citing commits, held-out
evaluation over in-sample fit) that PRs are expected to follow.

## License

Unless a file states otherwise, the code and documentation in this
repository are licensed under the GNU Affero General Public License,
version 3 or later (AGPL-3.0-or-later). See `LICENSE`. In practical terms:
commercial use and modification are permitted; modified or redistributed
versions must remain under the AGPL and include corresponding source; a
modified version made available to users over a network must offer those
users access to its corresponding source, per AGPL section 13; copyright
and license notices must be preserved.
