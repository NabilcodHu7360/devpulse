# Commit Timing: a point-process model of developer activity

How do real developers commit? Not "how often" — what is the *shape* of the
process? This repo mines commit histories from public repositories, fits a
sequence of point-process models to individual developers' timing, and tests
them by simulation.

The short answer: commit timing is strongly self-exciting with an excitation
half-life of roughly 10–40 minutes, and it is punctuated by absences that no
self-exciting process can generate on its own. The first part is easy to model.
The second is not, and this repo documents exactly how it fails.

## Headline results

| Finding | Value |
|---|---|
| Branching ratio α (commits triggered per commit) | 0.44 – 0.87 |
| Excitation half-life | 3.6 – 22 min |
| KS statistic, Poisson → Hawkes | 0.38–0.78 → 0.08–0.15 |
| KS within active spans (best model) | 0.03 – 0.14 |
| **Adversarial AUC, real vs simulated** | **0.951** (was 0.933) |

That last row is the one that matters. A gradient-boosted classifier
separates simulated histories from real ones despite excellent goodness-of-fit
statistics. Most of the 0.933 → ~0.96 shift is a dataset-size artifact, not a
regression: it reproduces identically under the old code on the same 12-person
data, so it's attributable to the dataset growing from 7 to 12 qualifying
people since 0.933 was recorded. From that ~0.96 starting point, two targeted
fixes to the sojourn layer — fitting tail distributions better (`ROADMAP.md`
Resolved, Priority 1 item 2) and adding lag-1 dependence between consecutive
spans and between consecutive dormancies (item 1) — together bring AUC down
to 0.951. Both moved it in the right direction; neither moved it enough to
matter. `n_active_days`, the single largest detection feature throughout
(4-8x every other feature), is essentially unchanged by either fix. See
`ROADMAP.md` Resolved for the full comparison tables.

The model is a good *description* and a poor *generator*, and the gap
between those two things is the main result here.

## Pipeline

```
src/collect.py      clone repos, parse git log, filter bots and squash workflows
src/explore.py      identity resolution, burstiness stats, session segmentation
src/fit_hawkes.py   M1 Poisson → M2 inhomogeneous Poisson → M3 modulated Hawkes
src/model.py        M4 alternating renewal: Hawkes + explicit dormancy
src/evaluate.py     adversarial evaluation: can a classifier tell real from fake?
```

```bash
python src/collect.py --repos repos.txt --out data
python src/explore.py --data data --figs figs
python src/fit_hawkes.py --data data --figs figs
python src/model.py --data data --figs figs --simulate 5
python src/evaluate.py --data data --figs figs
```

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

## Roadmap

**Next: the two-state hidden semi-Markov model.** Two independently cheap
fixes to the sojourn layer — a better tail distribution (item 4 above) and
lag-1 dependence between consecutive sojourns (item 5) — are both done and
both moved AUC in the right direction by well under a point each, combined.
`n_active_days`, the dominant detection feature throughout, barely moved.
`ROADMAP.md`'s own framing was to try the cheap fixes first and only build
the HSMM if they didn't work; they didn't, so a latent active/dormant state
inferred by EM (forward–backward for semi-Markov chains) is next, with
explicit sojourn-duration distributions per state and the Hawkes process
running only in the active state — a single shared regime driving rate and
both sojourn types together, rather than three pieces fit separately.

Also worth doing before or alongside the HSMM: the third original sojourn
explanation, non-stationarity (a contributor's dormancy distribution in year
one differs from year five) — see `ROADMAP.md` Priority 1 item 3.

Also worth doing:
- Fit the excitation kernel non-parametrically (it is assumed exponential here;
  a power law may fit better and would change the α interpretation).
- Sample many more authors. Current results come from a handful of Python
  open-source maintainers, which is not "developers" in any general sense.
- Model commit size jointly with timing — larger diffs plausibly follow longer
  gaps, and the current model ignores marks entirely.

## Sampling caveats

Results come from a small set of mature Python open-source projects. These
authors are unrepresentative in obvious ways: they are maintainers rather than
employees, they work asynchronously across timezones, and their commit
discipline is better than average. Nothing here should be read as a claim about
developers generally. The pipeline is the contribution; the parameter values
are illustrative.

## Requirements

```
pandas pyarrow numpy scipy matplotlib scikit-learn
```
Plus `git` on PATH.

## License

MIT.
