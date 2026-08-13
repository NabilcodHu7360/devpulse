# Contributing

Thanks for your interest in this project. It's a research repo — mining
public commit histories, fitting point-process models (Hawkes, then a
two-state HSMM) to individual developers' commit timing, and stress-testing
those models with an adversarial real-vs-simulated classifier. The bar for
a contribution here is closer to "does this hold up" than "does this pass
CI," so a few conventions matter more than usual.

## Ground rules for this repo

1. **Test hypotheses before building.** If you're proposing a new mechanism
   or fix, check whether the data actually supports it before writing the
   full implementation. Several ideas in `ROADMAP.md` were falsified at
   this stage and never became code.
2. **Negative results are documented as rigorously as positive ones.**
   `ROADMAP.md` records every attempt at explaining `gap_p90`/`hour_conc`
   dominance in the adversarial classifier, including the ones that didn't
   pan out, with the statistics that ruled them out. If your change doesn't
   move a metric, that's still worth writing down — don't just drop it.
3. **Commit messages cite evidence.** A commit that changes model behavior
   should say what numbers moved (AUC, KS statistic, feature importance,
   nats/event) and why, not just what code changed.
4. **Held-out evaluation over in-sample fit.** This repo has been burned
   before by metrics that looked good in-sample (see the held-out
   likelihood work in `ROADMAP.md` Priority 4). Prefer cross-validated or
   held-out checks over goodness-of-fit alone when validating a new model
   or fix.

## Getting set up

```
pip install -r requirements.txt   # if present; otherwise see imports in model.py / hsmm.py
python collect.py                 # mines commit histories into data/
python model.py                   # fits the Hawkes model, runs adversarial evaluation
python hsmm.py                    # fits the two-state HSMM
python evaluate.py                # adversarial classifier evaluation
```

`data/`, `cache/`, and `figs/` are gitignored — you'll regenerate them
locally. `explore.py` has exploratory/diagnostic code used while
investigating specific findings; it's not meant to be a stable API.

## Making a change

1. Open an issue describing the question you're investigating or the bug
   you're fixing, especially if it touches model fitting (`model.py`,
   `hsmm.py`, `fit_hawkes.py`) or evaluation (`evaluate.py`) — these are
   easy to change in ways that quietly invalidate a metric.
2. If your change affects a headline number in `README.md` (branching
   ratio, AUC, KS statistics), re-run the relevant evaluation and update
   both `README.md` and the corresponding `ROADMAP.md` entry.
3. Keep PRs scoped to one investigation or fix at a time — this makes the
   evidence trail in the commit history usable later.
4. Open a pull request describing what you tested, what moved, and what
   didn't.

## Reporting bugs / proposing ideas

Open a GitHub issue. For anything touching security (e.g., how commit data
is collected or stored), see `SECURITY.md` instead of a public issue.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
