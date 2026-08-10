#!/usr/bin/env python
"""
hsmm.py -- stage 4b (M5): two-state hidden semi-Markov model.

Priority 2 in ROADMAP.md. Supersedes the fixed 24h dormancy threshold that
model.py (M4) uses: instead of "a gap over D hours is dormancy", the
active/dormant segmentation is now the output of fitting a two-state
semi-Markov chain -- explicit sojourn-duration distributions per state,
Hawkes emission in the active state -- to the data, replacing an arbitrary
cutoff with a quantity the model actually optimises.

Why this file exists rather than a bigger patch to model.py: Priority 1
items 1 and 2 (better sojourn tails, dependence between sojourns) both
resolved with small, real, same-direction effects on AUC and neither closed
the gap (see ROADMAP.md, Resolved). Per that section's own framing, two
cheap fixes failing argues for building the real thing instead of a third
cheap fix.

Two simplifications from the "proper" HSMM description in ROADMAP.md, both
deliberate and stated here rather than silently assumed:

1. Inference is event-indexed, not time-binned. A textbook HSMM forward-
   backward operates on a regularly-sampled sequence (hour 1, hour 2, ...).
   For this data that means one bin per hour of WALL-CLOCK time, and people
   span years with months-long dormancies -- Kenneth Reitz alone would need
   ~138,000 hourly bins. Since a dormancy is, by construction, always
   exactly one inter-commit gap (there is no such thing as "half a
   dormancy" in this data -- the moment a commit lands, the state is
   active again), the whole problem reduces to labelling each of the N-1
   inter-commit gaps as "inside a span" or "the boundary of a dormancy".
   viterbi_segment() below is a DP over the N commit events directly, which
   is what the data actually is (a point process, not a regular sequence)
   and is cheap: O(N * average events per candidate span), not O(hours in
   the dataset).
2. Parameters are fit by hard-EM / Viterbi training (E-step = MAP
   resegmentation given current parameters, M-step = refit Hawkes and
   duration distributions given the new segmentation), not full soft
   forward-backward with posterior state probabilities. Soft EM for a
   Hawkes-modulated continuous-time semi-Markov chain requires smoothing
   distributions that don't have a closed form here; Viterbi training is
   the standard tractable approximation for this class of model and is
   what most practical explicit-duration HSMM implementations use.

Also: the DP's background-rate compensator term uses a flat-rate
approximation mu*(elapsed hours) instead of the exact circadian integral
(prof_integral). weekly_profile() is normalised to mean 1 over the week, so
this is exact in expectation and only affects which precise breakpoint the
DP prefers within a candidate window, not the final Hawkes fit -- the M-step
refit (fit_hawkes_warmstart, wrapping model.py's exact spans_nll) always
uses the real circadian integral.

Usage:
    python hsmm.py --data data --figs figs --em-iters 3 --simulate 5
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kstest

import model as M

MAX_SPAN_HOURS = 24 * 14  # computational cap on candidate span length, not a
                          # modelling choice -- see viterbi_segment docstring
NEG_INF = -1e18


# ----------------------------------------------------------------------------
# E-step: event-indexed segmental Viterbi
# ----------------------------------------------------------------------------

def viterbi_segment(t, hk, profile, offset_h, span_fit, dormancy_fit,
                    max_span_hours=MAX_SPAN_HOURS, min_duration=1 / 60,
                    min_dormancy_hours=0.25, transition_penalty=0.0):
    """MAP segmentation of event sequence t into alternating active
    spans / dormancies under the current (fixed) Hawkes and duration-fit
    parameters.

    DP recurrence: V[j] = best log-likelihood of a valid segmentation of
    events 0..j that ends with an active span terminating exactly at event
    j. A span starting at i pays base(i) -- 0 if i==0, else V[i-1] plus the
    log-density of the gap t[i]-t[i-1] under the dormancy distribution --
    plus the Hawkes log-likelihood of events i..j as a span (same
    computation as model.spans_nll, done incrementally, see below) plus the
    log-density of the span duration under the span distribution.

        V[j] = max_i [ base(i) + hawkes_ll(i, j) + log p_span(t[j]-t[i]) ]

    Both Hawkes terms (log-lambda sum and compensator) are accumulated
    incrementally as j grows for a fixed i, using the same excitation
    recursion as spans_nll (A = exp(-beta*dt)*(1+A)) so the whole DP is
    O(N * average candidate-span length) rather than recomputing each span
    from scratch. The compensator's excitation component is derived from
    that same recursion algebraically (see module docstring point 2 on the
    flat-rate background approximation) -- verified by hand against
    spans_nll's direct formula for 2- and 3-event spans before trusting it
    on real data.

    Returns (spans, dormancies, best_total_ll) in the same shape
    model.segment() produces, so downstream code (fit_positive,
    simulate_drawn, ...) is unaware anything changed.

    min_dormancy_hours is an explicit floor: a gap shorter than this can
    never be scored as a state transition, only as within-span. Without it,
    hard-EM has a real degenerate fixed point -- confirmed empirically, not
    hypothetical -- where the DP starts calling ordinary sub-minute pauses
    "dormancies", the M-step then fits those as a (much shorter, much more
    permissive) dormancy distribution, which makes the NEXT E-step fragment
    even more eagerly, while the Hawkes fit on the now tiny, ultra-dense
    remaining spans drives alpha to exactly 1.0 (pure self-excitation, no
    background). Each iteration reinforces the last: span count roughly
    doubled per iteration in testing (149 -> 205 -> 386 -> 777) and dormancy
    floor collapsed from 24h to ~21 seconds within 3 iterations. 15 minutes
    is a stated, reasoned floor (shorter than that, a gap is indistinguishable
    from ordinary commit-to-commit spacing during genuine active work), not
    a value search picked to make the pathology go away -- see ROADMAP.md
    for the full account and what was tried before landing on this.

    transition_penalty is a second, independent stabiliser: a fixed cost
    subtracted from base(i) every time a new span starts, exactly the
    per-changepoint complexity penalty classical changepoint-detection
    methods (e.g. PELT) use to stop a segmentation from overfitting by
    adding breakpoints for free. fit_hsmm sets it to penalty_scale*ln(N)
    (BIC's penalty-per-parameter form, applied to N = the person's total
    event count), with penalty_scale=1.0 by default. On its own the alpha
    cap was not enough to stop fragmentation (it stopped alpha=1
    specifically, not the segmentation drifting toward it); adding this
    penalty on top at the textbook constant (0.5) stabilised EM for 9 of 12
    people but not all -- doubling penalty_scale to 1.0 (tested directly,
    not searched) got the remaining 3 to converge too, without regressing
    the other 9. See fit_hsmm's docstring and ROADMAP.md for the full
    account of why a ln(N)-only penalty was too weak specifically for the
    smaller-N people in this dataset.
    """
    n = len(t)
    mu, alpha, beta = hk["mu"], hk["alpha"], hk["beta"]
    dist_span = M.CANDIDATE_DISTS[span_fit["best"]]
    par_span = span_fit["fits"][span_fit["best"]]["params"]
    dist_dorm = M.CANDIDATE_DISTS[dormancy_fit["best"]]
    par_dorm = dormancy_fit["fits"][dormancy_fit["best"]]["params"]

    V = np.full(n, NEG_INF)
    back = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        if i == 0:
            base = 0.0
        else:
            if V[i - 1] <= NEG_INF / 2:
                continue
            gap = t[i] - t[i - 1]
            if gap < min_dormancy_hours:
                continue  # too short to ever be a state transition -- see docstring
            logp_dorm = float(dist_dorm.logpdf(gap, *par_dorm))
            base = (V[i - 1] + (logp_dorm if np.isfinite(logp_dorm) else NEG_INF)
                   - transition_penalty)
        if base <= NEG_INF / 2:
            continue

        A = 0.0        # excitation accumulator, same recursion as spans_nll
        CE = 0.0       # alpha * sum_k (1 - exp(-beta*(t[j]-t[k]))), incremental
        loglam_sum = 0.0
        j = i
        while j < n and (t[j] - t[i]) <= max_span_hours:
            if j > i:
                dt = t[j] - t[j - 1]
                phi_prev = A + 1.0  # phi_{j-1} = sum_{k<j} exp(-beta*(t[j-1]-t[k])) + self
                CE += alpha * phi_prev * (1.0 - np.exp(-beta * dt))
                A = np.exp(-beta * dt) * (1.0 + A)
            lam_j = mu * M.prof_at(profile, t[j], offset_h) + (alpha * beta * A if j > i else 0.0)
            if lam_j <= 0 or not np.isfinite(lam_j):
                break
            loglam_sum += np.log(lam_j)

            dur = max(t[j] - t[i], min_duration)
            if j == i:
                hawkes_ll = 0.0  # singleton span: no internal gap to explain (matches spans_nll)
            else:
                comp_bg = mu * (t[j] - t[i])  # flat-rate approximation, see module docstring
                hawkes_ll = loglam_sum - (comp_bg + CE)

            logp_span = float(dist_span.logpdf(dur, *par_span))
            if np.isfinite(logp_span):
                cand = base + hawkes_ll + logp_span
                if cand > V[j]:
                    V[j] = cand
                    back[j] = i
            j += 1

    if V[n - 1] <= NEG_INF / 2:
        raise RuntimeError("viterbi_segment: no valid segmentation reached the last event")

    idx = []
    j = n - 1
    while j >= 0:
        i = back[j]
        idx.append((i, j))
        j = i - 1
    idx.reverse()

    spans = [t[i:j + 1] for (i, j) in idx]
    dorm = np.array([t[idx[k][0]] - t[idx[k - 1][1]] for k in range(1, len(idx))])
    return spans, dorm, float(V[n - 1])


# ----------------------------------------------------------------------------
# M-step
# ----------------------------------------------------------------------------

ALPHA_CAP = 0.92
# No person's ordinary (24h-threshold) Hawkes fit exceeds ~0.90 in this
# dataset (see model_v2.csv). 0.92 is a ceiling grounded in that observed
# range, not a value tuned to suppress the instability below -- it stops
# alpha=1 (pure self-excitation, the degenerate limit) from being reachable
# at all, which is necessary but NOT sufficient to stop the EM's fragmentation
# fixed point; see fit_hsmm's docstring for why n_iters defaults to 1.


def fit_hawkes_warmstart(spans, profile, offset_h, hk0, maxiter=300, alpha_cap=ALPHA_CAP):
    """Lighter-weight Hawkes refit for EM iterations after the first: one
    Nelder-Mead run from the previous iteration's optimum instead of
    model.fit_hawkes_spans's 6-restart grid search. Justified because the
    segmentation shouldn't move far in one E-step once warm-started from the
    24h-threshold fit, and because paying the full 6-restart cost every EM
    iteration is not affordable at this dataset's scale (~50s/person for one
    restart-grid fit already).

    alpha_cap rejects any candidate with branching ratio above the cap
    (returns 1e12, i.e. infinitely bad) rather than letting Nelder-Mead
    wander toward alpha=1. See ALPHA_CAP above for why."""
    mu0, alpha0, beta0 = hk0["mu"], hk0["alpha"], hk0["beta"]
    alpha0 = min(alpha0, alpha_cap - 0.01)
    x0 = [np.log(max(mu0, 1e-6)), np.log(alpha0 / max(1 - alpha0, 1e-6)), np.log(max(beta0, 1e-6))]

    def capped_nll(params, *nll_args):
        _, la, _ = params
        a = 1.0 / (1.0 + np.exp(-la))
        if a > alpha_cap:
            return 1e12
        return M.spans_nll(params, *nll_args)

    try:
        r = minimize(capped_nll, x0, args=(spans, profile, offset_h),
                    method="Nelder-Mead", options={"maxiter": maxiter, "fatol": 1e-4})
    except Exception:
        return None
    if not np.isfinite(r.fun) or r.fun >= 1e12:
        return None
    lm, la, lb = r.x
    return {"mu": float(np.exp(lm)), "alpha": float(1 / (1 + np.exp(-la))),
            "beta": float(np.exp(lb)), "ll": float(-r.fun)}


# ----------------------------------------------------------------------------
# EM driver
# ----------------------------------------------------------------------------

def fit_hsmm(g, D_hours_init=24.0, n_iters=5, max_span_hours=MAX_SPAN_HOURS,
            min_dormancy_hours=0.25, penalty_scale=1.0,
            max_frag_ratio=1.5):
    """Fit the two-state HSMM for one person's commit sequence.

    Event timestamps are passed through model.collapse_simultaneous() first
    -- runs of same-second commits (scripted/bulk commits, rebases, import
    tooling; see that function's docstring) are collapsed to one event each,
    same as model.build_person_model() does, so the excitation kernel fits
    the person's actual pacing rather than being dragged toward
    near-instantaneous decay by a burst that isn't part of the same process.

    Iteration 0 is exactly model.build_person_model()'s fixed-24h-threshold
    fit -- the warm start. Each subsequent iteration re-segments (E-step,
    viterbi_segment, with a BIC-style transition_penalty = penalty_scale *
    ln(n_events) -- see viterbi_segment's docstring) under the current
    parameters, then refits Hawkes and both duration distributions (M-step)
    on the new segmentation. Returns a dict with the same keys
    model.build_person_model() returns, so simulate_drawn/simulate/
    evaluate.py work unmodified.

    Why the penalty and the alpha cap (ALPHA_CAP, applied inside
    fit_hawkes_warmstart) both exist: without either, hard-EM has a real
    degenerate fixed point here. Each E-step's segmentation is, by
    construction, whatever maximises the CURRENT Hawkes and duration fits,
    so the M-step refit on that segmentation looks even more extreme, which
    makes the next E-step fragment further -- one person's span count grew
    149 -> 205 -> 370 -> 572 -> 606 over 5 iterations with NEITHER guard,
    frac_time_active collapsing from 3.7% to 0.07% and alpha pinned at 1.0.

    penalty_scale was originally 0.5 (BIC's textbook per-parameter constant)
    and left 3 of 12 people fragmenting despite the alpha cap: Andrey
    Rakhmatullin and Hynek Schlawack hit ALPHA_CAP and kept fragmenting
    anyway, while David Lord fragmented WITHOUT approaching the cap at all
    (alpha stayed ~0.5, beta climbed instead -- a different route to the
    same pathology, denser/faster-decaying sub-clusters rather than
    higher branching ratio). All three are among the smaller-N people in
    the dataset, where a penalty that only scales with ln(N) is weak
    relative to the DP's per-breakpoint likelihood gain -- exactly the
    "fixed formula vs data-fit penalty" question this docstring used to
    flag as untested. Doubling to 1.0 was tested directly (not searched to
    a decimal): re-ran fit_hsmm at 1.0 for all 3 non-converging people plus
    3 already-converging ones (Chris Smith, Kenneth Reitz, as controls) --
    all 3 problem people now complete 5/5 iterations with span count
    *decreasing* monotonically and alpha well clear of the cap (Andrey
    Rakhmatullin: 321->136 spans, alpha 0.90->0.65; David Lord: 323->138,
    alpha stabilises ~0.55; Hynek Schlawack: 461->222, alpha 0.77->0.68),
    and the 2 controls did not regress -- if anything both converged more
    cleanly (Kenneth Reitz: final two iterations produce IDENTICAL span
    count and alpha, 201/0.675, vs oscillating slightly at 0.5). Rerunning
    all 12 at penalty_scale=1.0 got full 5/5 convergence for every person
    (was 9/12) and adversarial AUC 0.909 -> 0.890, with gap_p90 importance
    roughly halved (0.043 -> 0.021) -- see ROADMAP.md Resolved for the full
    table. 1.0 is now the default; 0.5 is kept as the module's documented
    starting point, not silently erased.

    max_frag_ratio is a stopping rule, not a modelling choice: if an
    iteration's span count exceeds max_frag_ratio times iteration 0's count,
    EM stops and returns the LAST iteration before that happened. At
    penalty_scale=1.0 this guardrail is not currently hit by any of the 12
    people, but is kept as a stated last resort rather than removed, since
    it was derived independently of this specific tuning and a future
    person/dataset could still need it.
    """
    ts = g["author_ts"].values.astype(float)
    ts, n_merged = M.collapse_simultaneous(ts)
    t = (ts - ts[0]) / 3600.0
    t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)
    transition_penalty = penalty_scale * np.log(max(len(t), 2))

    offsets = g["utc_offset_h"].dropna()
    off = float(offsets.mode().iloc[0]) if len(offsets) else 0.0
    profile = M.weekly_profile(g["hour"].values, g["weekday"].values)

    spans, dorm = M.segment(t, D_hours_init)
    sdur = M.span_durations(spans)
    active = sdur.sum()
    hk = M.fit_hawkes_spans(spans, profile, off, mu0=len(t) / max(active, 1.0))
    span_fit = M.fit_positive(sdur, "span_duration_h")
    dorm_fit = M.fit_positive(dorm, "dormancy_h")
    if hk is None or span_fit is None or dorm_fit is None:
        return None
    n_spans_0 = len(spans)

    history = [{"iter": 0, "n_spans": len(spans),
                "frac_active": float(active / max(t[-1], 1)),
                "alpha": hk["alpha"], "beta": hk["beta"], "dp_ll": None,
                "n_breakpoints_changed": None}]

    prev_break_set = set(int(round(s[0] * 1000)) for s in spans)  # coarse identity of span starts

    for it in range(1, n_iters + 1):
        try:
            spans_new, dorm_new, dp_ll = viterbi_segment(
                t, hk, profile, off, span_fit, dorm_fit,
                max_span_hours=max_span_hours, min_dormancy_hours=min_dormancy_hours,
                transition_penalty=transition_penalty)
        except RuntimeError:
            break
        if len(spans_new) > max_frag_ratio * n_spans_0:
            break  # fragmenting past the guardrail -- stop, keep the last good iteration
        sdur_new = M.span_durations(spans_new)
        active_new = sdur_new.sum()
        hk_new = fit_hawkes_warmstart(spans_new, profile, off, hk)
        span_fit_new = M.fit_positive(sdur_new, "span_duration_h")
        dorm_fit_new = M.fit_positive(dorm_new, "dormancy_h")
        if hk_new is None or span_fit_new is None or dorm_fit_new is None:
            break  # keep the last good iteration rather than fail the person

        new_break_set = set(int(round(s[0] * 1000)) for s in spans_new)
        n_changed = len(prev_break_set.symmetric_difference(new_break_set))
        prev_break_set = new_break_set

        spans, dorm, sdur = spans_new, dorm_new, sdur_new
        hk, span_fit, dorm_fit = hk_new, span_fit_new, dorm_fit_new
        history.append({"iter": it, "n_spans": len(spans),
                        "frac_active": float(active_new / max(t[-1], 1)),
                        "alpha": hk["alpha"], "beta": hk["beta"], "dp_ll": dp_ll,
                        "n_breakpoints_changed": n_changed})

    span_dep = M.fit_ar1_dependence(sdur, span_fit)
    dorm_dep = M.fit_ar1_dependence(dorm, dorm_fit)
    # Nominal floor for simulate_drawn's dormancy clip: the smallest dormancy
    # the DP actually found, not the old fixed 24h -- the HSMM's whole point
    # is that this need not be 24h. Falls back to 24h if there are no
    # dormancies at all (shouldn't happen for the people in this dataset).
    d_floor = float(dorm.min()) if len(dorm) else D_hours_init

    return {
        "profile": profile, "offset_h": off, "hawkes": hk,
        "span_fit": span_fit, "dormancy_fit": dorm_fit,
        "span_rho": span_dep["rho"], "dormancy_rho": dorm_dep["rho"],
        "D_hours": d_floor, "T": float(t[-1]),
        "spans": spans, "dormancies": dorm, "span_durations": sdur,
        "t": t, "em_history": history, "n_simultaneous_merged": n_merged,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="figs")
    ap.add_argument("--min-commits", type=int, default=300)
    ap.add_argument("--max-people", type=int, default=12)
    ap.add_argument("--dormancy-hours", type=float, default=24.0,
                    help="threshold used ONLY to warm-start EM iteration 0; "
                         "the final segmentation is not bound by it.")
    ap.add_argument("--em-iters", type=int, default=5,
                    help="EM iterations beyond the 24h-threshold warm start. "
                         "max-frag-ratio stops earlier per-person if the "
                         "segmentation starts fragmenting -- see fit_hsmm's "
                         "docstring.")
    ap.add_argument("--max-span-hours", type=float, default=MAX_SPAN_HOURS)
    ap.add_argument("--min-dormancy-hours", type=float, default=0.25,
                    help="floor below which a gap can never be scored as a "
                         "state transition -- prevents the EM's degenerate "
                         "fixed point (see viterbi_segment docstring).")
    ap.add_argument("--penalty-scale", type=float, default=1.0,
                    help="BIC-style per-transition penalty = penalty_scale * "
                         "ln(n_events) subtracted from the DP's score for "
                         "starting a new span -- a second stabiliser, see "
                         "viterbi_segment's docstring. Was 0.5 (textbook BIC "
                         "constant) until testing showed it left 3/12 people "
                         "fragmenting; 1.0 gets all 12 to converge -- see "
                         "fit_hsmm's docstring and ROADMAP.md.")
    ap.add_argument("--max-frag-ratio", type=float, default=1.5,
                    help="stop EM early for a person if span count exceeds "
                         "this multiple of the 24h-threshold count -- see "
                         "fit_hsmm's docstring; 1.5x, not a looser bound like "
                         "3x, because at least one person's fragmentation "
                         "was still running away well past 1.5x by iteration "
                         "3 without tripping a looser guardrail.")
    ap.add_argument("--simulate", type=int, default=0)
    ap.add_argument("--dependence", choices=["iid", "ar1"], default="ar1")
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    df = pd.read_parquet(data / "commits_resolved.parquet")
    people = (df["person"].value_counts()
              .loc[lambda s: s >= args.min_commits]
              .head(args.max_people).index.tolist())

    rows, models = [], {}
    for person in people:
        g = df[df["person"] == person].sort_values("author_ts")
        m = fit_hsmm(g, args.dormancy_hours, n_iters=args.em_iters,
                    max_span_hours=args.max_span_hours,
                    min_dormancy_hours=args.min_dormancy_hours,
                    penalty_scale=args.penalty_scale,
                    max_frag_ratio=args.max_frag_ratio)
        if m is None:
            print(f"  ! skipped {person}: fit failed")
            continue
        tau = M.rescale_within_spans(m["spans"], m["hawkes"], m["profile"], m["offset_h"])
        ks = kstest(tau, "expon") if len(tau) > 20 else None

        h0, hN = m["em_history"][0], m["em_history"][-1]
        n_completed = len(m["em_history"]) - 1
        stopped_early = n_completed < args.em_iters
        rows.append({
            "person": person,
            "n": len(m["t"]),
            "n_simultaneous_merged": m["n_simultaneous_merged"],
            "em_iters_requested": args.em_iters,
            "em_iters_completed": n_completed,
            "stopped_early": stopped_early,
            "n_spans_0": h0["n_spans"], "n_spans_final": hN["n_spans"],
            "frac_active_0": round(h0["frac_active"], 3),
            "frac_active_final": round(hN["frac_active"], 3),
            "alpha_0": round(h0["alpha"], 3), "alpha_final": round(hN["alpha"], 3),
            "n_breakpoints_changed_last_iter": hN["n_breakpoints_changed"],
            "median_span_h": round(float(np.median(m["span_durations"])), 2),
            "median_dormancy_h": round(float(np.median(m["dormancies"])), 1),
            "min_dormancy_h": round(float(m["dormancies"].min()), 3) if len(m["dormancies"]) else None,
            "dorm_dist": m["dormancy_fit"]["best"],
            "span_rho": round(m["span_rho"], 3),
            "dormancy_rho": round(m["dormancy_rho"], 3),
            "ks_within_span": round(ks.statistic, 3) if ks else np.nan,
        })
        models[person] = m
        flag = " *stopped early (frag guardrail or fit failure)*" if stopped_early else ""
        print(f"{person[:22]:<22} spans {h0['n_spans']}->{hN['n_spans']:<4} "
              f"active {h0['frac_active']:.1%}->{hN['frac_active']:.1%} "
              f"alpha {h0['alpha']:.2f}->{hN['alpha']:.2f} "
              f"iters={n_completed}/{args.em_iters}{flag} "
              f"Δbreaks(last)={hN['n_breakpoints_changed']} "
              f"KS_span={rows[-1]['ks_within_span']}")

    res = pd.DataFrame(rows)
    res.to_csv(data / "hsmm_fits.csv", index=False)
    print(f"\nWrote {data / 'hsmm_fits.csv'}")
    print(res.to_string(index=False))

    if args.simulate:
        sims = {}
        for person, m in models.items():
            reps = []
            for _ in range(args.simulate):
                ev = M.simulate_drawn(m, m["T"], rng, n_target=len(m["t"]),
                                      dependence=args.dependence)
                if len(ev) > 10:
                    reps.append(ev)
            sims[person] = reps
            print(f"  simulated {person[:20]}: {[len(r) for r in reps]} events (real {len(m['t'])})")
        with open(data / "hsmm_simulations.pkl", "wb") as f:
            pickle.dump({"sims": sims,
                         "real": {p: m["t"] for p, m in models.items()},
                         "offsets": {p: m["offset_h"] for p, m in models.items()}}, f)
        print(f"\nWrote {data / 'hsmm_simulations.pkl'}")


if __name__ == "__main__":
    main()
