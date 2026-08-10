#!/usr/bin/env python
"""
model.py -- stage 4 (v2): alternating-renewal model of commit timing.

Supersedes the first dormancy attempt, which had three defects:

  1. The dormancy threshold was chosen as the antimode of a 3-component mixture
     on log-gaps. It selected ~3.4 hours, which is a lunch break, not an
     absence -- the mixture components for "overnight" and "away for a week"
     are not separable at K=3. Here the threshold is an explicit modelling
     choice with a stated default (24h) and a reported sensitivity analysis.
  2. Span and dormancy counts did not reconcile, because singleton spans were
     dropped from one tally but their adjoining gaps were not.
  3. Span durations were resampled from the empirical pool rather than fitted,
     so simulation could not extrapolate and the long-gap lobe was missing.

Structure:  [active span: modulated Hawkes] -- [dormancy] -- [active span] ...
Both sojourn distributions are now fitted (lognormal / weibull / gamma by AIC).

Usage:
    python src/model.py --data data --figs figs --dormancy-hours 24 --simulate 5
    python src/model.py --data data --sensitivity
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_dist
from scipy.stats import kstest, lognorm, weibull_min

HOURS_PER_WEEK = 168
CANDIDATE_DISTS = {"lognorm": lognorm, "weibull": weibull_min, "gamma": gamma_dist}


# ----------------------------------------------------------------------------
# background profile
# ----------------------------------------------------------------------------

def weekly_profile(hours, weekdays, smooth=1.5):
    idx = (np.asarray(weekdays) * 24 + np.asarray(hours)).astype(int) % HOURS_PER_WEEK
    counts = np.bincount(idx, minlength=HOURS_PER_WEEK).astype(float)
    k = np.arange(HOURS_PER_WEEK)
    d = np.minimum(k, HOURS_PER_WEEK - k)
    kern = np.exp(-0.5 * (d / smooth) ** 2)
    kern /= kern.sum()
    sm = np.real(np.fft.ifft(np.fft.fft(counts) * np.fft.fft(kern)))
    sm = np.maximum(sm, 1e-6)
    return sm / sm.mean()


def prof_at(profile, t, offset_h):
    return profile[((np.asarray(t) + offset_h).astype(int)) % HOURS_PER_WEEK]


def prof_integral(profile, a, b, offset_h):
    if b <= a:
        return 1e-9
    grid = np.arange(np.floor(a), np.ceil(b) + 1.0)
    vals = prof_at(profile, grid, offset_h)
    total = vals[:-1].sum() if len(vals) > 1 else vals[0] * (b - a)
    if len(vals) > 1:
        total -= vals[0] * (a - grid[0])
        total -= vals[-2] * (grid[-1] - b)
    return max(total, 1e-9)


# ----------------------------------------------------------------------------
# segmentation
# ----------------------------------------------------------------------------

def segment(t, D_hours):
    """Split a commit time series into active spans separated by gaps > D.

    Returns spans (including singletons), the dormancy durations, and an
    assertion that the two reconcile: n_spans == n_dormancies + 1.
    """
    gaps = np.diff(t)
    brk = np.where(gaps > D_hours)[0]

    spans, start = [], 0
    for b in brk:
        spans.append(t[start:b + 1])
        start = b + 1
    spans.append(t[start:])

    dorm = gaps[brk]
    assert len(spans) == len(dorm) + 1, "span/dormancy bookkeeping mismatch"
    return spans, dorm


def span_durations(spans, min_duration=1 / 60):
    """Duration of each active span in hours. Singleton spans have zero
    observed duration; they are real events (one commit, then away), so they
    are floored rather than discarded -- discarding them was defect 2."""
    return np.array([max(s[-1] - s[0], min_duration) for s in spans])


# ----------------------------------------------------------------------------
# sojourn distributions
# ----------------------------------------------------------------------------

def fit_positive(x, name_hint=""):
    """Fit lognormal / Weibull / gamma to positive data, choose by AIC."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 15:
        return None
    out = {}
    for name, dist in CANDIDATE_DISTS.items():
        try:
            par = dist.fit(x, floc=0)
            ll = dist.logpdf(x, *par).sum()
            if not np.isfinite(ll):
                continue
            out[name] = {"params": [float(p) for p in par],
                         "aic": float(2 * len(par) - 2 * ll),
                         "ks": float(kstest(x, dist.name, args=par).statistic)}
        except Exception:
            continue
    if not out:
        return None
    best = min(out, key=lambda k: out[k]["aic"])
    return {"best": best, "fits": out, "n": int(len(x)), "what": name_hint}


def draw(fit, rng, size=1):
    dist = CANDIDATE_DISTS[fit["best"]]
    return dist.rvs(*fit["fits"][fit["best"]]["params"], size=size,
                    random_state=rng)


# ----------------------------------------------------------------------------
# multi-span Hawkes
# ----------------------------------------------------------------------------

def spans_nll(params, spans, profile, offset_h):
    log_mu, logit_a, log_b = params
    mu = np.exp(log_mu)
    alpha = 1.0 / (1.0 + np.exp(-logit_a))
    beta = np.exp(log_b)

    total = 0.0
    for u in spans:
        if len(u) < 2:
            continue
        t1 = u[-1] + 1e-6
        A = 0.0
        lam = np.empty(len(u))
        lam[0] = mu * prof_at(profile, u[0], offset_h)
        for i in range(1, len(u)):
            A = np.exp(-beta * (u[i] - u[i - 1])) * (1.0 + A)
            lam[i] = mu * prof_at(profile, u[i], offset_h) + alpha * beta * A
        if np.any(lam <= 0) or not np.all(np.isfinite(lam)):
            return 1e12
        comp = (mu * prof_integral(profile, u[0], t1, offset_h)
                + alpha * np.sum(1.0 - np.exp(-beta * (t1 - u))))
        total += np.sum(np.log(lam)) - comp
    return -total if np.isfinite(total) else 1e12


def fit_hawkes_spans(spans, profile, offset_h, mu0):
    best = None
    for a0 in (0.4, 0.7):
        for b0 in (1.0, 6.0, 25.0):
            x0 = [np.log(max(mu0 * (1 - a0), 1e-4)),
                  np.log(a0 / (1 - a0)), np.log(b0)]
            try:
                r = minimize(spans_nll, x0, args=(spans, profile, offset_h),
                             method="Nelder-Mead",
                             options={"maxiter": 700, "fatol": 1e-4})
            except Exception:
                continue
            if best is None or r.fun < best.fun:
                best = r
    if best is None:
        return None
    lm, la, lb = best.x
    return {"mu": float(np.exp(lm)),
            "alpha": float(1 / (1 + np.exp(-la))),
            "beta": float(np.exp(lb)),
            "ll": float(-best.fun)}


def rescale_within_spans(spans, hk, profile, offset_h):
    """Time-rescaling, valid ONLY within active spans. This deliberately
    excludes dormancies, so a good KS here says the within-span process is
    right -- it says nothing about the absence structure. The generative
    check in evaluate.py is what tests the whole model."""
    mu, alpha, beta = hk["mu"], hk["alpha"], hk["beta"]
    taus = []
    for u in spans:
        if len(u) < 3:
            continue
        Lam = np.array([
            mu * prof_integral(profile, u[0], ti, offset_h)
            + alpha * np.sum(1.0 - np.exp(-beta * (ti - u[u < ti])))
            for ti in u
        ])
        taus.append(np.diff(Lam))
    if not taus:
        return np.array([])
    tau = np.concatenate(taus)
    return tau[np.isfinite(tau) & (tau > 0)]


# ----------------------------------------------------------------------------
# simulation
# ----------------------------------------------------------------------------

def simulate_drawn(m, T_hours, rng, n_target=None):
    """Simulator A: span durations drawn from a fitted distribution.

    Known failure: span duration and event count are the same underlying
    process, so sampling them independently over-generates (~7x). Retained
    because its failure mode is milder and more interpretable than B's, and
    because the contrast between the two is the argument for a latent-state
    model. `n_target` optionally truncates output to the real event count so
    downstream distribution shapes remain comparable.
    """
    profile, off = m["profile"], m["offset_h"]
    mu, alpha, beta = (m["hawkes"][k] for k in ("mu", "alpha", "beta"))
    pmax = profile.max()
    t, events, guard = 0.0, [], 0

    while t < T_hours and guard < 300000:
        guard += 1
        span_len = float(np.clip(draw(m["span_fit"], rng)[0], 1 / 60, 24 * 14))
        span_end = min(t + span_len, T_hours)
        hist, cur = [], t
        while cur < span_end and guard < 300000:
            guard += 1
            A = float(np.sum(np.exp(-beta * (cur - np.array(hist[-300:]))))) if hist else 0.0
            lam_bar = max(mu * pmax + alpha * beta * A, mu * pmax)
            cur += rng.exponential(1.0 / max(lam_bar, 1e-9))
            if cur >= span_end:
                break
            A = float(np.sum(np.exp(-beta * (cur - np.array(hist[-300:]))))) if hist else 0.0
            lam = mu * prof_at(profile, cur, off) + alpha * beta * A
            if rng.random() <= lam / lam_bar:
                hist.append(cur)
                events.append(cur)
        t = span_end + float(np.clip(draw(m["dormancy_fit"], rng)[0], m["D_hours"],
                                     24 * 400))
    ev = np.array(events)
    if n_target is not None and len(ev) > n_target:
        ev = ev[:n_target]
    return ev


def simulate(m, T_hours, rng, t0_offset=0.0):
    """Alternating renewal simulation over the full timeline.

    Span termination is SELF-CONSISTENT rather than externally imposed. An
    earlier version drew a span duration from a fitted distribution and then
    generated Hawkes events inside it; because span length and event count are
    the same underlying process, sampling them independently over-generated
    events by up to 7x.

    Here the Hawkes process runs continuously by Ogata thinning. Whenever the
    process would go quiet for longer than D, that silence IS the span
    boundary: a dormancy is drawn from the fitted distribution, the clock jumps
    forward, and the kernel history resets. Span durations are then an emergent
    property, which is exactly how they behave in the data.
    """
    profile, off = m["profile"], m["offset_h"]
    hk = m["hawkes"]
    mu, alpha, beta = hk["mu"], hk["alpha"], hk["beta"]
    D = m["D_hours"]
    pmax = profile.max()

    t = t0_offset
    events = []
    hist = []
    last_event = t
    guard = 0

    while t < T_hours and guard < 500000:
        guard += 1
        A = float(np.sum(np.exp(-beta * (t - np.array(hist[-300:]))))) if hist else 0.0
        lam_bar = mu * pmax + alpha * beta * A
        lam_bar = max(lam_bar, mu * pmax)
        t = t + rng.exponential(1.0 / max(lam_bar, 1e-9))

        # Dormancy is triggered by silence between ACCEPTED events. Testing the
        # thinning proposal gap instead is wrong: proposals are dense even when
        # the accepted process is idle, so the trigger never fires and the span
        # rate (fitted on ~2% of wall-clock time) runs across the whole
        # timeline, over-generating by ~50x.
        if t - last_event > D:
            t = last_event + float(np.clip(draw(m["dormancy_fit"], rng)[0],
                                           D, 24 * 400))
            hist = []
            last_event = t
            continue

        A = float(np.sum(np.exp(-beta * (t - np.array(hist[-300:]))))) if hist else 0.0
        lam = mu * prof_at(profile, t, off) + alpha * beta * A
        if rng.random() <= lam / lam_bar:
            hist.append(t)
            events.append(t)
            last_event = t

    return np.array([e for e in events if e < T_hours])


# ----------------------------------------------------------------------------

def build_person_model(g, D_hours):
    ts = g["author_ts"].values.astype(float)
    t = (ts - ts[0]) / 3600.0
    t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)

    spans, dorm = segment(t, D_hours)
    sdur = span_durations(spans)

    offsets = g["utc_offset_h"].dropna()
    off = float(offsets.mode().iloc[0]) if len(offsets) else 0.0
    profile = weekly_profile(g["hour"].values, g["weekday"].values)

    active = sdur.sum()
    hk = fit_hawkes_spans(spans, profile, off,
                          mu0=len(t) / max(active, 1.0))
    span_fit = fit_positive(sdur, "span_duration_h")
    dorm_fit = fit_positive(dorm, "dormancy_h")

    return {
        "profile": profile, "offset_h": off, "hawkes": hk,
        "span_fit": span_fit, "dormancy_fit": dorm_fit,
        "D_hours": D_hours, "T": float(t[-1]),
        "spans": spans, "dormancies": dorm, "span_durations": sdur,
        "t": t,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="figs")
    ap.add_argument("--min-commits", type=int, default=300)
    ap.add_argument("--max-people", type=int, default=12)
    ap.add_argument("--dormancy-hours", type=float, default=24.0,
                    help="gap above which a person counts as absent (default 24h). "
                         "This is a modelling choice, not a discovered constant -- "
                         "run --sensitivity to see how much it matters.")
    ap.add_argument("--sensitivity", action="store_true",
                    help="refit across several thresholds and report stability")
    ap.add_argument("--simulate", type=int, default=0)
    ap.add_argument("--sim-mode", choices=["drawn", "endogenous"], default="drawn",
                    help="drawn = span lengths sampled (over-generates ~7x); "
                         "endogenous = spans end when the process goes quiet "
                         "(fails outright: see README)")
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    df = pd.read_parquet(data / "commits_resolved.parquet")
    people = (df["person"].value_counts()
              .loc[lambda s: s >= args.min_commits]
              .head(args.max_people).index.tolist())

    # ---- sensitivity mode --------------------------------------------------
    if args.sensitivity:
        recs = []
        for D in (6, 12, 24, 48, 96):
            for person in people:
                g = df[df["person"] == person].sort_values("author_ts")
                m = build_person_model(g, D)
                if m["hawkes"] is None:
                    continue
                recs.append({
                    "D_hours": D, "person": person,
                    "n_spans": len(m["spans"]),
                    "frac_time_active": round(
                        m["span_durations"].sum() / max(m["T"], 1), 3),
                    "alpha": round(m["hawkes"]["alpha"], 3),
                    "halflife_min": round(np.log(2) / m["hawkes"]["beta"] * 60, 1),
                    "median_dormancy_h": round(float(np.median(m["dormancies"])), 1),
                })
        sens = pd.DataFrame(recs)
        sens.to_csv(data / "threshold_sensitivity.csv", index=False)
        piv = sens.pivot_table(index="D_hours",
                               values=["alpha", "halflife_min", "frac_time_active",
                                       "n_spans"],
                               aggfunc="median")
        print("\nThreshold sensitivity (median across people):")
        print(piv.round(3).to_string())
        return

    # ---- main fit ----------------------------------------------------------
    rows, models, taus = [], {}, {}
    for person in people:
        g = df[df["person"] == person].sort_values("author_ts")
        m = build_person_model(g, args.dormancy_hours)
        if m["hawkes"] is None or m["dormancy_fit"] is None:
            print(f"  ! skipped {person}: fit failed")
            continue
        tau = rescale_within_spans(m["spans"], m["hawkes"], m["profile"],
                                   m["offset_h"])
        ks = kstest(tau, "expon") if len(tau) > 20 else None
        taus[person] = tau

        rows.append({
            "person": person,
            "n": len(m["t"]),
            "n_spans": len(m["spans"]),
            "n_dormancies": len(m["dormancies"]),
            "frac_time_active": round(m["span_durations"].sum() / max(m["T"], 1), 3),
            "median_span_h": round(float(np.median(m["span_durations"])), 2),
            "median_dormancy_h": round(float(np.median(m["dormancies"])), 1),
            "max_dormancy_d": round(float(m["dormancies"].max()) / 24, 1),
            "alpha": round(m["hawkes"]["alpha"], 3),
            "halflife_min": round(np.log(2) / m["hawkes"]["beta"] * 60, 1),
            "span_dist": m["span_fit"]["best"] if m["span_fit"] else None,
            "dorm_dist": m["dormancy_fit"]["best"],
            "dorm_ks": round(m["dormancy_fit"]["fits"][m["dormancy_fit"]["best"]]["ks"], 3),
            "ks_within_span": round(ks.statistic, 3) if ks else np.nan,
        })
        models[person] = m
        print(f"{person[:22]:<22} spans={len(m['spans']):<4} "
              f"active={rows[-1]['frac_time_active']:.1%} "
              f"alpha={rows[-1]['alpha']:.2f} "
              f"maxdorm={rows[-1]['max_dormancy_d']:.0f}d "
              f"KS_span={rows[-1]['ks_within_span']}")

    res = pd.DataFrame(rows)
    res.to_csv(data / "model_v2.csv", index=False)

    # ---- simulate and store for evaluate.py --------------------------------
    if args.simulate:
        sims = {}
        for person, m in models.items():
            reps = []
            for _ in range(args.simulate):
                ev = (simulate_drawn(m, m["T"], rng, n_target=len(m["t"]))
                      if args.sim_mode == "drawn"
                      else simulate(m, m["T"], rng))
                if len(ev) > 10:
                    reps.append(ev)
            sims[person] = reps
            print(f"  simulated {person[:20]}: "
                  f"{[len(r) for r in reps]} events (real {len(m['t'])})")
        with open(data / "simulations.pkl", "wb") as f:
            pickle.dump({"sims": sims,
                         "real": {p: m["t"] for p, m in models.items()},
                         "offsets": {p: m["offset_h"] for p, m in models.items()}},
                        f)

        n_p = len(models)
        ncol, nrow = 4, int(np.ceil(n_p / 4))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 3.0 * nrow),
                                 squeeze=False)
        for ax, (person, m) in zip(axes.ravel(), models.items()):
            real_lg = np.log10(np.maximum(np.diff(m["t"]) * 3600, 1))
            ax.hist(real_lg, bins=50, density=True, alpha=0.55, color="0.4",
                    label="real")
            reps = sims.get(person, [])
            if reps:
                sl = np.concatenate([np.log10(np.maximum(np.diff(r) * 3600, 1))
                                     for r in reps])
                ax.hist(sl, bins=50, density=True, alpha=0.55, color="crimson",
                        label="simulated")
            ax.set_xticks([0, 2, 4, 6])
            ax.set_xticklabels(["1s", "2m", "3h", "12d"], fontsize=7)
            ax.set_title(person[:22], fontsize=9)
        axes.ravel()[0].legend(fontsize=7)
        for ax in axes.ravel()[n_p:]:
            ax.axis("off")
        fig.suptitle("Simulated vs real inter-commit gaps (v2: fitted sojourns)",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(figs / "sim_vs_real_v2.png", dpi=130)
        plt.close(fig)

    pd.set_option("display.width", 250)
    print("\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()
