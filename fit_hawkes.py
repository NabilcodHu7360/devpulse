#!/usr/bin/env python
"""
fit_hawkes.py -- stage 3: point-process models of commit timing.

Fits three nested models per person and validates them with the time-rescaling
theorem:

  M1  homogeneous Poisson          lambda(t) = mu
  M2  inhomogeneous Poisson        lambda(t) = mu * p(hour-of-week)
  M3  modulated Hawkes             lambda(t) = mu * p(hour-of-week)
                                                + sum_i alpha*beta*exp(-beta*(t-t_i))

M3's kernel integrates to alpha, so alpha is the branching ratio: the expected
number of commits directly triggered by any one commit. alpha < 1 is required
for stationarity. beta is the decay rate in 1/hours; 1/beta is the excitation
half-life.

Usage:
    python fit_hawkes.py --data data --figs figs --min-commits 300
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kstest

HOURS_PER_WEEK = 168


# ----------------------------------------------------------------------------
# background profile
# ----------------------------------------------------------------------------

def weekly_profile(hours, weekdays, smooth=1.0):
    """Nonparametric hour-of-week intensity profile, normalised to mean 1.

    Estimated from the empirical histogram with a small circular Gaussian
    smoother -- 168 bins from a few thousand commits is noisy, and unsmoothed
    zeros make the log-likelihood explode.
    """
    idx = (np.asarray(weekdays) * 24 + np.asarray(hours)).astype(int) % HOURS_PER_WEEK
    counts = np.bincount(idx, minlength=HOURS_PER_WEEK).astype(float)

    # circular gaussian smoothing
    k = np.arange(HOURS_PER_WEEK)
    d = np.minimum(k, HOURS_PER_WEEK - k)
    kern = np.exp(-0.5 * (d / smooth) ** 2)
    kern /= kern.sum()
    sm = np.real(np.fft.ifft(np.fft.fft(counts) * np.fft.fft(kern)))

    sm = np.maximum(sm, 1e-6)
    return sm / sm.mean()


def build_compensator_grid(t_hours, offset_h, profile, T):
    """Precompute the cumulative background integral P(t) = int_0^t p(s) ds on a
    1-hour grid, so the compensator is a linear interpolation instead of a
    quadrature at every evaluation.

    `offset_h` is the person's modal UTC offset, used to map absolute time onto
    hour-of-week. People who move timezones make this approximate; the
    diagnostic below reports how many did.
    """
    grid = np.arange(0, T + 1.0, 1.0)
    how = ((grid + offset_h).astype(int)) % HOURS_PER_WEEK
    p_grid = profile[how]
    P = np.concatenate([[0.0], np.cumsum(p_grid[:-1])])
    return grid, P


def interp_P(grid, P, t):
    return np.interp(t, grid, P)


# ----------------------------------------------------------------------------
# log-likelihoods
# ----------------------------------------------------------------------------

def ll_homogeneous(t, T):
    n = len(t)
    mu = n / T
    return n * np.log(mu) - mu * T, {"mu": mu}


def ll_inhomogeneous(t, T, p_at_t, grid, P):
    """MLE for mu has a closed form: mu = n / P(T)."""
    n = len(t)
    PT = interp_P(grid, P, T)
    mu = n / PT
    ll = np.sum(np.log(mu * p_at_t)) - mu * PT
    return ll, {"mu": mu}


def hawkes_nll(params, t, T, p_at_t, grid, P):
    """Negative log-likelihood of the modulated Hawkes process.

    The O(n) recursion:  A_i = exp(-beta*dt_i) * (1 + A_{i-1}),  A_0 = 0
    gives  sum_{j<i} beta*exp(-beta*(t_i - t_j))  =  beta * A_i.
    """
    log_mu, logit_alpha, log_beta = params
    mu = np.exp(log_mu)
    alpha = 1.0 / (1.0 + np.exp(-logit_alpha))   # keeps alpha in (0,1): stationary
    beta = np.exp(log_beta)

    dt = np.diff(t)
    A = np.empty(len(t))
    A[0] = 0.0
    for i in range(1, len(t)):
        A[i] = np.exp(-beta * dt[i - 1]) * (1.0 + A[i - 1])

    lam = mu * p_at_t + alpha * beta * A
    if not np.all(np.isfinite(lam)) or np.any(lam <= 0):
        return 1e12

    compensator = mu * interp_P(grid, P, T) + alpha * np.sum(1.0 - np.exp(-beta * (T - t)))
    ll = np.sum(np.log(lam)) - compensator
    return -ll if np.isfinite(ll) else 1e12


def fit_hawkes(t, T, p_at_t, grid, P, mu0):
    best = None
    # multi-start: the likelihood is not convex, and beta spans orders of magnitude
    for a0 in (0.3, 0.6, 0.85):
        for b0 in (0.5, 2.0, 10.0, 60.0):     # 1/hours -> half-lives 2h down to 1min
            x0 = [np.log(mu0 * (1 - a0)), np.log(a0 / (1 - a0)), np.log(b0)]
            try:
                res = minimize(hawkes_nll, x0, args=(t, T, p_at_t, grid, P),
                               method="L-BFGS-B", options={"maxiter": 500})
            except Exception:
                continue
            if res.success or res.fun < 1e11:
                if best is None or res.fun < best.fun:
                    best = res
    if best is None:
        return None
    log_mu, logit_alpha, log_beta = best.x
    return {
        "mu": float(np.exp(log_mu)),
        "alpha": float(1 / (1 + np.exp(-logit_alpha))),
        "beta": float(np.exp(log_beta)),
        "ll": float(-best.fun),
    }


# ----------------------------------------------------------------------------
# time-rescaling validation
# ----------------------------------------------------------------------------

def rescaled_intervals(model, t, T, grid, P, params):
    """Under a correctly specified point process, the compensator evaluated at
    event times has unit-rate Poisson increments, so
        tau_i = Lambda(t_i) - Lambda(t_{i-1}) ~ Exp(1), iid.
    This is the time-rescaling theorem. KS-testing tau against Exp(1) is the
    principled goodness-of-fit test -- not R^2, not eyeballing a histogram.
    """
    if model == "homogeneous":
        Lam = params["mu"] * t
    elif model == "inhomogeneous":
        Lam = params["mu"] * interp_P(grid, P, t)
    else:
        mu, alpha, beta = params["mu"], params["alpha"], params["beta"]
        Lam = mu * interp_P(grid, P, t)
        # sum over previous events of alpha*(1 - exp(-beta*(t - t_j)))
        trig = np.zeros(len(t))
        S = 0.0
        for i in range(1, len(t)):
            d = t[i] - t[i - 1]
            S = np.exp(-beta * d) * (S + 1.0)
            # cumulative triggering mass up to t_i
            trig[i] = trig[i - 1] + alpha * (1.0 - np.exp(-beta * d)) * (S / max(S, 1e-12))
        # exact form, computed directly (n is small enough per person)
        trig = np.array([alpha * np.sum(1.0 - np.exp(-beta * (ti - t[t < ti])))
                         for ti in t])
        Lam = Lam + trig

    tau = np.diff(Lam)
    tau = tau[np.isfinite(tau) & (tau > 0)]
    return tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="figs")
    ap.add_argument("--min-commits", type=int, default=300)
    ap.add_argument("--max-people", type=int, default=12)
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data / "commits_resolved.parquet")

    results = []
    tau_store = {}

    people = (df["person"].value_counts()
              .loc[lambda s: s >= args.min_commits]
              .head(args.max_people).index.tolist())

    for person in people:
        g = df[df["person"] == person].sort_values("author_ts")
        ts = g["author_ts"].values.astype(float)
        t = (ts - ts[0]) / 3600.0                 # hours since first commit
        # de-duplicate exact ties (same-second commits break the recursion)
        t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)
        T = t[-1] + 1.0
        n = len(t)

        offsets = g["utc_offset_h"].dropna()
        offset_h = offsets.mode().iloc[0] if len(offsets) else 0.0
        moved_tz = offsets.nunique() > 2

        profile = weekly_profile(g["hour"].values, g["weekday"].values, smooth=1.5)
        how_at_t = ((t + offset_h).astype(int)) % HOURS_PER_WEEK
        p_at_t = profile[how_at_t]

        grid, P = build_compensator_grid(t, offset_h, profile, T)

        ll1, par1 = ll_homogeneous(t, T)
        ll2, par2 = ll_inhomogeneous(t, T, p_at_t, grid, P)
        fit3 = fit_hawkes(t, T, p_at_t, grid, P, mu0=n / T)

        row = {
            "person": person, "n": n, "span_days": round(T / 24, 1),
            "moved_tz": moved_tz,
            "ll_pois": ll1, "ll_inhom": ll2,
            "ll_hawkes": fit3["ll"] if fit3 else np.nan,
            "alpha": fit3["alpha"] if fit3 else np.nan,
            "beta_per_h": fit3["beta"] if fit3 else np.nan,
            "excit_halflife_min": (np.log(2) / fit3["beta"] * 60) if fit3 else np.nan,
        }

        # AIC: 1, 1, and 3 free parameters
        row["aic_pois"] = 2 * 1 - 2 * ll1
        row["aic_inhom"] = 2 * 1 - 2 * ll2
        row["aic_hawkes"] = 2 * 3 - 2 * fit3["ll"] if fit3 else np.nan

        for name, params in [("homogeneous", par1), ("inhomogeneous", par2),
                             ("hawkes", fit3)]:
            if params is None:
                continue
            tau = rescaled_intervals(name, t, T, grid, P, params)
            ks = kstest(tau, "expon")
            row[f"ks_{name[:5]}"] = ks.statistic
            row[f"p_{name[:5]}"] = ks.pvalue
            tau_store[(person, name)] = tau

        results.append(row)
        print(f"{person[:24]:<24} n={n:<6} alpha={row['alpha']:.3f} "
              f"halflife={row['excit_halflife_min']:.1f}min "
              f"KS: pois={row['ks_homog']:.3f} inhom={row['ks_inhom']:.3f} "
              f"hawkes={row['ks_hawke']:.3f}")

    res = pd.DataFrame(results)
    res.to_csv(data / "model_fits.csv", index=False)

    # ---- QQ plots of rescaled intervals ------------------------------------
    n_p = len(people)
    ncol, nrow = 4, int(np.ceil(n_p / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.2 * nrow),
                             squeeze=False)
    for ax, person in zip(axes.ravel(), people):
        for name, c in [("homogeneous", "0.6"), ("inhomogeneous", "tab:blue"),
                        ("hawkes", "crimson")]:
            tau = tau_store.get((person, name))
            if tau is None:
                continue
            q = np.sort(tau)
            theo = -np.log(1 - (np.arange(1, len(q) + 1) - 0.5) / len(q))
            ax.plot(theo, q, ".", ms=1.5, color=c, label=name)
        lim = 8
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim * 2)
        ax.set_title(person[:22], fontsize=9)
        ax.set_xlabel("Exp(1) quantile", fontsize=7)
        ax.set_ylabel("rescaled interval", fontsize=7)
    axes.ravel()[0].legend(fontsize=6, markerscale=4)
    for ax in axes.ravel()[n_p:]:
        ax.axis("off")
    fig.suptitle("Time-rescaling QQ plots: points on the diagonal = correctly "
                 "specified model", fontsize=11)
    fig.tight_layout()
    fig.savefig(figs / "qq_rescaled.png", dpi=130)
    plt.close(fig)

    # ---- KS comparison bar chart -------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(res))
    w = 0.27
    ax.bar(x - w, res["ks_homog"], w, label="Poisson", color="0.6")
    ax.bar(x, res["ks_inhom"], w, label="inhom. Poisson", color="tab:blue")
    ax.bar(x + w, res["ks_hawke"], w, label="Hawkes", color="crimson")
    ax.set_xticks(x)
    ax.set_xticklabels([p[:14] for p in res["person"]], rotation=45, ha="right",
                       fontsize=8)
    ax.set_ylabel("KS statistic (lower = better)")
    ax.legend()
    ax.set_title("Goodness of fit by time-rescaling")
    fig.tight_layout()
    fig.savefig(figs / "ks_comparison.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 250)
    cols = ["person", "n", "alpha", "excit_halflife_min",
            "ks_homog", "ks_inhom", "ks_hawke", "aic_pois", "aic_inhom", "aic_hawkes"]
    print("\n" + res[cols].round(3).to_string(index=False))
    print(f"\nfigures -> {figs.resolve()}")


if __name__ == "__main__":
    main()
