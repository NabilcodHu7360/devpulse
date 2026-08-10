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
Both sojourn distributions are fitted against four candidates -- lognormal,
Weibull, gamma, and a gamma-body/generalised-Pareto-tail splice -- and the
winner is chosen by a tail-weighted Anderson-Darling statistic, not AIC.
AIC is reported alongside for audit (see fit_positive / SplicedGPD).

Consecutive sojourns of the same type (span-to-span, dormancy-to-dormancy)
are no longer drawn independently: each is correlated with the previous one
via a per-person Gaussian-copula AR(1) chain (see fit_ar1_dependence /
ar1_step), which is what --dependence=ar1 (the default) uses. --dependence=iid
disables this for A/B comparison against the old behaviour.

Usage:
    python src/model.py --data data --figs figs --dormancy-hours 24 --simulate 5
    python src/model.py --data data --sensitivity
    python src/model.py --data data --figs figs --simulate 5 --dependence iid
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
from scipy.stats import genpareto
from scipy.stats import kstest, lognorm, weibull_min
from scipy.stats import norm as _norm_dist

HOURS_PER_WEEK = 168


# ----------------------------------------------------------------------------
# spliced gamma-body / generalised-Pareto-tail distribution
# ----------------------------------------------------------------------------
#
# gap_p90 is the single strongest adversarial-classifier feature (see
# ROADMAP.md), which points at the upper tail specifically. lognorm/weibull/
# gamma are each fit over the WHOLE range, so a bulk that is 90% of the mass
# dominates the fit and the tail is whatever falls out. This candidate fits
# the tail on its own terms: everything below a threshold u is gamma, and the
# exceedances above u are fit as a generalised Pareto (the standard
# peaks-over-threshold approach in extreme value theory). u is fixed at a
# stated quantile of the data, not chosen by the fit -- the project's rule,
# from a previous incident where a threshold silently selected 3.4 hours and
# called a lunch break "dormancy" (see README, "Negative results").

class SplicedGPD:
    """Gamma body below threshold u (== q_threshold quantile of the data),
    generalised Pareto tail above it. Implements the slice of the
    scipy.stats interface this module relies on (fit/logpdf/cdf/ppf/rvs) so
    it can sit in CANDIDATE_DISTS next to the scipy distributions.

    params tuple, in order: (u, p_exceed, gamma_a, gamma_loc, gamma_scale,
    gpd_shape, gpd_scale). p_exceed is the empirical fraction of the data
    above u, not fit -- it is what makes the CDF continuous at u by
    construction.
    """
    name = "gpd_tail"
    q_threshold = 0.90  # explicit choice: matches gap_p90, the flagged feature

    @classmethod
    def fit(cls, x, floc=0):
        x = np.sort(np.asarray(x, float))
        n = len(x)
        u = float(np.quantile(x, cls.q_threshold))
        exceed = x[x > u] - u
        if len(exceed) < 8:
            raise RuntimeError("fewer than 8 exceedances above threshold; "
                               "cannot fit a stable GPD tail")
        ga, gloc, gscale = gamma_dist.fit(x, floc=0)
        c, _, scale = genpareto.fit(exceed, floc=0)
        p_exceed = len(exceed) / n
        return (u, float(p_exceed), float(ga), float(gloc), float(gscale),
                float(c), float(scale))

    @staticmethod
    def _unpack(params):
        u, p_exceed, ga, gloc, gscale, c, scale = params
        return u, p_exceed, ga, gloc, gscale, c, scale

    @classmethod
    def logpdf(cls, x, *params):
        u, p_exceed, ga, gloc, gscale, c, scale = cls._unpack(params)
        x = np.atleast_1d(np.asarray(x, float))
        out = np.full(x.shape, -np.inf)
        below, above = x <= u, x > u
        body_norm = max(gamma_dist.cdf(u, ga, gloc, gscale), 1e-12)
        if below.any():
            out[below] = (np.log(max(1 - p_exceed, 1e-12))
                          + gamma_dist.logpdf(x[below], ga, gloc, gscale)
                          - np.log(body_norm))
        if above.any():
            out[above] = (np.log(max(p_exceed, 1e-12))
                          + genpareto.logpdf(x[above] - u, c, 0, scale))
        return out

    @classmethod
    def cdf(cls, x, *params):
        u, p_exceed, ga, gloc, gscale, c, scale = cls._unpack(params)
        x = np.atleast_1d(np.asarray(x, float))
        out = np.empty(x.shape)
        below, above = x <= u, x > u
        body_norm = max(gamma_dist.cdf(u, ga, gloc, gscale), 1e-12)
        if below.any():
            out[below] = (1 - p_exceed) * (gamma_dist.cdf(x[below], ga, gloc, gscale)
                                           / body_norm)
        if above.any():
            out[above] = (1 - p_exceed) + p_exceed * genpareto.cdf(x[above] - u, c, 0, scale)
        return np.clip(out, 0.0, 1.0)

    @classmethod
    def ppf(cls, q, *params):
        u, p_exceed, ga, gloc, gscale, c, scale = cls._unpack(params)
        q = np.atleast_1d(np.asarray(q, float))
        out = np.empty(q.shape)
        thresh_q = 1 - p_exceed
        below, above = q <= thresh_q, q > thresh_q
        body_norm = max(gamma_dist.cdf(u, ga, gloc, gscale), 1e-12)
        if below.any():
            target = np.clip(q[below] * body_norm / max(1 - p_exceed, 1e-12), 0, body_norm)
            out[below] = gamma_dist.ppf(target, ga, gloc, gscale)
        if above.any():
            tail_q = np.clip((q[above] - thresh_q) / max(p_exceed, 1e-12), 0, 1 - 1e-12)
            out[above] = u + genpareto.ppf(tail_q, c, loc=0, scale=scale)
        return out

    @classmethod
    def rvs(cls, *params, size=1, random_state=None):
        u, p_exceed, ga, gloc, gscale, c, scale = cls._unpack(params)
        rng = (random_state if isinstance(random_state, np.random.Generator)
               else np.random.default_rng(random_state))
        is_tail = rng.random(size) < p_exceed
        out = np.empty(size)
        n_tail = int(is_tail.sum())
        if n_tail:
            out[is_tail] = u + genpareto.rvs(c, loc=0, scale=scale, size=n_tail,
                                             random_state=rng)
        n_body = size - n_tail
        if n_body:
            body_norm = max(gamma_dist.cdf(u, ga, gloc, gscale), 1e-12)
            uu = rng.random(n_body) * body_norm
            out[~is_tail] = gamma_dist.ppf(uu, ga, gloc, gscale)
        return out

    @classmethod
    def mean(cls, *params):
        """No closed form for the spliced mean is derived here -- estimated
        by Monte Carlo (fixed seed, so it's deterministic and reproducible,
        not a source of run-to-run noise) instead. Only used as a selection
        diagnostic (see fit_positive's mean-matching safeguard), never for
        simulation itself, so this level of precision is enough."""
        draws = cls.rvs(*params, size=50000, random_state=np.random.default_rng(0))
        return float(np.mean(draws))


CANDIDATE_DISTS = {"lognorm": lognorm, "weibull": weibull_min, "gamma": gamma_dist,
                   "gpd_tail": SplicedGPD}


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
# timestamp collapsing
# ----------------------------------------------------------------------------

SIMULTANEOUS_TOL_S = 1.0
# Found via the Priority-3-expansion excitation-kernel investigation (see
# ROADMAP.md): several people's within-span KS badly failed, a power-law
# kernel didn't fix it (AIC improved, KS barely moved -- both kernel families
# independently collapsed to the same near-instant-decay degenerate fit), and
# the actual cause turned out to be data, not model form. Their gap
# histograms are cleanly bimodal: a spike of EXACT-zero-second gaps (multiple
# commits sharing one git author timestamp -- git's timestamp resolution is
# 1 second, and this many same-second commits per person is a signature of
# scripted/bulk commits, rebases, or import tooling, not organic typing
# speed) and then nothing at all until real human-paced gaps resume around
# 2-10s+. There is no ambiguous middle ground to pick a threshold in --
# 1.0s sits in the gap in the histogram itself, not a value searched to
# improve any fit.

def collapse_simultaneous(ts, tol_s=SIMULTANEOUS_TOL_S):
    """Merge runs of commits within tol_s seconds of each other into one
    logical event (keeping the first timestamp in each run). Applied before
    any point-process fitting -- these bursts have no organic self-excitation
    interpretation, and left in, they drag every span's fitted decay rate
    toward "instantaneous" trying to explain a burst that isn't part of the
    same process as the rest of that span's timing.

    Returns (collapsed_ts, n_merged) so callers can report how much this
    changed a person's event count, same transparency convention as
    squash_fraction in collect.py.
    """
    ts = np.sort(np.asarray(ts, dtype=float))
    if len(ts) < 2:
        return ts.copy(), 0
    gaps = np.diff(ts)
    keep = np.concatenate([[True], gaps >= tol_s])
    collapsed = ts[keep]
    return collapsed, int(len(ts) - len(collapsed))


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

UPPER_QUANTILES = (0.80, 0.90, 0.95, 0.99)


def anderson_darling_stat(x, dist, params):
    """Anderson-Darling goodness-of-fit statistic.

    Unlike KS (which takes the single worst vertical gap between the
    empirical and fitted CDF, usually near the median where the data is
    densest), AD weights every point by 1 / (F(x) * (1 - F(x))), which blows
    up as F -> 0 or 1. A distribution with the right bulk and the wrong tail
    scores fine on KS and badly on AD. That is the property we want, since
    gap_p90 -- not the median gap -- is what the classifier is keying on.
    """
    x = np.sort(np.asarray(x, float))
    n = len(x)
    Fx = np.clip(dist.cdf(x, *params), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    s = np.sum((2 * i - 1) * (np.log(Fx) + np.log(1 - Fx[::-1])))
    return float(-n - s / n)


def upper_quantile_error(x, dist, params, qs=UPPER_QUANTILES):
    """Mean relative error between empirical and fitted quantiles, restricted
    to the upper tail (80/90/95/99th pct) -- a second, more literal reading of
    'weight the upper quantiles' alongside the AD statistic. Reported for
    every candidate regardless of which criterion selects the winner."""
    emp_q = np.quantile(x, qs)
    fit_q = dist.ppf(np.array(qs), *params)
    return float(np.mean(np.abs(fit_q - emp_q) / np.maximum(emp_q, 1e-9)))


MEAN_ERR_OVERRIDE_THRESHOLD = 0.20
# fit_positive's mean-matching safeguard trips if the AD-selected candidate's
# mean is off by more than this fraction. 20% is a stated tolerance, not a
# value searched to fix any specific person: it's meant to catch a candidate
# that nails the bulk (most sojourns are short) while badly missing the mean
# (a few extreme values that Anderson-Darling, which weights every SORTED
# point roughly equally, doesn't have to fit well to score fine overall).
# Found because simulate_drawn() was silently under-generating events for
# several people once HSMM-derived span durations got much more heavy-tailed
# than the old 24h-threshold segmentation's -- see ROADMAP.md.


def fit_positive(x, name_hint=""):
    """Fit lognormal / Weibull / gamma / gamma-body+GPD-tail to positive data.

    Three selections are computed and kept on the returned dict:

      best_aic  -- the old rule. AIC is an aggregate fit measure dominated by
                   the bulk of the distribution (n=few hundred sojourns, and
                   90% of them are below the p90 threshold), so it will
                   happily pick a distribution whose tail is wrong as long as
                   the middle is good.
      best_tail -- lowest Anderson-Darling statistic, tail-sensitive by
                   construction (see anderson_darling_stat).
      best_mean_match -- lowest relative error against the empirical mean.

    `best` (the one actually used for simulation) is best_tail UNLESS its
    mean is off by more than MEAN_ERR_OVERRIDE_THRESHOLD, in which case
    `best` falls back to best_mean_match and `mean_override` is set to True.
    This matters specifically for simulation volume: simulate_drawn() draws
    fresh span/dormancy durations from this fit every cycle, so the fit's
    MEAN determines simulated total active time over a long run even if its
    shape elsewhere is a good tail fit. All three selections and the
    override flag are reported so this is auditable, not a silent decision
    -- this project's stated rule after the dormancy-threshold incident (see
    README).
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 15:
        return None
    emp_mean = float(np.mean(x))
    out = {}
    for name, dist in CANDIDATE_DISTS.items():
        try:
            if name == "gpd_tail" and len(x) < 40:
                # need enough data above the 90th-pct threshold (>=8
                # exceedances) for the GPD fit to be anything but noise
                continue
            par = dist.fit(x, floc=0)
            ll = float(np.sum(dist.logpdf(x, *par)))
            if not np.isfinite(ll):
                continue
            fitted_mean = float(dist.mean(*par))
            out[name] = {
                "params": [float(p) for p in par],
                "aic": float(2 * len(par) - 2 * ll),
                "ks": float(kstest(x, lambda v, p=par: dist.cdf(v, *p)).statistic),
                "ad": anderson_darling_stat(x, dist, par),
                "q_err_upper": upper_quantile_error(x, dist, par),
                "mean_err": abs(fitted_mean - emp_mean) / max(emp_mean, 1e-9),
            }
        except Exception:
            continue
    if not out:
        return None

    best_aic = min(out, key=lambda k: out[k]["aic"])
    best_tail = min(out, key=lambda k: out[k]["ad"])
    best_mean_match = min(out, key=lambda k: out[k]["mean_err"])

    mean_override = out[best_tail]["mean_err"] > MEAN_ERR_OVERRIDE_THRESHOLD
    best = best_mean_match if mean_override else best_tail

    return {
        "best": best,
        "best_aic": best_aic,
        "best_tail": best_tail,
        "best_mean_match": best_mean_match,
        "mean_override": mean_override,
        "selection_changed": best_aic != best_tail,
        "fits": out,
        "n": int(len(x)),
        "what": name_hint,
    }


def draw(fit, rng, size=1):
    dist = CANDIDATE_DISTS[fit["best"]]
    return dist.rvs(*fit["fits"][fit["best"]]["params"], size=size,
                    random_state=rng)


# ----------------------------------------------------------------------------
# dependence between consecutive sojourns (Priority 1 item 1)
# ----------------------------------------------------------------------------
#
# Priority 1 item 2 (fitting span/dormancy tails better) left n_active_days --
# the single largest adversarial-classifier feature, 4-8x bigger than anything
# else -- completely unmoved (see ROADMAP.md, Resolved). draw()/simulate_drawn
# treat each sojourn as an independent draw from its marginal distribution,
# which destroys "regimes": a busy month is a run of long spans and short
# dormancies, a quiet stretch is the opposite, and sampling i.i.d. means every
# month looks like an average month.
#
# Fix: a Gaussian copula, AR(1) in the copula's z-space, applied SEPARATELY to
# the span sequence and the dormancy sequence (each in its own chronological
# order, skipping over the other type). Concretely: transform each duration
# through its already-fitted marginal CDF to a uniform, then through the
# standard-normal quantile function to a z-score. z-scores are marginally
# N(0,1) by construction regardless of what the underlying duration
# distribution is, so a single correlation coefficient rho = corr(z_i, z_i+1)
# is comparable across people and across span vs. dormancy. To simulate,
# invert the same transform: draw z_i = rho*z_i-1 + sqrt(1-rho^2)*noise, map
# back through the standard-normal CDF to a uniform, then through the
# marginal's PPF to get a duration. rho=0 reduces exactly to the old i.i.d.
# behaviour (draw() above), which is what --dependence=iid selects, so the
# effect of turning dependence on is auditable rather than baked in.
#
# This only models same-type serial correlation (span_i with span_i+1,
# dormancy_i with dormancy_i+1) and not cross-type coupling (whether a long
# span is typically followed by a short dormancy in the SAME episode) -- see
# ROADMAP.md for why that was left for a follow-up rather than folded in here.

def fit_ar1_dependence(x, fit, eps=1e-6):
    """Lag-1 autocorrelation of a sojourn-duration sequence, measured in its
    own Gaussian-copula (probit) space using the marginal already selected by
    fit_positive. x must be in chronological order. Returns rho=0.0 (i.e. no
    measurable dependence, falls back to i.i.d.) when there isn't enough data
    to estimate it -- an explicit floor, not a silently-ignored failure."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    if fit is None or len(x) < 20:
        return {"rho": 0.0, "n": int(len(x))}
    dist = CANDIDATE_DISTS[fit["best"]]
    params = fit["fits"][fit["best"]]["params"]
    u = np.clip(dist.cdf(x, *params), eps, 1 - eps)
    z = _norm_dist.ppf(u)
    z = z[np.isfinite(z)]
    if len(z) < 20:
        return {"rho": 0.0, "n": int(len(x))}
    rho = float(np.corrcoef(z[:-1], z[1:])[0, 1])
    if not np.isfinite(rho):
        rho = 0.0
    return {"rho": float(np.clip(rho, -0.95, 0.95)), "n": int(len(x))}


def ar1_step(fit, rho, z_prev, rng):
    """One correlated draw in the copula/AR(1) chain for a sojourn type.
    z_prev=None starts the chain from the stationary distribution N(0,1).
    Returns (duration, z) -- the caller carries z into the next call so the
    chain persists across the whole simulated timeline. rho=0.0 makes this
    identical in distribution to draw(fit, rng, size=1)."""
    dist = CANDIDATE_DISTS[fit["best"]]
    params = fit["fits"][fit["best"]]["params"]
    if z_prev is None or rho == 0.0:
        z = rng.normal()
    else:
        sd = np.sqrt(max(1 - rho ** 2, 1e-9))
        z = rho * z_prev + sd * rng.normal()
    u = float(np.clip(_norm_dist.cdf(z), 1e-6, 1 - 1e-6))
    x = float(dist.ppf(u, *params))
    return x, z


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

def simulate_drawn(m, T_hours, rng, n_target=None, dependence="ar1"):
    """Simulator A: span durations drawn from a fitted distribution.

    Known failure: span duration and event count are the same underlying
    process, so sampling them independently over-generates (~7x). Retained
    because its failure mode is milder and more interpretable than B's, and
    because the contrast between the two is the argument for a latent-state
    model. `n_target` optionally truncates output to the real event count so
    downstream distribution shapes remain comparable.

    `dependence` selects how successive span/dormancy draws relate:
      "iid" -- the original behaviour, each draw independent of the last.
      "ar1" -- Priority 1 item 1's fix: each draw correlated with the
               previous draw of the SAME type via the copula/AR(1) chain in
               ar1_step(), using the person's fitted rho (0.0 if unmeasured,
               which makes this identical to "iid").
    """
    profile, off = m["profile"], m["offset_h"]
    mu, alpha, beta = (m["hawkes"][k] for k in ("mu", "alpha", "beta"))
    pmax = profile.max()
    t, events, guard = 0.0, [], 0
    rho_span = m.get("span_rho", 0.0) if dependence == "ar1" else 0.0
    rho_dorm = m.get("dormancy_rho", 0.0) if dependence == "ar1" else 0.0
    z_span, z_dorm = None, None

    while t < T_hours and guard < 300000:
        guard += 1
        span_len_raw, z_span = ar1_step(m["span_fit"], rho_span, z_span, rng)
        span_len = float(np.clip(span_len_raw, 1 / 60, 24 * 14))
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
        dorm_raw, z_dorm = ar1_step(m["dormancy_fit"], rho_dorm, z_dorm, rng)
        t = span_end + float(np.clip(dorm_raw, m["D_hours"], 24 * 400))
    ev = np.array(events)
    if n_target is not None and len(ev) > n_target:
        ev = ev[:n_target]
    return ev


def simulate(m, T_hours, rng, t0_offset=0.0, dependence="ar1"):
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

    `dependence`: see simulate_drawn(). Only the dormancy draw is a free
    choice here (span "duration" is emergent, not drawn), so only the
    dormancy chain's rho applies.
    """
    profile, off = m["profile"], m["offset_h"]
    hk = m["hawkes"]
    mu, alpha, beta = hk["mu"], hk["alpha"], hk["beta"]
    D = m["D_hours"]
    pmax = profile.max()
    rho_dorm = m.get("dormancy_rho", 0.0) if dependence == "ar1" else 0.0
    z_dorm = None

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
            dorm_raw, z_dorm = ar1_step(m["dormancy_fit"], rho_dorm, z_dorm, rng)
            t = last_event + float(np.clip(dorm_raw, D, 24 * 400))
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
    ts, n_merged = collapse_simultaneous(ts)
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

    # Priority 1 item 1: lag-1 dependence within each sojourn-type sequence
    # (chronological order, same-type only -- see the block above draw()).
    span_dep = fit_ar1_dependence(sdur, span_fit)
    dorm_dep = fit_ar1_dependence(dorm, dorm_fit)

    return {
        "profile": profile, "offset_h": off, "hawkes": hk,
        "span_fit": span_fit, "dormancy_fit": dorm_fit,
        "span_rho": span_dep["rho"], "dormancy_rho": dorm_dep["rho"],
        "span_rho_n": span_dep["n"], "dormancy_rho_n": dorm_dep["n"],
        "D_hours": D_hours, "T": float(t[-1]),
        "spans": spans, "dormancies": dorm, "span_durations": sdur,
        "t": t, "n_simultaneous_merged": n_merged,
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
    ap.add_argument("--dependence", choices=["iid", "ar1"], default="ar1",
                    help="ar1 (default) = consecutive same-type sojourns "
                         "correlated via a Gaussian-copula AR(1) chain fit per "
                         "person (Priority 1 item 1); iid = the original "
                         "independent draws, kept for A/B comparison.")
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
            # selection used for simulation (tail-weighted: lowest AD stat)
            "span_dist": m["span_fit"]["best"] if m["span_fit"] else None,
            "dorm_dist": m["dormancy_fit"]["best"],
            # old rule, kept for audit -- see fit_positive docstring
            "span_dist_aic": m["span_fit"]["best_aic"] if m["span_fit"] else None,
            "dorm_dist_aic": m["dormancy_fit"]["best_aic"],
            "dorm_selection_changed": m["dormancy_fit"]["selection_changed"],
            "span_selection_changed": (m["span_fit"]["selection_changed"]
                                       if m["span_fit"] else None),
            "dorm_ks": round(m["dormancy_fit"]["fits"][m["dormancy_fit"]["best"]]["ks"], 3),
            "dorm_ad": round(m["dormancy_fit"]["fits"][m["dormancy_fit"]["best"]]["ad"], 3),
            "dorm_q_err_upper": round(
                m["dormancy_fit"]["fits"][m["dormancy_fit"]["best"]]["q_err_upper"], 3),
            "ks_within_span": round(ks.statistic, 3) if ks else np.nan,
            # Priority 1 item 1: lag-1 dependence within each sojourn type
            "span_rho": round(m["span_rho"], 3),
            "dormancy_rho": round(m["dormancy_rho"], 3),
        })
        models[person] = m
        flag = " *AIC/AD disagree*" if m["dormancy_fit"]["selection_changed"] else ""
        print(f"{person[:22]:<22} spans={len(m['spans']):<4} "
              f"active={rows[-1]['frac_time_active']:.1%} "
              f"alpha={rows[-1]['alpha']:.2f} "
              f"maxdorm={rows[-1]['max_dormancy_d']:.0f}d "
              f"dorm_dist={rows[-1]['dorm_dist']}(aic:{rows[-1]['dorm_dist_aic']}){flag} "
              f"rho_span={rows[-1]['span_rho']} rho_dorm={rows[-1]['dormancy_rho']} "
              f"KS_span={rows[-1]['ks_within_span']}")

    res = pd.DataFrame(rows)
    res.to_csv(data / "model_v2.csv", index=False)

    n_dorm_changed = int(res["dorm_selection_changed"].sum())
    n_span_changed = int(res["span_selection_changed"].sum())
    print(f"\nAIC vs tail-weighted (AD) selection: dormancy distribution changed "
          f"for {n_dorm_changed}/{len(res)} people, span distribution for "
          f"{n_span_changed}/{len(res)} people.")
    print(f"Lag-1 dependence (Priority 1 item 1), dependence={args.dependence}: "
          f"median rho_span={res['span_rho'].median():.3f} "
          f"(range {res['span_rho'].min():.2f} to {res['span_rho'].max():.2f}), "
          f"median rho_dormancy={res['dormancy_rho'].median():.3f} "
          f"(range {res['dormancy_rho'].min():.2f} to {res['dormancy_rho'].max():.2f})")

    # ---- simulate and store for evaluate.py --------------------------------
    if args.simulate:
        sims = {}
        for person, m in models.items():
            reps = []
            for _ in range(args.simulate):
                ev = (simulate_drawn(m, m["T"], rng, n_target=len(m["t"]),
                                     dependence=args.dependence)
                      if args.sim_mode == "drawn"
                      else simulate(m, m["T"], rng, dependence=args.dependence))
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
