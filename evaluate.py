#!/usr/bin/env python
"""
evaluate.py -- stage 5: adversarial evaluation.

Time-rescaling KS tests the model where it was fitted. That is not enough here:
the within-span KS looked excellent (0.03-0.14) while the simulator was visibly
missing the entire long-gap lobe of the distribution, because the KS test was
run on data with the long gaps removed.

The generative test is harder to fool. Train a gradient-boosted classifier to
distinguish windows of real commit history from windows of simulated history.

    AUC ~ 0.5  the model reproduces everything the classifier can measure
    AUC ~ 1.0  the model is trivially distinguishable

Feature importances then say exactly WHICH statistics give the model away,
which is the actionable output -- more useful than the AUC itself.

Usage:
    python src/evaluate.py --data data --figs figs
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve

WINDOW_DAYS = 30


def window_features(t_hours, offset_h, window_h=WINDOW_DAYS * 24):
    """Summary statistics over fixed-length windows of a commit sequence.

    Deliberately the kind of thing a person could compute by eye from a
    contribution graph plus `git log`: how many commits, how clustered, what
    time of day, how long the silences are.
    """
    if len(t_hours) < 10:
        return []
    t = np.asarray(t_hours, float)
    rows = []
    start = t[0]
    while start < t[-1]:
        w = t[(t >= start) & (t < start + window_h)]
        start += window_h
        if len(w) < 5:
            continue
        g = np.diff(w)
        lg = np.log10(np.maximum(g * 3600, 1))
        hod = (w + offset_h) % 24
        dow = ((w + offset_h) / 24) % 7

        rows.append({
            "n_commits": len(w),
            "gap_med": np.median(lg),
            "gap_iqr": np.percentile(lg, 75) - np.percentile(lg, 25),
            "gap_p90": np.percentile(lg, 90),
            "gap_max": lg.max(),
            "gap_skew": float(((lg - lg.mean()) ** 3).mean() / (lg.std() ** 3 + 1e-9)),
            "frac_lt_5min": float((g < 5 / 60).mean()),
            "frac_gt_1d": float((g > 24).mean()),
            "burstiness": float((g.std() - g.mean()) / (g.std() + g.mean() + 1e-9)),
            "memory": float(np.corrcoef(g[:-1], g[1:])[0, 1]) if len(g) > 5 else 0.0,
            "hour_mean": float(np.mean(np.sin(hod / 24 * 2 * np.pi))),
            "hour_conc": float(np.abs(np.mean(np.exp(1j * hod / 24 * 2 * np.pi)))),
            "weekend_frac": float(np.mean(dow >= 5)),
            "n_active_days": float(len(np.unique((w + offset_h) // 24))),
            "commits_per_active_day": len(w) / max(len(np.unique((w + offset_h) // 24)), 1),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="figs")
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)

    with open(data / "simulations.pkl", "rb") as f:
        blob = pickle.load(f)

    X, y, who = [], [], []
    for person, real_t in blob["real"].items():
        off = blob["offsets"][person]
        for r in window_features(real_t, off):
            X.append(r); y.append(0); who.append(person)
        for sim in blob["sims"].get(person, []):
            for r in window_features(sim, off):
                X.append(r); y.append(1); who.append(person)

    X = pd.DataFrame(X)
    y = np.array(y)
    who = np.array(who)
    print(f"windows: {len(y)}  real={np.sum(y==0)}  simulated={np.sum(y==1)}")
    if len(np.unique(y)) < 2 or len(y) < 40:
        print("Not enough windows -- simulate more replicates.")
        return

    # Priority 3: hold out whole PEOPLE, not windows. StratifiedKFold-by-
    # window let windows from the same person appear in both train and test
    # -- a classifier can learn "this looks like Kenneth Reitz's rhythm" from
    # one window and use it on another window of the SAME person's real vs
    # simulated data, which leaks person-specific signal into what's supposed
    # to be a held-out generalisation test. StratifiedGroupKFold groups by
    # `who` (person) so every window from a given person is in exactly one
    # fold, while still balancing real/simulated within each fold as well as
    # the grouping constraint allows.
    n_splits = min(5, pd.Series(who).nunique())
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         random_state=0)
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=0)
    prob = cross_val_predict(clf, X, y, cv=cv, groups=who, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, prob)
    print(f"\nadversarial AUC = {auc:.3f}   (0.5 = indistinguishable, "
          f"1.0 = trivially separable)  [{n_splits}-fold, held out by person]")

    clf.fit(X, y)
    imp = permutation_importance(clf, X, y, n_repeats=10, random_state=0,
                                 scoring="roc_auc")
    order = np.argsort(imp.importances_mean)[::-1]

    print("\nwhat gives the model away (permutation importance on AUC):")
    for i in order[:10]:
        print(f"  {X.columns[i]:<24} {imp.importances_mean[i]:+.4f}")

    # per-person AUC: which people are modelled best?
    per = []
    for person in set(who):
        mask = np.array([w == person for w in who])
        if len(np.unique(y[mask])) == 2 and mask.sum() > 20:
            per.append({"person": person, "n_windows": int(mask.sum()),
                        "auc": round(roc_auc_score(y[mask], prob[mask]), 3)})
    per = pd.DataFrame(per).sort_values("auc")
    print("\nper-person separability (lower = better modelled):")
    print(per.to_string(index=False))
    per.to_csv(data / "adversarial_auc.csv", index=False)

    # ---- figures -----------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    fpr, tpr, _ = roc_curve(y, prob)
    axs[0].plot(fpr, tpr, color="crimson", lw=2)
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set_xlabel("false positive rate")
    axs[0].set_ylabel("true positive rate")
    axs[0].set_title(f"Real vs simulated, AUC = {auc:.3f}")

    k = min(10, len(order))
    axs[1].barh(range(k), imp.importances_mean[order[:k]][::-1], color="steelblue")
    axs[1].set_yticks(range(k))
    axs[1].set_yticklabels([X.columns[i] for i in order[:k]][::-1], fontsize=8)
    axs[1].set_xlabel("drop in AUC when shuffled")
    axs[1].set_title("Which statistics expose the simulation")
    fig.tight_layout()
    fig.savefig(figs / "adversarial.png", dpi=130)
    plt.close(fig)
    print(f"\nfigures -> {figs.resolve()}")


if __name__ == "__main__":
    main()
