#!/usr/bin/env python
"""
explore.py -- stage 2: identity resolution, descriptive statistics, and
data-derived session segmentation.

Usage:
    python explore.py --data data --figs figs

Produces:
    figs/gaps_loghist.png     per-author inter-commit gap distributions
    figs/circadian.png        hour-of-day, per author
    figs/weekly.png           day-of-week, per author
    figs/sessions.png         session-size and session-threshold diagnostics
    figs/burstiness.png       burstiness vs memory scatter
    data/authors_resolved.parquet
    data/author_stats.csv
"""

import argparse
import re
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

# ----------------------------------------------------------------------------
# identity resolution
# ----------------------------------------------------------------------------

def norm_name(s):
    """Strip accents, symbols, punctuation and case so that 'mwaskom',
    'Michael Waskom' and '☿ Kenneth Reitz' become comparable tokens."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z ]", " ", s.lower())
    return " ".join(s.split())


def email_local(e):
    return str(e).split("@")[0].lower()


# Placeholder/generic email local-parts seen in the wild, mostly from SVN/CVS
# history imported into git without real author metadata (sympy's early
# history uses "devnull@localhost" and "none@none" for dozens of genuinely
# different people). Found via the Priority 3 dataset expansion: at 10 repos
# this never mattered (thousands of authors, none collided); at 45 repos it
# merged 2066 distinct emails into one fake "Antony Lee" super-identity via
# rule 3 below, since every author using one of these placeholders shares the
# same local-part regardless of who they actually are. Rule 3 treats a shared
# local-part as evidence of a shared PERSON -- true for "mwaskom@gmail.com"
# and "mwaskom@uw.edu", false for a placeholder every stub author shares.
PLACEHOLDER_LOCALS = {
    "none", "devnull", "unknown", "user", "root", "admin", "noreply",
    "null", "anonymous", "nobody", "test", "example", "n a", "info",
    "contact", "webmaster", "git", "localhost", "changeme", "your",
}


def resolve_identities(df):
    """Merge author identities using three signals, in decreasing confidence:
      1. identical normalised full name
      2. email local-part matches a name token concatenation (mwaskom <- michael waskom)
      3. shared email local-part across domains

    Returns df with `person_id`, plus a report of what was merged. This is
    deliberately conservative -- it will miss some aliases. Report the misses
    rather than pretending the problem is solved.
    """
    ids = df[["author_email", "author_name"]].drop_duplicates()
    ids["nname"] = ids["author_name"].map(norm_name)
    ids["elocal"] = ids["author_email"].map(email_local)

    # union-find
    parent = {e: e for e in ids["author_email"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # rule 1: same normalised name
    for _, grp in ids.groupby("nname"):
        if len(grp) > 1 and grp["nname"].iloc[0]:
            emails = grp["author_email"].tolist()
            for e in emails[1:]:
                union(emails[0], e)

    # rule 2: email local-part == concatenated or initial+surname form of a name
    name_forms = {}
    for _, r in ids.iterrows():
        toks = r["nname"].split()
        if not toks:
            continue
        forms = {"".join(toks)}
        if len(toks) >= 2:
            forms.add(toks[0][0] + toks[-1])       # mwaskom
            forms.add(toks[0] + toks[-1][0])
            forms.add(toks[0] + "." + toks[-1])
        for f in forms:
            name_forms.setdefault(f, []).append(r["author_email"])

    for _, r in ids.iterrows():
        el = re.sub(r"[^a-z]", "", r["elocal"])
        if el in PLACEHOLDER_LOCALS:
            continue
        for cand in name_forms.get(el, []):
            union(cand, r["author_email"])

    # rule 3: identical email local-part across different domains. Guarded
    # two ways, both found necessary by the Priority 3 dataset expansion:
    # PLACEHOLDER_LOCALS catches known generic stand-ins by name
    # (devnull@localhost, none@none, ...), but that denylist is necessarily
    # incomplete -- at 45 repos, ordinary-looking short local-parts
    # ("github@...", "me@...", "sam@...") independently chosen by MANY
    # unrelated people were enough to chain-merge 2066 emails into one fake
    # identity via transitive union-find, even with the placeholder words
    # excluded. A real single person rarely uses more than a handful of
    # emails across a career; MAX_SHARED_LOCAL_GROUP (4) treats a
    # shared-local-part group bigger than that as a coincidental generic
    # word, not evidence of one person, and skips the merge entirely rather
    # than guessing which subset (if any) is real.
    MAX_SHARED_LOCAL_GROUP = 4
    for _, grp in ids.groupby("elocal"):
        el0 = grp["elocal"].iloc[0]
        if (1 < len(grp) <= MAX_SHARED_LOCAL_GROUP and len(el0) > 3
                and el0 not in PLACEHOLDER_LOCALS):
            emails = grp["author_email"].tolist()
            for e in emails[1:]:
                union(emails[0], e)

    # Post-hoc sanity check, independent of which rule(s) built a cluster.
    # Per-rule caps (PLACEHOLDER_LOCALS, MAX_SHARED_LOCAL_GROUP) each look
    # safe in isolation but union-find composes them: many individually-small,
    # individually-plausible merges chained transitively into one 2066-email
    # "Antony Lee" cluster covering Kenneth Reitz, Adrian Holovaty, Chris
    # Smith, Andreas Mueller and dozens of other genuinely different people --
    # found only by checking the RESULT, not by reasoning about any one rule.
    # No real person has dozens of git emails; a cluster this big is always a
    # false merge. MAX_CLUSTER_EMAILS splits any such cluster back to
    # per-email singletons -- losing whatever few legitimate aliases were in
    # it too, but that is the safe direction to be wrong in (matches this
    # function's own stated design: "deliberately conservative... report the
    # misses rather than pretending the problem is solved").
    MAX_CLUSTER_EMAILS = 15
    roots = {e: find(e) for e in parent}
    cluster_sizes = pd.Series(list(roots.values())).value_counts()
    oversized = set(cluster_sizes[cluster_sizes > MAX_CLUSTER_EMAILS].index)
    split_clusters = {}
    if oversized:
        for e, r in list(roots.items()):
            if r in oversized:
                split_clusters.setdefault(r, 0)
                split_clusters[r] += 1
                parent[e] = e  # undo: each email is its own identity again

    mapping = {e: find(e) for e in parent}
    df = df.copy()
    df["person_id"] = df["author_email"].map(mapping)

    # human-readable label = most common name within the person
    label = (
        df.groupby("person_id")["author_name"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    df["person"] = df["person_id"].map(label)

    # Disambiguate label collisions. person_id (the union-find root) is the
    # real identity; "person" is just a display name for it, and every
    # downstream script (model.py, hsmm.py, evaluate.py) groups by "person",
    # not person_id. A generic first name ("Alex", "Michael", "unknown") is
    # shared by many genuinely different people at this dataset's scale, so
    # without this step those downstream scripts would silently re-merge
    # distinct person_ids that happen to share a display name -- the same
    # failure mode as the oversized-cluster bug above, but happening one
    # step later, after correct resolution, because of what key gets used
    # to read the result back. Found the same way: checking the output
    # (multiple person_ids per label), not by reasoning about the label
    # step in isolation.
    dup_labels = df.groupby("person")["person_id"].nunique()
    dup_labels = set(dup_labels[dup_labels > 1].index)
    if dup_labels:
        rank = (
            df[df["person"].isin(dup_labels)]
            .groupby(["person", "person_id"]).size()
            .rename("n").reset_index()
            .sort_values(["person", "n"], ascending=[True, False])
        )
        rank["suffix"] = rank.groupby("person").cumcount()
        relabel = {
            row.person_id: (row.person if row.suffix == 0 else f"{row.person} #{row.suffix + 1}")
            for row in rank.itertuples()
        }
        df["person"] = df["person_id"].map(lambda pid: relabel.get(pid, label.get(pid)))

    n_before = df["author_email"].nunique()
    n_after = df["person_id"].nunique()
    merged = (
        df.groupby("person")["author_email"].nunique().sort_values(ascending=False)
    )
    return df, {
        "emails": n_before, "people": n_after, "multi": merged[merged > 1],
        "clusters_split": split_clusters,
    }


# ----------------------------------------------------------------------------
# session threshold, derived from the data
# ----------------------------------------------------------------------------

def fit_loggap_mixture(log_gaps):
    """Two-component Gaussian mixture on log10(gap seconds), fitted by EM.

    The claim being tested: commit gaps are bimodal in log space -- a
    within-session mode (seconds to minutes) and a between-session mode
    (hours to days). If that holds, the antimode between the two components is
    a principled session boundary, rather than the usual arbitrary 90 minutes.
    """
    x = np.asarray(log_gaps, float)
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return None

    # init: split at median
    mu = np.array([np.percentile(x, 25), np.percentile(x, 75)])
    sd = np.array([x.std() / 2, x.std() / 2])
    w = np.array([0.5, 0.5])

    for _ in range(300):
        p = np.vstack([w[k] * norm.pdf(x, mu[k], sd[k]) for k in range(2)])
        p /= p.sum(0, keepdims=True) + 1e-300
        nk = p.sum(1)
        w_new = nk / len(x)
        mu_new = (p * x).sum(1) / nk
        sd_new = np.sqrt((p * (x - mu_new[:, None]) ** 2).sum(1) / nk)
        sd_new = np.maximum(sd_new, 1e-3)
        if np.allclose(mu_new, mu, atol=1e-6):
            mu, sd, w = mu_new, sd_new, w_new
            break
        mu, sd, w = mu_new, sd_new, w_new

    order = np.argsort(mu)
    mu, sd, w = mu[order], sd[order], w[order]

    # antimode: minimum of the mixture density between the two means
    def dens(t):
        return sum(w[k] * norm.pdf(t, mu[k], sd[k]) for k in range(2))

    res = minimize_scalar(dens, bounds=(mu[0], mu[1]), method="bounded")
    return {"mu": mu, "sd": sd, "w": w, "antimode_log10s": float(res.x)}


# ----------------------------------------------------------------------------
# descriptive statistics
# ----------------------------------------------------------------------------

def burstiness(gaps):
    """Goh & Barabasi burstiness: (sd - mean)/(sd + mean).
    -1 = perfectly regular, 0 = Poisson, +1 = maximally bursty."""
    g = np.asarray(gaps, float)
    g = g[np.isfinite(g) & (g > 0)]
    if len(g) < 10:
        return np.nan
    m, s = g.mean(), g.std()
    return (s - m) / (s + m)


def memory(gaps):
    """Lag-1 correlation between consecutive gaps. Poisson => 0."""
    g = np.asarray(gaps, float)
    g = g[np.isfinite(g) & (g > 0)]
    if len(g) < 20:
        return np.nan
    return float(np.corrcoef(g[:-1], g[1:])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--figs", default="figs")
    ap.add_argument("--top", type=int, default=12,
                    help="number of most-active people to plot individually")
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data / "commits.parquet")
    df, report = resolve_identities(df)

    print(f"identity resolution: {report['emails']} emails -> {report['people']} people")
    if report["clusters_split"]:
        print(f"  {len(report['clusters_split'])} oversized cluster(s) split back to "
              f"singletons (>15 emails, treated as a false merge, not a real person):")
        for root, n in sorted(report["clusters_split"].items(), key=lambda kv: -kv[1]):
            print(f"    root={root}: {n} emails un-merged")
    if len(report["multi"]):
        print("  merged:")
        for person, n in report["multi"].items():
            print(f"    {person}: {n} emails")

    # recompute gaps AFTER identity merge -- this matters, merging changes them
    df = df.sort_values(["person_id", "author_ts"]).reset_index(drop=True)
    df["gap_s"] = df.groupby("person_id")["author_ts"].diff()
    df["log_gap"] = np.log10(df["gap_s"].clip(lower=1))

    order = df["person"].value_counts()
    top = order.head(args.top).index.tolist()

    # ---- per-person stats -------------------------------------------------
    rows = []
    for person, g in df.groupby("person"):
        gaps = g["gap_s"].dropna().values
        if len(gaps) < 50:
            continue
        mix = fit_loggap_mixture(g["log_gap"].dropna().values)
        thr = 10 ** mix["antimode_log10s"] if mix else np.nan
        rows.append({
            "person": person,
            "n_commits": len(g),
            "n_emails": g["author_email"].nunique(),
            "span_days": (g["author_ts"].max() - g["author_ts"].min()) / 86400,
            "median_gap_min": np.median(gaps) / 60,
            "burstiness": burstiness(gaps),
            "memory": memory(gaps),
            "session_thresh_min": thr / 60 if thr == thr else np.nan,
            "frac_gap_lt_5min": (gaps < 300).mean(),
            "frac_gap_gt_7d": (gaps > 7 * 86400).mean(),
            "share_of_dataset": len(g) / len(df),
        })
    stats = pd.DataFrame(rows).sort_values("n_commits", ascending=False)
    stats.to_csv(data / "author_stats.csv", index=False)

    # ---- sessions using each person's own threshold ------------------------
    thr_map = dict(zip(stats["person"], stats["session_thresh_min"] * 60))
    df["thr"] = df["person"].map(thr_map)
    df["new_session"] = (df["gap_s"].isna()) | (df["gap_s"] > df["thr"])
    df["session_id"] = df.groupby("person")["new_session"].cumsum()
    sess = df.groupby(["person", "session_id"]).agg(
        n=("sha", "size"),
        dur_min=("author_ts", lambda s: (s.max() - s.min()) / 60),
        start_hour=("hour", "first"),
    ).reset_index()

    df.to_parquet(data / "commits_resolved.parquet", index=False)
    sess.to_parquet(data / "sessions.parquet", index=False)

    # ---- figures -----------------------------------------------------------
    n = len(top)
    ncol, nrow = 4, int(np.ceil(n / 4))

    # 1. log-gap histograms with fitted mixture + antimode
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.6 * nrow), squeeze=False)
    for ax, person in zip(axes.ravel(), top):
        lg = df.loc[df["person"] == person, "log_gap"].dropna()
        ax.hist(lg, bins=60, density=True, color="0.75", edgecolor="none")
        mix = fit_loggap_mixture(lg.values)
        if mix:
            xs = np.linspace(lg.min(), lg.max(), 400)
            for k in range(2):
                ax.plot(xs, mix["w"][k] * norm.pdf(xs, mix["mu"][k], mix["sd"][k]),
                        lw=1.2)
            ax.axvline(mix["antimode_log10s"], color="crimson", ls="--", lw=1.2)
            ax.set_title(f"{person[:22]}  thr={10**mix['antimode_log10s']/60:.0f}m",
                         fontsize=9)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
        ax.set_xticklabels(["1s", "10s", "2m", "17m", "3h", "1d", "12d"], fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Inter-commit gaps, log10 seconds, with 2-component mixture "
                 "and derived session threshold", fontsize=11)
    fig.tight_layout()
    fig.savefig(figs / "gaps_loghist.png", dpi=130)
    plt.close(fig)

    # 2. circadian
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.4 * nrow),
                             squeeze=False, subplot_kw={"projection": "polar"})
    for ax, person in zip(axes.ravel(), top):
        h = df.loc[df["person"] == person, "hour"].dropna()
        counts, edges = np.histogram(h, bins=24, range=(0, 24))
        theta = (edges[:-1] + 0.5) / 24 * 2 * np.pi
        ax.bar(theta, counts, width=2 * np.pi / 24, color="steelblue")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
        ax.set_xticklabels(["0", "3", "6", "9", "12", "15", "18", "21"], fontsize=7)
        ax.set_yticklabels([])
        ax.set_title(person[:22], fontsize=9, pad=12)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Commit hour, author local time", fontsize=11)
    fig.tight_layout()
    fig.savefig(figs / "circadian.png", dpi=130)
    plt.close(fig)

    # 3. weekday
    fig, ax = plt.subplots(figsize=(9, 4))
    wk = (df.groupby(["person", "weekday"]).size()
            .unstack(fill_value=0).loc[top])
    wk = wk.div(wk.sum(1), axis=0)
    for person in top:
        ax.plot(range(7), wk.loc[person], marker="o", ms=3, lw=1, label=person[:18])
    ax.set_xticks(range(7))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("share of commits")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Weekly rhythm differs sharply between people")
    fig.tight_layout()
    fig.savefig(figs / "weekly.png", dpi=130)
    plt.close(fig)

    # 4. sessions
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    axs[0].hist(sess["n"], bins=np.arange(1, 30), color="0.6")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("commits per session")
    axs[0].set_title("Session size")
    axs[1].hist(sess.loc[sess.dur_min > 0, "dur_min"], bins=60, color="0.6")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("session duration (min)")
    axs[1].set_title("Session length")
    axs[2].hist(sess["start_hour"], bins=24, range=(0, 24), color="0.6")
    axs[2].set_xlabel("session start hour (local)")
    axs[2].set_title("When sessions begin")
    fig.tight_layout()
    fig.savefig(figs / "sessions.png", dpi=130)
    plt.close(fig)

    # 5. burstiness / memory plane
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(stats["memory"], stats["burstiness"],
               s=np.sqrt(stats["n_commits"]) * 3, alpha=0.7, color="darkorange",
               edgecolor="k", lw=0.4)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.plot(0, 0, "b*", ms=14)
    ax.annotate("Poisson", (0, 0), textcoords="offset points", xytext=(8, -12),
                color="b", fontsize=9)
    for _, r in stats.head(8).iterrows():
        ax.annotate(r["person"][:16], (r["memory"], r["burstiness"]),
                    fontsize=7, textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("memory  (lag-1 gap correlation)")
    ax.set_ylabel("burstiness  (sd-mean)/(sd+mean)")
    ax.set_title("Every author sits far from the Poisson point")
    fig.tight_layout()
    fig.savefig(figs / "burstiness.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("\n" + stats.round(3).to_string(index=False))
    print(f"\nfigures -> {figs.resolve()}")


if __name__ == "__main__":
    main()
