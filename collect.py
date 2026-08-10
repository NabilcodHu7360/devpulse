#!/usr/bin/env python
"""
collect.py -- build a commit-timing dataset from public git repositories.

Stage 1 of the commit-behaviour modelling project. Clones repos (blobless by
default, so it's fast), parses `git log`, strips bots and squash-merged repos,
and emits a tidy per-commit table plus a per-author summary.

Usage (PowerShell):
    python collect.py --repos repos.txt --out data
    python collect.py --repos repos.txt --out data --numstat   # slow, full clones

Output:
    data/commits.parquet     one row per commit
    data/authors.parquet     one row per (author, repo) with kept/dropped reason
    data/repos.json          per-repo metadata + why a repo was dropped
    cache/<owner>__<name>.git  bare clones (reused on rerun)
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# git plumbing
# ----------------------------------------------------------------------------

# Unit/record separators: bytes that will never appear in a commit message.
FIELD_SEP = "\x1f"
REC_SEP = "\x1e"

LOG_FORMAT = FIELD_SEP.join(["%H", "%an", "%ae", "%at", "%ai", "%ct", "%P", "%s"])


def run_git(args, cwd=None, check=True):
    """Run git, returning stdout as text. Decodes as utf-8 with replacement:
    commit messages in the wild contain every encoding ever invented."""
    proc = subprocess.run(
        ["git"] + args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"git {' '.join(args[:3])}... failed: {err}")
    return proc.stdout.decode("utf-8", "replace")


def clone(repo, cache_dir, blobless=True):
    """Bare-clone a repo into the cache. Returns path, or None on failure."""
    owner, name = repo.split("/")[-2:]
    name = name.removesuffix(".git")
    dest = cache_dir / f"{owner}__{name}.git"

    if dest.exists():
        return dest

    url = repo if repo.startswith("http") else f"https://github.com/{repo}.git"
    args = ["clone", "--bare", "--quiet"]
    if blobless:
        args += ["--filter=blob:none"]
    args += [url, str(dest)]

    try:
        run_git(args)
    except RuntimeError as e:
        print(f"  ! clone failed: {repo}: {e}", file=sys.stderr)
        return None
    return dest


def read_log(repo_path, numstat=False):
    """Parse `git log` into a list of dicts. Merges excluded -- they're
    bookkeeping events, not work sessions, and their timestamps are noise."""
    args = [
        "log",
        "--all",
        "--no-merges",
        f"--format={REC_SEP}{LOG_FORMAT}",
    ]
    if numstat:
        args.append("--numstat")

    raw = run_git(args, cwd=repo_path)
    rows = []

    for rec in raw.split(REC_SEP):
        rec = rec.strip("\n")
        if not rec:
            continue
        head, _, tail = rec.partition("\n")
        parts = head.split(FIELD_SEP)
        if len(parts) != 8:
            continue
        sha, an, ae, at, ai, ct, parents, subject = parts

        row = {
            "sha": sha,
            "author_name": an,
            "author_email": ae.lower().strip(),
            "author_ts": int(at),
            "author_iso": ai,          # keeps the committer's real UTC offset
            "committer_ts": int(ct),
            "n_parents": len(parents.split()) if parents.strip() else 0,
            "subject": subject,
            "msg_len": len(subject),
        }

        if numstat:
            added = deleted = files = 0
            for line in tail.splitlines():
                m = re.match(r"^(\d+|-)\t(\d+|-)\t", line)
                if not m:
                    continue
                files += 1
                if m.group(1) != "-":
                    added += int(m.group(1))
                if m.group(2) != "-":
                    deleted += int(m.group(2))
            row.update(n_files=files, added=added, deleted=deleted)

        rows.append(row)

    return rows


# ----------------------------------------------------------------------------
# filtering
# ----------------------------------------------------------------------------

BOT_NAME_RE = re.compile(
    r"(\[bot\]|\bbot\b|dependabot|renovate|greenkeeper|snyk|imgbot|"
    r"allcontributors|semantic-release|github-actions|codecov|mergify|"
    r"pre-commit-ci|weblate|crowdin|transifex)",
    re.I,
)
BOT_EMAIL_RE = re.compile(
    r"(noreply@github\.com$|@users\.noreply\.|bot@|@bots?\.|actions@github)", re.I
)


def is_bot(name, email):
    if BOT_NAME_RE.search(name or ""):
        return True
    if BOT_EMAIL_RE.search(email or "") and "users.noreply" not in (email or ""):
        return True
    return False


def squash_fraction(rows):
    """Fraction of commits whose author and committer timestamps differ by more
    than a minute. High values mean rebase/squash-merge workflows, which
    overwrite the timing structure we're trying to model."""
    if not rows:
        return 1.0
    n = sum(1 for r in rows if abs(r["committer_ts"] - r["author_ts"]) > 60)
    return n / len(rows)


def gh_noreply_collision(rows):
    """Detect repos where most commits come through the GitHub web editor
    (all sharing noreply addresses) -- these have artificial timing."""
    if not rows:
        return 0.0
    n = sum(1 for r in rows if "users.noreply.github.com" in r["author_email"])
    return n / len(rows)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True,
                    help="text file, one 'owner/name' or URL per line; # comments ok")
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--cache", default="cache", help="clone cache directory")
    ap.add_argument("--numstat", action="store_true",
                    help="also collect lines added/deleted (forces FULL clones -- slow)")
    ap.add_argument("--min-commits", type=int, default=200,
                    help="minimum commits per author to keep them (default 200)")
    ap.add_argument("--max-squash-frac", type=float, default=0.5,
                    help="drop repos where more than this fraction of commits "
                         "are rebased/squashed (default 0.5)")
    args = ap.parse_args()

    out = Path(args.out)
    cache = Path(args.cache)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    repos = []
    for line in Path(args.repos).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            repos.append(line)

    all_commits = []
    repo_meta = {}

    for i, repo in enumerate(repos, 1):
        print(f"[{i}/{len(repos)}] {repo}")
        path = clone(repo, cache, blobless=not args.numstat)
        if path is None:
            repo_meta[repo] = {"status": "clone_failed"}
            continue

        try:
            rows = read_log(path, numstat=args.numstat)
        except RuntimeError as e:
            print(f"  ! log failed: {e}", file=sys.stderr)
            repo_meta[repo] = {"status": "log_failed"}
            continue

        sq = squash_fraction(rows)
        nr = gh_noreply_collision(rows)
        meta = {
            "status": "ok",
            "n_commits_raw": len(rows),
            "squash_fraction": round(sq, 3),
            "noreply_fraction": round(nr, 3),
        }

        if sq > args.max_squash_frac:
            meta["status"] = "dropped_squash_workflow"
            repo_meta[repo] = meta
            print(f"  - dropped: {sq:.0%} of commits rebased/squashed")
            continue

        kept = 0
        for r in rows:
            if is_bot(r["author_name"], r["author_email"]):
                continue
            r["repo"] = repo
            all_commits.append(r)
            kept += 1

        meta["n_commits_kept"] = kept
        repo_meta[repo] = meta
        print(f"  + {kept} human commits (squash {sq:.0%})")

    if not all_commits:
        print("No commits collected. Check your repo list.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(all_commits)

    # Author identity: email is the stable key, but people use several. Keep it
    # simple and honest -- one identity per email, and note the collapse rate.
    df["author_id"] = df["author_email"]

    # UTC offset, in hours, straight from the commit. This is the author's local
    # timezone at commit time -- the single most useful field for circadian work.
    df["utc_offset_h"] = (
        df["author_iso"].str.extract(r"([+-]\d{2})(\d{2})$")[0].astype(float)
    )
    df["local_ts"] = df["author_ts"] + (df["utc_offset_h"].fillna(0) * 3600)

    dt = pd.to_datetime(df["local_ts"], unit="s")
    df["hour"] = dt.dt.hour + dt.dt.minute / 60
    df["weekday"] = dt.dt.weekday
    df["date"] = dt.dt.date

    # Author-level filtering
    counts = df.groupby("author_id").size()
    keep_ids = counts[counts >= args.min_commits].index
    authors = (
        df.groupby("author_id")
        .agg(
            n_commits=("sha", "size"),
            n_repos=("repo", "nunique"),
            first_ts=("author_ts", "min"),
            last_ts=("author_ts", "max"),
            name=("author_name", lambda s: Counter(s).most_common(1)[0][0]),
        )
        .reset_index()
    )
    authors["span_days"] = (authors["last_ts"] - authors["first_ts"]) / 86400
    authors["kept"] = authors["author_id"].isin(keep_ids)

    df = df[df["author_id"].isin(keep_ids)].copy()
    df = df.sort_values(["author_id", "author_ts"]).reset_index(drop=True)

    # Inter-commit gaps, per author, in seconds. The core modelling target.
    df["gap_s"] = df.groupby("author_id")["author_ts"].diff()

    df.to_parquet(out / "commits.parquet", index=False)
    authors.to_parquet(out / "authors.parquet", index=False)
    (out / "repos.json").write_text(json.dumps(repo_meta, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"repos processed : {len(repos)}")
    print(f"repos kept      : {sum(1 for m in repo_meta.values() if m['status']=='ok')}")
    print(f"authors kept    : {authors['kept'].sum()} / {len(authors)}")
    print(f"commits kept    : {len(df)}")
    print(f"median gap      : {df['gap_s'].median()/60:.1f} min")
    print(f"written to      : {out.resolve()}")


if __name__ == "__main__":
    main()
