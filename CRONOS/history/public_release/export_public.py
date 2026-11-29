#!/usr/bin/env python3
"""Write the public tree of this branch to a directory, and check it.

    python history/public_release/export_public.py <out_dir>              # from HEAD
    python history/public_release/export_public.py <out_dir> --rev <rev>
    python history/public_release/export_public.py <out_dir> --worktree   # tracked files as they are on disk

The public tree is every tracked file except the paths in `internal_paths.txt`,
plus `.gitignore` (= `public.gitignore`) and a README whose first heading is
replaced by `README_header.md`. `<out_dir>` must be empty or absent.

Checks, all of which must pass (exit status 1 otherwise):
  - no internal path is present;
  - no machine path or internal name in CRONOS/, the README and the policy
    adapters (the vendored upstream code is not scanned);
  - no reference to an internal-only path from a public file;
  - every Python file parses; README links and anchors resolve.
"""

from __future__ import annotations

import argparse
import ast
import warnings
import io
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Files the public repository already holds (the project page), which the
# README may link to although this branch does not track them.
PUBLIC_REPO_FILES = {"Teaser.png"}
# Where our own text lives; upstream code under the other directories is not scanned.
SCAN_ROOTS = ("README.md", ".gitignore", "CRONOS", "SimplerEnv/simpler_env/policies")
TEXT_SUFFIXES = {".py", ".sh", ".md", ".yaml", ".yml", ".json", ".txt", ".toml", ".cfg", ""}
FORBIDDEN = [
    (r"/mnt/|/home/[A-Za-z0-9_]+/", "machine path"),
    (r"ChengDian|AutoRL_Dian|CRONOS_Reb|Uber0802|Autonomous_RL", "internal name"),
    (r"\bAutoRL\b", "internal code base"),
    (r"\b(reb_[a-z_]+|rebuttal)\b", "rebuttal material"),
    (r"V0\.\d", "pre-release version label"),
]


def git(*args, cwd) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True)


def internal_paths() -> list:
    out = []
    for line in (HERE / "internal_paths.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def is_internal(path: str, rules) -> bool:
    return any(path == r or (r.endswith("/") and path.startswith(r)) for r in rules)


def export(top: Path, out: Path, rev, worktree: bool, rules) -> list:
    if worktree:
        files = [f for f in git("ls-files", "-z", cwd=top).split("\0") if f]
        files = [f for f in files if (top / f).is_file()]
    else:
        files = [f for f in git("ls-tree", "-r", "-z", "--name-only", rev, cwd=top).split("\0") if f]
    public = [f for f in files if not is_internal(f, rules)]
    out.mkdir(parents=True, exist_ok=True)
    if worktree:
        for f in public:
            dst = out / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(top / f, dst)
    else:
        data = subprocess.check_output(["git", "archive", "--format=tar", rev], cwd=top)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            keep = set(public)
            members = [m for m in tar.getmembers() if m.name in keep]
            try:
                tar.extractall(out, members=members, filter="data")
            except TypeError:                     # Python without extraction filters
                tar.extractall(out, members=members)
    (out / ".gitignore").write_text((HERE / "public.gitignore").read_text())
    readme = (out / "README.md").read_text()
    first, _, body = readme.partition("\n")
    if not first.startswith("# "):
        raise SystemExit("README.md does not start with a level-1 heading")
    (out / "README.md").write_text((HERE / "README_header.md").read_text().rstrip("\n") + "\n" + body)
    return public


def scan_files(out: Path):
    for root in SCAN_ROOTS:
        p = out / root
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in TEXT_SUFFIXES and "assets" not in f.parts:
                    yield f


def check(out: Path, rules) -> list:
    problems = []
    for r in rules:
        if r != ".gitignore" and (out / r.rstrip("/")).exists():
            problems.append(f"internal path present: {r}")
    # internal files are named by their file name, internal directories by
    # their path below CRONOS/ (`plotting/figures/`, `doc/...`, `history/...`)
    names = sorted({Path(r).name for r in rules if r.startswith("CRONOS/") and not r.endswith("/")})
    dirs = sorted({r[len("CRONOS/"):] for r in rules if r.startswith("CRONOS/") and r.endswith("/")})
    ref_pat = re.compile("|".join([r"(?<![\w/])(?:" + "|".join(re.escape(d) for d in dirs) + r")[\w.-]"]
                                  + [re.escape(n) for n in names]))
    for f in scan_files(out):
        rel = f.relative_to(out).as_posix()
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for pat, what in FORBIDDEN:
                if re.search(pat, line):
                    problems.append(f"{rel}:{n}: {what}: {line.strip()[:100]}")
            if rel != ".gitignore":
                m = ref_pat.search(line)
                if m:
                    problems.append(f"{rel}:{n}: refers to internal path {m.group(0)!r}")
    warnings.simplefilter("ignore", SyntaxWarning)      # escape sequences in upstream files
    for f in sorted(out.rglob("*.py")):
        try:
            ast.parse(f.read_text())
        except (SyntaxError, UnicodeDecodeError) as e:
            problems.append(f"{f.relative_to(out)}: does not parse: {e}")
    readme = (out / "README.md").read_text()
    heads = {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-")
             for h in re.findall(r"^#+\s+(.*)$", readme, re.M)}
    for a in sorted(set(re.findall(r"\]\(#([^)]+)\)", readme))):
        if a not in heads:
            problems.append(f"README.md: broken anchor #{a}")
    for link in sorted(set(re.findall(r"\]\((?!#|https?:)([^)#]+)", readme))):
        if link not in PUBLIC_REPO_FILES and not (out / link).exists():
            problems.append(f"README.md: broken link {link}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--worktree", action="store_true",
                    help="export the tracked files as they are on disk instead of a revision")
    a = ap.parse_args()
    top = Path(git("rev-parse", "--show-toplevel", cwd=HERE).strip())
    out = Path(a.out_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    rules = internal_paths()
    public = export(top, out, a.rev, a.worktree, rules)
    problems = check(out, rules)
    src = "working tree" if a.worktree else git("rev-parse", "--short", a.rev, cwd=top).strip()
    print(f"[export] {len(public)} files from {src} -> {out}")
    for p in problems:
        print(f"[problem] {p}")
    print(f"[export] {'FAILED: ' + str(len(problems)) + ' problem(s)' if problems else 'all checks passed'}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
