#!/usr/bin/env python3
"""One entry point for the plotting tools.

    python plotting/plot.py <figure> --config <config.json> [options]
    python plotting/plot.py <figure> --run-dir <glob dir>   [options]
    python plotting/plot.py <figure> --help

    figure            reads                  tool
    eval-success      eval_success.csv       plot_eval_success.py
    rollout-success   rollout_success.csv    plot_rollout_success.py
    positions         segment_pose.csv       plot_segment_positions.py
    sequence          eval_per_trial.csv     plot_sequence_eval.py
    domains           eval_per_trial.csv     plot_eval_domains.py

Every figure takes the same source and output options: `--config` (several
groups of runs) or `--run-dir` (one run), `--out-dir` and `--name`; the rest
are the figure's own (`--help`). Each tool can also be run directly.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIGURES = {
    "eval-success": ("plot_eval_success", "eval success-rate curves across runs"),
    "rollout-success": ("plot_rollout_success", "rollout success rate during training"),
    "positions": ("plot_segment_positions", "object position distribution"),
    "sequence": ("plot_sequence_eval", "sequential eval: success by position and by task"),
    "domains": ("plot_eval_domains", "success per evaluation domain"),
}


def usage() -> str:
    rows = "\n".join(f"  {name:<16s} {what}" for name, (_, what) in FIGURES.items())
    return (f"usage: plot.py <figure> [--config JSON | --run-dir DIR] "
            f"[--out-dir DIR] [--name NAME] [figure options]\n\nfigures:\n{rows}\n\n"
            f"`plot.py <figure> --help` lists a figure's own options.")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "list"):
        print(usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name not in FIGURES:
        print(f"unknown figure {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(FIGURES[name][0])
    return int(module.main(rest) or 0)


if __name__ == "__main__":
    sys.exit(main())
