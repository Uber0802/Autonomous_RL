#!/usr/bin/env python3
"""Success rate per evaluation domain, as tables and bars, from `eval_per_trial.csv`.

A standalone eval runs the same rounds on every selected domain: `in_domain`,
`out_of_domain`, and the start-state domains an env adds (`stacked` and `close`
on StackCubeBridge-v1). This tool puts the domains side by side, one row / bar
colour per group of runs.

    python plotting/plot_eval_domains.py --run-dir <EVAL_OUT_DIR>/wandb/run-*/glob
    python plotting/plot_eval_domains.py --config plotting/configs/plot_domains_example.json

In `--config` mode a group is one condition (e.g. one training setting), each
entry of its `runs` is one series (an eval of one checkpoint, or one eval
seed), and an entry that is a list is a set of round shards of one eval. A
series' rate is the mean over its trials; a group's value is the mean ± std
(ddof = 0) of its series' rates.

Outputs, under `<out_dir>/` and prefixed `<name>_`:

    <name>_domains.csv                 metric, group, task, domain, mean, std,
                                       n_series, n_trials (task `__all__` =
                                       pooled over tasks)
    <name>_domains.md                  the same numbers as Markdown tables, in percent
    <name>_domains_<metric>.png        x = domain, one bar per group, pooled over tasks
    <name>_domains_<metric>_per_task/  one figure per task (`--no-per-task` to skip)

Options (CLI, or the config key in brackets):

    --metric [metric]              success (default) | success_chained | grasp | obj_grasped
    --domains [domains]            which domains, in this order (default: all found)
    --domain-label K=V [domain_labels]
                                   display name of a domain, e.g. close=Cluttered

A run without a usable `eval_per_trial.csv` is warned about and skipped in
`--config` mode; `--run-dir` fails directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_common import (CURVE_BOX_ASPECT, Group, PlotConfig,  # noqa: E402
                         add_output_args, apply_output_args, bar_axes,
                         bar_legend, group_colors, load_plot_config,
                         metric_axis_label, save_figure, unique_slugs, warn)
from plot_sequence_eval import _METRICS, load_series  # noqa: E402

ALL_TASKS = "__all__"
# Canonical order; domains outside it follow alphabetically.
DOMAIN_ORDER = ("in_domain", "out_of_domain", "close", "stacked")
DOMAIN_LABEL = {"in_domain": "in-domain", "out_of_domain": "out-of-domain"}
BAR_FIGSIZE = (7.2, 4.8)
COLUMNS = ["metric", "group", "task", "domain", "mean", "std", "n_series", "n_trials"]


def series_rates(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One series' rate per (task, domain), plus the pooled-over-tasks rows.

    Columns: task, domain, rate, n. A trial without a value for `metric` is
    left out, not counted as a failure.
    """
    d = df.dropna(subset=[metric])
    if d.empty:
        return pd.DataFrame(columns=["task", "domain", "rate", "n"])
    per_task = (d.groupby(["task", "eval_kind"], sort=False)[metric]
                 .agg(rate="mean", n="size").reset_index())
    pooled = (d.groupby("eval_kind", sort=False)[metric]
               .agg(rate="mean", n="size").reset_index().assign(task=ALL_TASKS))
    out = pd.concat([per_task, pooled], ignore_index=True)
    return out.rename(columns={"eval_kind": "domain"})[["task", "domain", "rate", "n"]]


def collect(cfg: PlotConfig, metrics, *, required: bool) -> pd.DataFrame:
    """Every group's rates, aggregated over its series, for every metric."""
    rows = []
    for g in cfg.groups:
        frames = []
        for chain in g.chains:
            df = load_series(chain, label=g.label, required=required)
            if df.empty:
                continue
            frames.append(df)
        if not frames:
            warn(f"group '{g.label}': no usable eval_per_trial.csv — skipped")
            continue
        for metric in metrics:
            per_series = [series_rates(df, metric) for df in frames if metric in df.columns]
            per_series = [r for r in per_series if not r.empty]
            if not per_series:
                warn(f"group '{g.label}': no '{metric}' values")
                continue
            both = pd.concat([r.assign(series=i) for i, r in enumerate(per_series)],
                             ignore_index=True)
            agg = (both.groupby(["task", "domain"], sort=False)
                       .agg(mean=("rate", "mean"),
                            std=("rate", lambda v: float(np.std(v.to_numpy(dtype=float)))),
                            n_series=("rate", "size"), n_trials=("n", "sum"))
                       .reset_index())
            rows.append(agg.assign(metric=metric, group=g.label))
            print(f"[domains] '{g.label}' {metric}: {len(per_series)} series, "
                  f"domains {sorted(agg['domain'].unique())}", file=sys.stderr)
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(rows, ignore_index=True)[COLUMNS]


def order_domains(found, wanted=None) -> list:
    """`wanted` (those present, in that order), else every domain found in the
    canonical order."""
    found = set(found)
    if wanted:
        missing = [d for d in wanted if d not in found]
        if missing:
            warn(f"domain(s) {missing} not in the data (have {sorted(found)})")
        return [d for d in wanted if d in found]
    return ([d for d in DOMAIN_ORDER if d in found]
            + sorted(found - set(DOMAIN_ORDER)))


def label_of(domain: str, labels: dict) -> str:
    return labels.get(domain, DOMAIN_LABEL.get(domain, domain))


def _cell(row) -> str:
    if row is None or not np.isfinite(row["mean"]):
        return "—"
    text = f"{row['mean'] * 100:.1f}"
    if row["n_series"] > 1:
        text += f" ± {row['std'] * 100:.1f}"
    return text


def markdown(table: pd.DataFrame, cfg: PlotConfig, domains, labels) -> str:
    """The tables, one per (metric, task), pooled-over-tasks first."""
    groups = [g.label for g in cfg.groups if g.label in set(table["group"])]
    out = [f"# {cfg.name}: rate per evaluation domain", "",
           "Percent. Mean ± std (ddof = 0) over a group's series; a cell without ± "
           "has one series. `—` = not evaluated.", ""]
    for metric in table["metric"].unique():
        m = table[table["metric"] == metric]
        tasks = [ALL_TASKS] + [t for t in m["task"].unique() if t != ALL_TASKS]
        for task in tasks:
            sub = m[m["task"] == task]
            if sub.empty:
                continue
            title = "all tasks" if task == ALL_TASKS else task
            out += [f"## {metric_axis_label(metric)} — {title}", "",
                    "| Group | " + " | ".join(label_of(d, labels) for d in domains) + " |",
                    "|---|" + "---|" * len(domains)]
            key = sub.set_index(["group", "domain"])
            for g in groups:
                cells = [_cell(key.loc[(g, d)] if (g, d) in key.index else None)
                         for d in domains]
                out.append(f"| {g} | " + " | ".join(cells) + " |")
            n = sub[sub["domain"].isin(domains)]
            lo, hi = int(n["n_trials"].min()), int(n["n_trials"].max())
            s_lo, s_hi = int(n["n_series"].min()), int(n["n_series"].max())
            trials = f"{lo}" if lo == hi else f"{lo}–{hi}"
            series = f"{s_lo}" if s_lo == s_hi else f"{s_lo}–{s_hi}"
            out += ["", f"Trials per cell: {trials} ({series} series).", ""]
    return "\n".join(out)


def render_bars(sub: pd.DataFrame, color_of: dict, out_path: Path, *,
                metric: str, domains, labels):
    """x = domain, one bar per group, error bar = std across series."""
    groups = [g for g in color_of if g in set(sub.dropna(subset=["mean"])["group"])]
    if not groups:
        return None
    width = 0.8 / len(groups)
    x0 = np.arange(len(domains), dtype=float)
    fig, ax = plt.subplots(figsize=BAR_FIGSIZE)
    key = sub.set_index(["group", "domain"])
    for gi, g in enumerate(groups):
        rows = [key.loc[(g, d)] if (g, d) in key.index else None for d in domains]
        ran = np.array([r is not None and np.isfinite(r["mean"]) for r in rows])
        if not ran.any():
            continue
        xs = (x0 + (gi - (len(groups) - 1) / 2) * width)[ran]
        ys = np.array([r["mean"] for r, ok in zip(rows, ran) if ok], dtype=float)
        err = np.array([r["std"] if r["n_series"] > 1 else 0.0
                        for r, ok in zip(rows, ran) if ok], dtype=float)
        ax.bar(xs, ys, width=width * 0.92, color=color_of[g], linewidth=0,
               zorder=2, label=g)
        if (err > 0).any():
            ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor="0.2", elinewidth=1.4,
                        capsize=3, zorder=3)
    ax.set_xticks(x0, [label_of(d, labels) for d in domains])
    bar_axes(ax, y_label=metric_axis_label(metric))
    ax.set_box_aspect(CURVE_BOX_ASPECT)
    if len(groups) > 1:
        bar_legend(ax, outside=True)
    return save_figure(fig, out_path)


def render_all(table: pd.DataFrame, cfg: PlotConfig, domains, labels, *, per_task: bool):
    present = set(table["group"])
    color_of = group_colors(g for g in cfg.groups if g.label in present)
    written = []
    for metric in table["metric"].unique():
        m = table[(table["metric"] == metric) & table["domain"].isin(domains)]
        base = cfg.out_dir / f"{cfg.name}_domains_{metric}"
        written.append(render_bars(m[m["task"] == ALL_TASKS], color_of,
                                   base.with_suffix(".png"), metric=metric,
                                   domains=domains, labels=labels))
        if not per_task:
            continue
        tasks = [t for t in m["task"].unique() if t != ALL_TASKS]
        slugs = unique_slugs(tasks)
        for task in tasks:
            written.append(render_bars(
                m[m["task"] == task], color_of,
                Path(f"{base}_per_task") / f"{cfg.name}_domains_{metric}_{slugs[task]}.png",
                metric=metric, domains=domains, labels=labels))
    return [p for p in written if p is not None]


def parse_labels(pairs) -> dict:
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--domain-label expects DOMAIN=LABEL, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(
        "plot_eval_domains",
        description="Success rate per evaluation domain (tables and bars) from "
                    "eval_per_trial.csv",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="the eval's glob dir, holding eval_per_trial.csv")
    src.add_argument("--config", help="JSON describing several groups of eval runs "
                                      "(see plotting/plot_common.py); one row / bar colour per group")
    add_output_args(p)
    p.add_argument("--metric", default=None, nargs="+", choices=list(_METRICS),
                   help="one or more; default: success")
    p.add_argument("--domains", default=None, nargs="+",
                   help="domains to report, in this order (default: every domain found)")
    p.add_argument("--domain-label", default=None, action="append", metavar="DOMAIN=LABEL",
                   help="display name of a domain; repeatable")
    p.add_argument("--no-per-task", dest="per_task", action="store_false",
                   help="write only the pooled-over-tasks figure")
    args = p.parse_args(argv)

    if args.config:
        cfg = load_plot_config(args.config)
        required = False
    else:
        run_dir = Path(args.run_dir)
        cfg = PlotConfig(name="eval", out_dir=run_dir,
                         groups=[Group(label=run_dir.parent.name or "eval",
                                       chains=[[run_dir]])])
        required = True
    apply_output_args(cfg, args)

    metrics = cfg.option("metric", args.metric, ["success"])
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(dict.fromkeys(metrics))
    bad = [m for m in metrics if m not in _METRICS]
    if bad or not metrics:
        raise SystemExit(f"metric {bad or metrics!r} is not in eval_per_trial.csv; "
                         f"choose from {list(_METRICS)}")
    labels = dict(cfg.options.get("domain_labels") or {})
    labels.update(parse_labels(args.domain_label))

    table = collect(cfg, metrics, required=required)
    if table.empty:
        raise SystemExit("no group produced any rate: check the run dirs in the config")
    domains = order_domains(table["domain"].unique(),
                            cfg.option("domains", args.domains))
    if not domains:
        raise SystemExit("none of the requested domains is in the data")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.out_dir / f"{cfg.name}_domains.csv"
    table.to_csv(csv_path, index=False)
    md_path = cfg.out_dir / f"{cfg.name}_domains.md"
    md_path.write_text(markdown(table, cfg, domains, labels) + "\n")
    written = [csv_path, md_path] + render_all(table, cfg, domains, labels,
                                               per_task=args.per_task)
    for path in written:
        print(f"[ok] wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
