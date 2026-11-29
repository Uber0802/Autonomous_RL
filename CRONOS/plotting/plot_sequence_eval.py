"""Sequential-eval success by task position and by task, as bars, from
`eval_per_trial.csv`.

A sequential eval round runs every task of a scene in a row without resetting,
so each task is met at position 1..n across the round's orders. Two questions:
does the success rate depend on where in the sequence a task sits, and how
often does each task succeed whatever its position?

    python plotting/plot_sequence_eval.py --run-dir <EVAL_OUT_DIR>/wandb/run-*/glob
    python plotting/plot_sequence_eval.py --config plotting/configs/plot_sequence_example.json

By position (x = `Task 1` … `Task n`, the position in the sequence; one bar per
group), one set per metric and round kind (`seen` = the orders training ran,
`unseen` = the others; recorded as `training` / `random`). `--cluster-by group`
draws the per-domain figures as `…_by_group.png` instead, with the groups on
the x axis and one bar per position; `both` writes both layouts:

    <name>_seq_position_<metric>_<kind>_in_domain.png       pooled over tasks,
    <name>_seq_position_<metric>_<kind>_out_of_domain.png   one per domain
    <name>_seq_position_<metric>_<kind>_per_task/…_<task>.png
                                                    one per task, both domains
    <name>_seq_position.csv                         every plotted number + n_trials

By task (x = task, positions pooled):

    <name>_seq_task_<metric>_<kind>.png                   both domains
    <name>_seq_task_<metric>_<kind>_per_scene/…_<scene>.png
    <name>_seq_task.csv                             pooled rows under scene = __all__

Where a figure holds both domains they share a bar: out-of-domain solid,
in-domain hatched over it. Bars are the mean over a group's series (seeds).

Metrics (`--metric`, config `metric`; default `success success_chained`):

    success           each task judged on its own
    success_chained   cumulative AND along the round: position k succeeds only
                      if positions 1..k all did
    grasp, obj_grasped  latched within the task slot

`--seq-kind` (config `seq_kind`): `each` (default) gives seen and unseen rounds
their own figures, `pooled` averages them, and `seen` / `unseen` keeps one.

The pooled figures average trials, not task means. When shards of one series
hold the same trial, its value is the mean over those shards. In `--config`
mode a run without a usable `eval_per_trial.csv` is warned about and skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_common import (CURVE_BOX_ASPECT, Group, NoData,  # noqa: E402
                         PlotConfig, TICK_LABEL_PT, _shades, add_output_args,
                         apply_output_args, bar_axes, bar_legend,
                         load_plot_config, metric_axis_label, out_variant,
                         read_table, save_figure, unique_slugs, warn)
from plot_common import group_colors as config_group_colors  # noqa: E402

_METRICS = ("success", "success_chained", "grasp", "obj_grasped")
_SEQ_KINDS = ("training", "random")
# `--seq-kind pooled`: every round kind in one figure set, the pre-split
# behaviour. Also the label those pooled rows carry.
POOLED = "pooled"
# What a round kind is called in figures and filenames. `eval_per_trial.csv`
# (and this tool's own CSV) keep the recorded `training` / `random`; the
# figures say what those mean — the orders training saw, and orders it did not.
SEQ_LABEL = {"training": "seen", "random": "unseen", POOLED: "all"}
SEQ_LEGEND = {"training": "seen sequence", "random": "unseen sequence",
              POOLED: "all sequences"}
# Accepted spellings of a round kind on the command line / in the config.
SEQ_ALIASES = {"seen": "training", "unseen": "random", "all": POOLED}
_DOMAINS = ("in_domain", "out_of_domain")
_DOMAIN_LABEL = {"in_domain": "in-domain", "out_of_domain": "out-of-domain"}
_DEFAULT_METRICS = ("success", "success_chained")
# One trial. `pass_label` matters: in the serial schedule every scene reuses env
# indices 0..n-1 in its own pass. `task` / `seq_kind` keep shards of different
# plans from being averaged into one trial.
_TRIAL_KEY = ["eval_kind", "pass_label", "seq_idx", "task_idx", "env_idx",
              "task", "seq_kind"]
_ROUND_KEY = ["eval_kind", "pass_label", "seq_idx", "env_idx"]
ALL_TASKS = "__all__"
ALL_SCENES = "__all__"

SEQ_LEGEND_PT = 15
BAR_FIGSIZE = (6.4, 4.8)
BAR_YLIM = (0.0, 1.02)
BAR_EDGE_WIDTH = 1.8
IN_DOMAIN_HATCH = "///"
# Task names are whole phrases, so the per-task figures lean their tick labels.
TASK_TICK_PT = TICK_LABEL_PT - 3   # 16 two-line task ticks on one axis
# The task family is one figure: plain success, every round kind pooled.
TASK_METRIC = "success"
# A task axis carries 16 of those ticks, each two lines wide: the panel is
# widened and flattened for them, where the position axis (4 ticks) is not.
TASK_FIGSIZE = (13.0, 4.8)
TASK_BOX_ASPECT = 0.30
# One scene's tasks (4 with a 2x2 scene), legend beside the box.
SCENE_FIGSIZE = (9.5, 4.8)
SCENE_BOX_ASPECT = 0.6
TASK_X_ROTATE = 35.0        # the many-task figures: one leaning line per task


def _task_parts(task: str):
    t = str(task).strip()
    if t.lower().startswith("put "):
        t = t[4:]
    obj, sep, recep = t.partition(" on ")
    return (obj, recep) if sep else (t, "")


def task_tick_line(task: str) -> str:
    """`put X on Y` -> "X → Y" on one line, for a figure of many tasks, where
    the ticks lean (`TASK_X_ROTATE`)."""
    obj, recep = _task_parts(task)
    return f"{obj} \u2192 {recep.replace('_', ' ')}" if recep else obj


def hatch_color(color, factor: float = 0.55):
    """A darker shade of `color` for the in-domain hatch, so it stays visible
    where it crosses the same group's solid out-of-domain bar."""
    from matplotlib.colors import to_rgb
    return tuple(c * factor for c in to_rgb(color))


def load_trials(run_dir: Path, *, required: bool) -> pd.DataFrame:
    """One run's `eval_per_trial.csv`. A file without `eval_kind` / `seq_kind`
    columns gets the domain from `prefix` and the round kind `unknown`."""
    path = Path(run_dir) / "eval_per_trial.csv"
    if required and not path.exists():
        raise FileNotFoundError(
            f"{path} not found. It is written by the standalone eval "
            f"(eval_only.py / main.py --eval-sequential), not by training.")
    df = read_table(path, what="eval_per_trial.csv",
                    required_cols=("seq_idx", "task_idx", "task", "env_idx"))
    if "eval_kind" not in df.columns:
        if "prefix" not in df.columns:
            raise NoData(f"{path}: neither `eval_kind` nor `prefix` — cannot "
                         f"tell in-domain from out-of-domain")
        df["eval_kind"] = np.where(
            df["prefix"].astype(str).str.startswith("out_of_domain"),
            "out_of_domain", "in_domain")
    if "seq_kind" not in df.columns:
        df["seq_kind"] = "unknown"
    # `group` in this file is the SCENE (the YAML group an env belongs to);
    # `group` in a plot config is an experiment series. Only one of the two may
    # travel under that name inside this tool, so the scene is renamed here and
    # `group` means the config's group everywhere below.
    if "group" not in df.columns:
        df["group"] = ""
    df["scene"] = (df["group"].fillna("").astype(str)
                   .replace("", "unknown"))
    if "pass_label" not in df.columns:
        df["pass_label"] = ""
    df["pass_label"] = df["pass_label"].fillna("").astype(str)
    for col in _METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "success_chained" not in df.columns and "success" in df.columns:
        df["success_chained"] = chain_success(df)
    return df


def chain_success(df: pd.DataFrame) -> pd.Series:
    """Cumulative AND of `success` along `task_idx` within one round of one env
    (the live eval's `chain *= success`): once a task fails, every later task of
    that round counts as failed.

    A missing `success` is "not measured", never a failure: it is NaN itself,
    and so is every later task of the round — unless an earlier task already
    failed, in which case they are a known 0.
    """
    d = df.sort_values("task_idx", kind="stable")
    keys = [d[k] for k in _ROUND_KEY]
    s = d["success"]
    prod = s.fillna(1.0).groupby(keys, sort=False, dropna=False).cumprod()
    unknown = (s.isna().astype(int)
                .groupby(keys, sort=False, dropna=False).cummax().astype(bool))
    chained = prod.where(~unknown | (prod == 0.0))
    return chained.reindex(df.index)


def load_series(chain, *, label: str, required: bool) -> pd.DataFrame:
    """A series = one run, or several shards of one eval stitched together.

    A trial that several shards hold is the mean of their values (per metric,
    over the shards that have it); a trial only one shard holds keeps its value.
    Each chained value is taken from its own shard's round before averaging, so
    the mean of `success_chained` is still "cleared every task up to here".
    """
    frames = []
    for run_dir in chain:
        try:
            frames.append(load_trials(Path(run_dir), required=required))
        except NoData as e:
            if required:
                raise SystemExit(str(e))
            warn(f"group '{label}': {e}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if not df.duplicated(subset=_TRIAL_KEY).any():
        return df
    metrics = [m for m in _METRICS if m in df.columns]
    overlap = df.duplicated(subset=_TRIAL_KEY, keep=False)
    # mean() skips NaN only: a 0 (failed) counts, a missing value does not.
    # `scene` is a property of the trial, not a measurement: the shards agree on
    # it (it follows env_idx within a pass), so the first one's is kept.
    merged = (df.groupby(_TRIAL_KEY, as_index=False, sort=False, dropna=False)
                .agg({**{m: "mean" for m in metrics}, "scene": "first"}))
    n_overlap = int(df[overlap].drop_duplicates(subset=_TRIAL_KEY).shape[0])
    print(f"[series] group '{label}': {n_overlap} trials held by more than one "
          f"run ({int(overlap.sum())} rows) — averaged", file=sys.stderr)
    return merged


_KEY = ["seq_kind", "eval_kind", "task", "position"]
_TASK_KEY = ["seq_kind", "eval_kind", "scene", "task"]


def position_rates(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-series rates: (seq_kind, eval_kind, task, position) -> mean, plus
    the pooled all-task row under `task = ALL_TASKS`."""
    d = df.dropna(subset=[metric]).assign(position=lambda x: x["task_idx"] + 1)
    per_task = (d.groupby(_KEY)[metric]
                 .agg(rate="mean", n_trials="size").reset_index())
    pooled = (d.groupby(["seq_kind", "eval_kind", "position"])[metric]
               .agg(rate="mean", n_trials="size").reset_index()
               .assign(task=ALL_TASKS))
    return pd.concat([pooled, per_task], ignore_index=True)


def task_rates(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-series rates with the position pooled away:
    (seq_kind, eval_kind, scene, task) -> mean, plus the all-scene row under
    `scene = ALL_SCENES`.

    Every trial of the task counts once, whatever slot it sat in, so the
    all-scene row is the rate over that series' trials — not the mean of the
    per-scene rates, which would give a 4-env scene the weight of a 16-env one.
    """
    d = df.dropna(subset=[metric])
    per_scene = (d.groupby(_TASK_KEY)[metric]
                  .agg(rate="mean", n_trials="size").reset_index())
    pooled = (d.groupby(["seq_kind", "eval_kind", "task"])[metric]
               .agg(rate="mean", n_trials="size").reset_index()
               .assign(scene=ALL_SCENES))
    return pd.concat([pooled, per_scene], ignore_index=True)


def load_groups(cfg: PlotConfig, *, seq_kind: str, required: bool) -> dict:
    """Every group's trials: label -> [(chain, df), ...], one entry per series.

    Read once and handed to each `collect` call, so the two figure series are
    built from the same rows rather than from two reads of the same files.

    `seq_kind` selects the rounds: one of `_SEQ_KINDS` keeps only those rounds,
    `POOLED` pools every kind into one set of figures, and `each` (the default)
    keeps them apart, so a round kind is never averaged with another.
    """
    series = {g.label: [] for g in cfg.groups}
    for group in cfg.groups:
        for chain in group.chains:
            df = load_series(chain, label=group.label, required=required)
            if df.empty:
                continue
            if seq_kind == POOLED:
                df = df.assign(seq_kind=POOLED)
            elif seq_kind != "each":
                kept = df[df["seq_kind"] == seq_kind]
                if kept.empty:
                    warn(f"group '{group.label}': {chain[-1]} has no "
                         f"seq_kind={seq_kind!r} rows (present: "
                         f"{sorted(df['seq_kind'].unique())})")
                    continue
                df = kept
            series[group.label].append((chain, df))
    return series


def collect(cfg: PlotConfig, series: dict, *, metrics, rates_fn, key,
            pooled) -> pd.DataFrame:
    """Every group's rates, aggregated over its series, for every metric.

    Columns: metric, group, `key`, mean, n_series, n_trials. A key with no
    trial in any series has no row at all — "no data" is never written as a 0.

    `rates_fn` is what a series' rows are reduced to (`position_rates` or
    `task_rates`) and `key` its keys; `pooled` names the (column, value) those
    rates carry their pooled row under, which is what the per-group line counts
    trials over.
    """
    pooled_col, pooled_val = pooled
    rows = []
    for metric in metrics:
        for group in cfg.groups:
            agg = aggregate_group(group.label, series[group.label], metric,
                                  rates_fn=rates_fn, key=key)
            if agg is None:
                continue
            rows.append(agg.assign(metric=metric, group=group.label))
            print(f"[group] {metric:<16s} {group.label:<34s} "
                  f"{int(agg['series_total'].iloc[0])} series, "
                  f"{int(agg.loc[agg[pooled_col] == pooled_val, 'n_trials'].sum())} trials",
                  file=sys.stderr)
    if not rows:
        raise SystemExit(
            "[seq] no group produced any rows — nothing to plot.\n"
            "  The [warn] lines above name the groups. Each `runs` entry must be a\n"
            "  standalone eval's glob/ dir holding eval_per_trial.csv (training\n"
            "  runs have none), and --seq-kind / --metric must exist in it.")
    cols = ["metric", "group", *key, "mean", "n_series", "n_trials"]
    return pd.concat(rows, ignore_index=True)[cols]


def aggregate_group(label: str, series, metric: str, *, rates_fn, key):
    """One group's per-`key` mean, or None when no series has a value for
    `metric`.

    Each bar is the mean over the series that ran it; a series that did not
    contributes nothing (not a 0), and a series whose trials all failed
    contributes its 0.
    """
    per_series = []
    for chain, df in series:
        if metric not in df.columns:
            warn(f"group '{label}': {chain[-1]} has no {metric!r} column")
            continue
        rates = rates_fn(df, metric)
        if rates.empty:
            warn(f"group '{label}': {chain[-1]} has no non-empty {metric!r} value")
            continue
        per_series.append(rates)
    if not per_series:
        warn(f"group '{label}' produced no {metric!r} rows")
        return None
    stacked = pd.concat([s.assign(series=i) for i, s in enumerate(per_series)])
    agg = (stacked.groupby(key)
                      .agg(mean=("rate", "mean"),
                           n_series=("series", "nunique"),
                           n_trials=("n_trials", "sum"))
                      .reset_index())
    return agg.assign(series_total=len(per_series))


def position_tick(v) -> str:
    """Position k of a round is the k-th task the policy is given."""
    return f"Task {int(v)}"


def render_bars(table: pd.DataFrame, color_of: dict, out_path: Path, *,
                metric: str, x_col: str = "position",
                x_label=None, x_rotate: float = 0.0,
                x_tick_fmt=position_tick, x_tick_pt: float = TICK_LABEL_PT,
                figsize=BAR_FIGSIZE, box_aspect: float = CURVE_BOX_ASPECT,
                legend_outside: bool = False):
    """One bar chart: x = `x_col` (the position in the round, or the task), one
    bar per group at each of its values.

    Both domains of `table` go in the same bar (out-of-domain solid, in-domain
    hatched on top); a one-domain `table` draws solid bars, since nothing has
    to be told apart inside the bar.

    `table` must hold at most one row per (group, eval_kind, x) — the caller
    picks the task, or the scene, the figure is about.

    `color_of` maps every group to its colour (so a group keeps its hue across
    figures); a group with no row in `table` gets no bar slot and no legend
    entry. Returns None, writing nothing, when `table` is empty.
    """
    present = set(table.dropna(subset=["mean"])["group"])
    groups = [g for g in color_of if g in present]
    if not groups:
        return None
    table = table[table["group"].isin(groups)]
    colors = [color_of[g] for g in groups]
    domains = [d for d in _DOMAINS if d in set(table["eval_kind"])]
    xvals = sorted(table[x_col].unique())
    n_bars = len(groups)
    width = 0.8 / max(1, n_bars)
    fig, ax = plt.subplots(figsize=figsize)
    x0 = np.arange(len(xvals), dtype=float)

    for gi, (group, color) in enumerate(zip(groups, colors)):
        for domain in domains:
            sub = (table[(table["group"] == group) & (table["eval_kind"] == domain)]
                   .set_index(x_col).reindex(xvals))
            offset = (gi - (n_bars - 1) / 2) * width
            # The hatch only has to tell the two domains apart where they
            # share a bar; a one-domain figure draws its bars solid.
            hatched = domain == "in_domain" and len(domains) > 1
            # An x this (group, domain) never ran gets no bar rather
            # than a zero-height one, which would read as "always failed".
            ran = sub["mean"].notna().to_numpy()
            if not ran.any():
                continue
            xs = (x0 + offset)[ran]
            ys = sub["mean"].to_numpy(dtype=float)[ran]
            if hatched:
                ax.bar(xs, ys, width=width * 0.92, facecolor="none",
                       edgecolor=hatch_color(color), hatch=IN_DOMAIN_HATCH,
                       linewidth=BAR_EDGE_WIDTH, zorder=3)
            else:
                ax.bar(xs, ys, width=width * 0.92, color=color, linewidth=0,
                       zorder=2)
            # A measured 0 is a flat bar the axis hides; mark it so it reads
            # as "always failed", distinct from an absent bar (not run).
            zero = ys == 0.0
            if zero.any():
                ax.plot(xs[zero], ys[zero], linestyle="none", marker="_",
                        markersize=max(4.0, 260 * width * 0.92 / len(xvals)),
                        markeredgewidth=2.4, zorder=5, clip_on=False,
                        color=hatch_color(color) if hatched else color)

    ax.set_xticks(x0, [x_tick_fmt(v) for v in xvals])
    if x_rotate:
        # Task names are sentences ("put carrot on plate"): upright they
        # overlap, so they lean and end under their own tick.
        plt.setp(ax.get_xticklabels(), rotation=x_rotate, ha="right",
                 rotation_mode="anchor")
    bar_axes(ax, y_label=metric_axis_label(metric), x_label=x_label, tick_pt=x_tick_pt)
    ax.set_box_aspect(box_aspect)

    # Two keys: colour = group (omitted for a single group, where it would label
    # the only hue), fill = domain (omitted on a one-domain figure — unless
    # nothing else would be in the legend).
    from matplotlib.patches import Patch
    group_handles = ([Patch(facecolor=c, edgecolor=c, label=g)
                      for g, c in zip(groups, colors)] if len(groups) > 1 else [])
    domain_handles = [Patch(facecolor="none", edgecolor="0.3", hatch=IN_DOMAIN_HATCH,
                            linewidth=BAR_EDGE_WIDTH, label=_DOMAIN_LABEL[d])
                      if d == "in_domain" else
                      Patch(facecolor="0.55", linewidth=0, label=_DOMAIN_LABEL[d])
                      for d in domains]
    handles = group_handles + (domain_handles
                               if len(domains) > 1 or not group_handles else [])
    bar_legend(ax, handles, outside=legend_outside)
    return save_figure(fig, out_path)


def render_positions_by_group(table: pd.DataFrame, hue_of: dict, out_path: Path, *,
                              metric: str, figsize=BAR_FIGSIZE):
    """The by-position numbers of ONE domain with the groups on the x axis:
    each group is a cluster of bars, one per position, light to dark in the
    group's hue — how one setting's success falls along the sequence. Every
    group uses the same light-to-dark steps, which the grey legend names."""
    present = set(table.dropna(subset=["mean"])["group"])
    groups = [g for g in hue_of if g in present]
    positions = sorted(table["position"].unique())
    if not groups or not positions:
        return None
    width = 0.8 / len(positions)
    fig, ax = plt.subplots(figsize=figsize)
    x0 = np.arange(len(groups), dtype=float)
    for gi, group in enumerate(groups):
        sub = table[table["group"] == group].set_index("position").reindex(positions)
        shades = _shades(hue_of[group], len(positions))
        for pi, pos in enumerate(positions):
            y = sub["mean"].iloc[pi]
            if not np.isfinite(y):
                continue
            x = x0[gi] + (pi - (len(positions) - 1) / 2) * width
            ax.bar(x, y, width=width * 0.92, color=shades[pi], linewidth=0, zorder=2)
            if y == 0.0:        # a measured 0, marked as in `render_bars`
                ax.plot([x], [0.0], linestyle="none", marker="_",
                        markersize=max(4.0, 260 * width * 0.92 / len(groups)),
                        markeredgewidth=2.4, zorder=5, clip_on=False, color=shades[pi])
    ax.set_xticks(x0, groups)
    if max(len(str(g)) for g in groups) * len(groups) > 48:
        plt.setp(ax.get_xticklabels(), rotation=TASK_X_ROTATE, ha="right",
                 rotation_mode="anchor")
    bar_axes(ax, y_label=metric_axis_label(metric), tick_pt=TICK_LABEL_PT - 2)
    ax.set_box_aspect(CURVE_BOX_ASPECT)
    from matplotlib.patches import Patch
    greys = _shades("0.45", len(positions))
    bar_legend(ax, [Patch(facecolor=c, linewidth=0, label=position_tick(p))
                    for p, c in zip(positions, greys)])
    return save_figure(fig, out_path)


def group_colors(table: pd.DataFrame, cfg: PlotConfig, *, shade_families: bool = True) -> dict:
    """group -> colour, assigned once over every group with any data, so a
    group keeps its hue in every figure even where another group is skipped.
    Both figure series carry the same groups, so both get the same map."""
    present = set(table["group"])
    return config_group_colors((g for g in cfg.groups if g.label in present),
                               shade_families=shade_families)


def figure_kinds(table: pd.DataFrame) -> list:
    """The round kinds in `table`, in the order their figures are written."""
    kinds = [k for k in (*_SEQ_KINDS, POOLED) if k in set(table["seq_kind"])]
    return kinds + sorted(set(table["seq_kind"]) - set(kinds))   # e.g. 'unknown'


def render_all(table: pd.DataFrame, cfg: PlotConfig, *, metrics,
               per_task: bool, cluster_by: str = "position") -> list:
    """Every figure. Per metric and round kind (`seq_kind`):

        both domains in one bar, pooled     <name>_seq_position_<metric>_<kind>_both.png
        one per domain, pooled over tasks   <name>_seq_position_<metric>_<kind>_<domain>.png
        one per task, both domains in it    <name>_seq_position_<metric>_<kind>_per_task/...

    The pooled figures answer "does this domain lose success with position",
    which is read one domain at a time; the per-task ones carry both domains in
    one bar, so a task's in-domain / out-of-domain gap is read without paging
    between figures.
    """
    color_of = group_colors(table, cfg)
    hue_of = group_colors(table, cfg, shade_families=False)
    tasks = sorted(t for t in table["task"].unique() if t != ALL_TASKS)
    slugs = unique_slugs(tasks)
    kinds = figure_kinds(table)

    written = []
    for metric in metrics:
        for kind in kinds:
            kt = table[(table["metric"] == metric) & (table["seq_kind"] == kind)]
            if kt.empty:
                continue
            tag = SEQ_LABEL.get(kind, kind)
            stem = f"{cfg.name}_seq_position_{metric}_{tag}"
            pooled = kt[kt["task"] == ALL_TASKS]
            # Both domains in one bar: the in-domain / out-of-domain gap is
            # read here, the per-domain panels below without the second set of
            # bars halving the width.
            written.append(render_bars(
                pooled, color_of, cfg.out_dir / f"{stem}_both.png",
                metric=metric))
            for domain in _DOMAINS:
                dt = pooled[pooled["eval_kind"] == domain]
                if dt.empty:
                    continue
                if cluster_by in ("position", "both"):
                    written.append(render_bars(
                        dt, color_of, cfg.out_dir / f"{stem}_{domain}.png",
                        metric=metric))
                if cluster_by in ("group", "both"):
                    written.append(render_positions_by_group(
                        dt, hue_of, cfg.out_dir / f"{stem}_{domain}_by_group.png",
                        metric=metric))
            if per_task:
                task_dir = cfg.out_dir / f"{stem}_per_task" / f"{stem}.png"
                for task in tasks:
                    # The task goes in the legend title: no suptitle, as in the
                    # other tools, but a folder of 16 bar charts must still say
                    # which is which.
                    written.append(render_bars(
                        kt[kt["task"] == task], color_of,
                        out_variant(task_dir, slugs[task]),
                        metric=metric))
    return [w for w in written if w is not None]


# ---------------------------------------------------------------------------
# The checkpoint's own last training eval
# ---------------------------------------------------------------------------


def final_eval_source(run_dir: Path, override=None):
    """(training glob dir, episode) whose eval produced this checkpoint.

    The standalone eval records which checkpoint it loaded; that checkpoint
    sits inside the training run's `glob/`, next to the `eval_success.csv`
    holding the rotation eval of every episode — including its own. A
    checkpoint COPIED somewhere else (a checkpoint bundle) has no such
    neighbour, which is what `final_eval_runs` in the config is for.
    """
    rc = Path(run_dir) / "run_config.json"
    if not rc.exists():
        return None, None
    load = str(json.loads(rc.read_text()).get("vla_load_path") or "").rstrip("/")
    m = re.search(r"episode_(\d+)$", load)
    if not m:
        return None, None
    episode = int(m.group(1))
    home = Path(override) if override else Path(load).parent
    return (home if (home / "eval_success.csv").exists() else None), episode


def final_eval_table(cfg: PlotConfig, *, required: bool) -> pd.DataFrame:
    """Per (group, scene, task, domain): the rate the checkpoint's own last
    training eval measured, averaged over the group's series.

    One row per bar of the `_final_eval_task` figures. Empty when no series
    could be resolved — the caller then writes no figure.
    """
    overrides = cfg.option("final_eval_runs", None, {}) or {}
    rows = []
    for group in cfg.groups:
        over = overrides.get(group.label) or []
        for i, chain in enumerate(group.chains):
            run_dir = Path(chain[-1])
            home, episode = final_eval_source(
                run_dir, over[i] if i < len(over) else None)
            if home is None:
                warn(f"group '{group.label}': {run_dir} — no training "
                     f"eval_success.csv for its checkpoint; set "
                     f"`final_eval_runs` to point at one")
                continue
            df = read_table(home / "eval_success.csv", what="eval_success.csv",
                            required_cols=("episode", "eval_kind", "group",
                                           "task", "success"))
            df = df[df["episode"].astype(int) == episode]
            if df.empty:
                warn(f"group '{group.label}': {home}/eval_success.csv has no "
                     f"episode {episode}")
                continue
            rows.append(df.assign(series=i, label=group.label))
    if not rows:
        if required:
            raise SystemExit("[seq] no series resolved a training eval")
        return pd.DataFrame(columns=["group", "eval_kind", "scene", "task",
                                     "mean", "std", "n_series"])
    df = pd.concat(rows, ignore_index=True)
    per_series = (df.groupby(["label", "eval_kind", "group", "task", "series"],
                             as_index=False)["success"].mean())
    agg = (per_series.groupby(["label", "eval_kind", "group", "task"])
           .agg(mean=("success", "mean"),
                std=("success", lambda v: v.std(ddof=1) if len(v) > 1 else np.nan),
                n_series=("series", "nunique")).reset_index())
    return agg.rename(columns={"label": "group", "group": "scene"})


def render_final_eval(table: pd.DataFrame, cfg: PlotConfig, color_of: dict, *,
                      per_scene: bool) -> list:
    """The `_final_eval_task` figures: x = task, both domains in one bar.

        every scene's tasks      <name>_final_eval_task.png
        one scene each           <name>_final_eval_task_per_scene/...
    """
    if table.empty:
        return []
    written = [render_bars(
        table, color_of, cfg.out_dir / f"{cfg.name}_final_eval_task.png",
        metric="success", x_col="task", x_label=None,
        x_tick_fmt=task_tick_line, x_tick_pt=TASK_TICK_PT,
        x_rotate=TASK_X_ROTATE, legend_outside=True,
        figsize=TASK_FIGSIZE, box_aspect=TASK_BOX_ASPECT)]
    if per_scene:
        scenes = sorted(table["scene"].unique())
        slugs = unique_slugs(scenes)
        scene_dir = (cfg.out_dir / f"{cfg.name}_final_eval_task_per_scene"
                     / f"{cfg.name}_final_eval_task.png")
        for scene in scenes:
            written.append(render_bars(
                table[table["scene"] == scene], color_of,
                out_variant(scene_dir, slugs[scene]), metric="success",
                x_col="task", x_label=None, x_tick_fmt=task_tick_line,
                x_tick_pt=TASK_TICK_PT, x_rotate=TASK_X_ROTATE,
                figsize=SCENE_FIGSIZE, box_aspect=SCENE_BOX_ASPECT,
                legend_outside=True))
    return [w for w in written if w is not None]


def render_task_all(table: pd.DataFrame, cfg: PlotConfig, *,
                    per_scene: bool = True) -> list:
    """The position-free figures — ONE of them, plus a scene breakdown:

        x = task, both domains in one bar   <name>_seq_task.png
        the same, one scene each            <name>_seq_task_per_scene/...

    Which task is hard does not depend on where in the round it was met, so
    this family pools every round kind and shows plain `success` only: the
    seen / unseen split and the chained metric are questions about position,
    and they are answered by the `_seq_position` figures.
    """
    color_of = group_colors(table, cfg)
    scenes = sorted(s for s in table["scene"].unique() if s != ALL_SCENES)
    slugs = unique_slugs(scenes)

    written = []
    for metric in (TASK_METRIC,):
        for kind in ("",):
            kt = table[table["metric"] == metric]
            if kt.empty:
                continue
            stem = f"{cfg.name}_seq_task"
            written.append(render_bars(
                kt[kt["scene"] == ALL_SCENES], color_of,
                cfg.out_dir / f"{stem}.png", metric=metric,
                x_col="task", x_label=None,
                x_tick_fmt=task_tick_line, x_tick_pt=TASK_TICK_PT,
                x_rotate=TASK_X_ROTATE, legend_outside=True,
                figsize=TASK_FIGSIZE, box_aspect=TASK_BOX_ASPECT))
            if per_scene:
                scene_dir = cfg.out_dir / f"{stem}_per_scene" / f"{stem}.png"
                for scene in scenes:
                    # One scene's four tasks, same style as the pooled figure.
                    written.append(render_bars(
                        kt[kt["scene"] == scene], color_of,
                        out_variant(scene_dir, slugs[scene]), metric=metric,
                        x_col="task", x_label=None,
                        x_tick_fmt=task_tick_line, x_tick_pt=TASK_TICK_PT,
                        x_rotate=TASK_X_ROTATE, figsize=SCENE_FIGSIZE,
                        box_aspect=SCENE_BOX_ASPECT, legend_outside=True))
    return [w for w in written if w is not None]


def report(table: pd.DataFrame) -> None:
    """The average figure's numbers on stderr, one line per (group, domain)."""
    avg = table[table["task"] == ALL_TASKS]
    for (metric, kind, group, domain), sub in avg.groupby(
            ["metric", "seq_kind", "group", "eval_kind"], sort=False):
        cells = "  ".join(f"p{int(r.position)}={r.mean:.3f}"
                          for r in sub.sort_values("position").itertuples())
        print(f"[seq] {metric:<16s} {SEQ_LABEL.get(kind, kind):<7s} {group} / "
              f"{_DOMAIN_LABEL.get(domain, domain):<13s} {cells}", file=sys.stderr)


def report_task(table: pd.DataFrame) -> None:
    """The pooled-over-scenes task rates on stderr, one line per
    (group, domain)."""
    avg = table[table["scene"] == ALL_SCENES]
    for (metric, kind, group, domain), sub in avg.groupby(
            ["metric", "seq_kind", "group", "eval_kind"], sort=False):
        cells = "  ".join(f"{r.task}={r.mean:.3f}"
                          for r in sub.sort_values("task").itertuples())
        print(f"[task] {metric:<16s} {SEQ_LABEL.get(kind, kind):<7s} {group} / "
              f"{_DOMAIN_LABEL.get(domain, domain):<13s} {cells}", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(
        "plot_sequence_eval",
        description="Sequence-eval success by task position, and by task "
                    "whatever its position (bars), from eval_per_trial.csv",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="the eval's glob dir, holding eval_per_trial.csv")
    src.add_argument("--config", help="JSON describing several groups of eval runs "
                                      "(see plotting/plot_common.py); one bar colour per group")
    add_output_args(p)
    p.add_argument("--metric", default=None, nargs="+", choices=list(_METRICS),
                   help="one or more; default: success success_chained (each "
                        "task on its own, and failed-once-failed-after)")
    p.add_argument("--seq-kind", default=None,
                   choices=["each", POOLED, *_SEQ_KINDS, *SEQ_ALIASES],
                   help="which rounds to use: 'each' (default) gives the seen "
                        "(training) and unseen (random) orders their own "
                        "figures, 'pooled' puts them in one set, or name one "
                        "kind — 'seen'/'training' or 'unseen'/'random'")
    p.add_argument("--cluster-by", default=None, choices=["position", "group", "both"],
                   help="layout of the per-domain by-position figures: "
                        "'position' (default) puts the positions on the x axis "
                        "with one bar per group; 'group' writes "
                        "<...>_by_group.png instead, with the groups on the x "
                        "axis and one bar per position; 'both' writes both")
    p.add_argument("--no-per-task", dest="per_task", action="store_false",
                   help="write only the average position figure")
    p.add_argument("--no-final-eval", dest="final_eval", action="store_false",
                   help="skip the figures of the checkpoint's own last "
                        "training eval (single-task success, per scene)")
    p.add_argument("--no-per-scene", dest="per_scene", action="store_false",
                   help="write only the pooled task figure, without the "
                        "per-scene breakdown (`group` in eval_per_trial.csv)")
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
    cluster_by = cfg.option("cluster_by", args.cluster_by, "position")
    if cluster_by not in ("position", "group", "both"):
        raise SystemExit(f"cluster_by {cluster_by!r}: expected position, group or both")
    metrics = cfg.option("metric", args.metric, list(_DEFAULT_METRICS))
    if isinstance(metrics, str):
        metrics = [metrics]
    metrics = list(dict.fromkeys(metrics))
    bad = [m for m in metrics if m not in _METRICS]
    if bad or not metrics:
        # `metric` is shared with plot_rollout_success.py, whose columns differ.
        raise SystemExit(f"metric {bad or metrics!r} is not in eval_per_trial.csv; "
                         f"choose from {list(_METRICS)} (pass --metric to "
                         f"override the config)")
    seq_kind = cfg.option("seq_kind", args.seq_kind, "each")
    # 'seen' / 'unseen' are what the figures say; 'all' was the pre-split
    # spelling of 'pooled'.
    seq_kind = SEQ_ALIASES.get(seq_kind, seq_kind)
    if seq_kind not in ("each", POOLED, *_SEQ_KINDS):
        raise SystemExit(f"seq_kind {seq_kind!r} is not one of "
                         f"{['each', POOLED, *_SEQ_KINDS]}")

    # One read of the eval files feeds both figure series: success by position,
    # and success by task with the position pooled away.
    series = load_groups(cfg, seq_kind=seq_kind, required=required)
    table = collect(cfg, series, metrics=metrics, rates_fn=position_rates,
                    key=_KEY, pooled=("task", ALL_TASKS))
    # The task family pools the round kinds: which task is hard is not a
    # question about where in the round it was met.
    task_series = {label: [(chain, df.assign(seq_kind=POOLED))
                           for chain, df in entries]
                   for label, entries in series.items()}
    task_table = collect(cfg, task_series, metrics=[TASK_METRIC],
                         rates_fn=task_rates, key=_TASK_KEY,
                         pooled=("scene", ALL_SCENES))
    print(f"[seq] metrics={metrics}, seq_kind={seq_kind}; bar = mean across "
          f"series", file=sys.stderr)
    report(table)
    report_task(task_table)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    for path, t in ((cfg.out_dir / f"{cfg.name}_seq_position.csv", table),
                    (cfg.out_dir / f"{cfg.name}_seq_task.csv", task_table)):
        t.to_csv(path, index=False)
        print(f"[ok] wrote {path}", file=sys.stderr)
    written = (render_all(table, cfg, metrics=metrics, per_task=args.per_task,
                          cluster_by=cluster_by)
               + render_task_all(task_table, cfg, per_scene=args.per_scene))
    if args.final_eval:
        # The single-task rates the checkpoint was last measured at in
        # training: the same tasks, evaluated one at a time rather than in a
        # sequence, so the sequence cost is read against them.
        final = final_eval_table(cfg, required=required)
        if not final.empty:
            path = cfg.out_dir / f"{cfg.name}_final_eval_task.csv"
            final.to_csv(path, index=False)
            print(f"[ok] wrote {path}", file=sys.stderr)
            written += render_final_eval(final, cfg, group_colors(table, cfg),
                                         per_scene=True)
    for path in written:
        print(f"[ok] wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
