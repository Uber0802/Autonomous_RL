"""Rollout success rate per segment, from `rollout_success.csv`.

`rollout_success.csv` has one row per (episode, segment, env), written at every
`task_len` boundary (80 steps by default). Each plotted point is the mean over
one segment's `num_envs` rows; no resampling.

    python plotting/plot_rollout_success.py --run-dir <RUN_OUT_DIR>/wandb/run-*/glob
    python plotting/plot_rollout_success.py --config plotting/configs/plot_runs_example.json

The figures use the shared curve style of `plot_common.py` (size, type, grid,
line width, ±std band, group colours), as the eval success figures do.

`--direction` (default `forward`)
---------------------------------
Under a reset mode with LSR (`LSR`, `HSR+LSR`, `noep+LSR`) segments alternate
between the forward task and a reset goal, and `success` means something
different in each:

    forward         the scheduled task was completed
    backward        the goal is "put X on table", but success is scored on the
                    forward pair, so it is 0
    backward_recep  the target receptacle was swapped: the object reached that
                    receptacle

Averaging them gives a ~50% drop that is only the alternation, so `forward` is
the default; `all` plots each direction as its own series. Modes without LSR log
every row as `forward`.

`--config` mode
---------------
Each group's series (seeds) are aggregated into a mean ± std band; a series may
be a resume chain (see `plot_common.py`). Two kinds of figure are written:

    <name>_rollout_success.png            all groups, one colour each, drawn whole
    <name>_rollout_success_<group>.png    one group, split at its own resets

A per-group figure draws each inter-reset piece on its own and marks each reset
with a dotted rule and a marker, because the rate reached within a stretch and
the trend across stretches are different quantities. `--style` picks how a
piece is drawn: `plain` (the group's colour), `fill` (plus a wash under it) or
`gradient` (coloured by the steps since the last reset). The split is applied
to runs with `episode_len >= 1280` (16+ segments per stretch); shorter runs are
drawn whole, with the reason on stderr. In a resume chain the decision is per
leg, and a change of horizon (a T320 -> T2560 curriculum) is marked with a
solid grey rule. `--no-reset-split` / `--no-per-group` opt out.

Config keys of this tool: `rollout_style`, `rollout_figsize` ([w, h] inches;
default the shared 8 x 6), `rollout_ylim` ({"lower", "upper"}), `rollout_axis`
({"label_fontsize", "tick_fontsize"} in points; default the shared sizes).

A run without a usable `rollout_success.csv` is warned about and skipped; the
tool fails only when no group produced a curve. `--run-dir` / `--csv` fail
directly.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matplotlib.collections import LineCollection  # noqa: E402

from plot_common import (add_output_args, apply_output_args,  # noqa: E402
                         AXIS_LABEL_PT, break_gaps, concat_chain,
                         CURVE_BAND_ALPHA, CURVE_FIGSIZE, CURVE_LINEWIDTH,
                         FLAT_BOX_ASPECT, FLAT_FIGSIZE, group_colors,
                         horizon_changes, HORIZON_RULE,
                         load_plot_config, metric_axis_label,
                         new_curve_figure, NoData, out_variant, piece_colors,
                         piece_labels, plot_group_curve, prepend_origin,
                         read_run_config, read_table, reset_pieces,
                         RESET_SPLIT_MIN_EPISODE_LEN, RESET_SPLIT_MIN_PIECE,
                         sample_step, save_figure, SHORT_HORIZON_COLOR,
                         style_curve_axes, TICK_LABEL_PT, unique_slugs, warn)

# Columns whose empty-string cells mean "this env did not report at this
# boundary" rather than zero. `training/metrics.py` writes "" for those.
_METRIC_COLS = ("success", "consecutive_grasp", "is_src_obj_grasped")


def load_rollout(csv_path: Path, *, required: bool = True) -> pd.DataFrame:
    """Read `rollout_success.csv` and coerce the metric columns to float. Empty
    cells become NaN and are excluded from the means.

    `required=False` (the `--config` path): a missing, empty or incomplete file
    raises `NoData` for the caller to warn about and skip.
    """
    if not required:
        # `episode`/`segment`/`total_steps` are the plot's x axis and the
        # grouping key; without them there is no curve to draw, so they are
        # required rather than back-filled.
        return _coerce_rollout(read_table(
            csv_path, what="rollout_success.csv",
            required_cols=("episode", "segment", "total_steps", "env_idx")))
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. It is written by the training rollout; an "
            f"eval-only run does not produce one."
        )
    return _coerce_rollout(pd.read_csv(csv_path))


def _coerce_rollout(df: pd.DataFrame) -> pd.DataFrame:
    for col in _METRIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "direction" not in df.columns:
        # Pre-LSR CSVs predate the column; everything in them is forward.
        df["direction"] = "forward"
    df["direction"] = df["direction"].fillna("forward")
    if "total_resets" not in df.columns:
        # Predates the column. NaN rather than 0: an unknown reset count must
        # not read as "no reset happened", which would fake one giant piece.
        df["total_resets"] = np.nan
    df["total_resets"] = pd.to_numeric(df["total_resets"], errors="coerce")
    # Monotonic segment counter across episodes, for --x-axis segment. Built
    # from the (episode, segment) pairs actually present so a resumed run whose
    # episode numbering starts mid-way still yields a dense axis.
    keys = df[["episode", "segment"]].drop_duplicates().sort_values(["episode", "segment"])
    keys["seg_index"] = np.arange(1, len(keys) + 1)
    return df.merge(keys, on=["episode", "segment"], how="left")


def segment_means(df: pd.DataFrame, x_key: str, extra_group=()) -> pd.DataFrame:
    """Collapse per-env rows into one row per segment (per group, if asked).

    `n_envs` is carried through so a caller can spot segments where only part of
    the batch reported.
    """
    # `total_resets` joins the key rather than the aggregates: it is constant
    # within a (episode, segment), and the per-group figures split the curve on
    # it, so it has to survive this collapse.
    by = ["episode", "segment", "seg_index", "total_steps", "total_resets",
          *extra_group]
    agg = {c: "mean" for c in _METRIC_COLS if c in df.columns}
    out = df.groupby(by, dropna=False).agg(**{
        **{c: (c, "mean") for c in agg},
        "n_envs": ("env_idx", "count"),
    }).reset_index()
    x = "seg_index" if x_key == "segment" else x_key
    return out.sort_values(x)


def _x_values(frame: pd.DataFrame, x_key: str) -> np.ndarray:
    return frame["seg_index" if x_key == "segment" else x_key].to_numpy()


def _plot_series(ax, frame, x_key, col, label, color, smooth, raw_alpha=0.25):
    """Raw per-segment points plus a rolling mean over `smooth` segments."""
    if col not in frame.columns:
        return
    x, y = _x_values(frame, x_key), frame[col].to_numpy(dtype=float)
    ok = ~np.isnan(y)
    if not ok.any():
        return
    # One step estimate for every line of the panel, so they break at the
    # same holes (missing segments are not joined across).
    step = sample_step(x[ok])
    ax.plot(*break_gaps(x[ok], y[ok], step=step), marker=".", markersize=3,
            linewidth=0.7, alpha=raw_alpha, color=color)
    if smooth > 1 and ok.sum() >= smooth:
        ma = pd.Series(y[ok]).rolling(smooth, min_periods=1).mean().to_numpy()
        ax.plot(*break_gaps(x[ok], ma, step=step), linewidth=2.0, color=color,
                label=f"{label} (MA{smooth})")
    else:
        ax.plot(*break_gaps(x[ok], y[ok], step=step), linewidth=1.4,
                color=color, label=label)


def render(df: pd.DataFrame, out_path: Path, *, direction: str, by: str,
           x_key: str, smooth: int) -> Path:
    if direction != "all":
        sel = df[df["direction"] == direction]
        if sel.empty:
            avail = sorted(df["direction"].unique())
            raise SystemExit(
                f"no rows with direction={direction!r}; present: {avail}. "
                f"Use --direction all to plot every direction as its own series."
            )
        df = sel

    # The wide box of the shared style: several noisy series read along x,
    # with the legend beside the box.
    n_panels = 1 if by == "none" else 2
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(FLAT_FIGSIZE[0], 4.8 * n_panels),
                             squeeze=False)
    ax0 = axes[0][0]

    if direction == "all":
        # One series per direction, so the LSR alternation is explicit.
        cmap = plt.get_cmap("tab10")
        for i, d in enumerate(sorted(df["direction"].unique())):
            frame = segment_means(df[df["direction"] == d], x_key)
            _plot_series(ax0, frame, x_key, "success", f"success [{d}]", cmap(i), smooth)
        ax0.set_title("Per-segment success by direction", fontsize=AXIS_LABEL_PT)
    else:
        frame = segment_means(df, x_key)
        _plot_series(ax0, frame, x_key, "success", "success", "tab:blue", smooth)
        _plot_series(ax0, frame, x_key, "consecutive_grasp", "grasp", "tab:orange", smooth)
        _plot_series(ax0, frame, x_key, "is_src_obj_grasped", "obj_grasped",
                     "tab:green", smooth, raw_alpha=0.12)
        # The success-vs-grasp gap is the placement-collapse diagnostic: a
        # policy that grasps reliably but never places shows a wide gap.
        ax0.set_title(f"Per-segment success / grasp (direction={direction})",
                      fontsize=AXIS_LABEL_PT)

    style_curve_axes(ax0, x_axis=x_key, y_label="Rate",
                     box_aspect=FLAT_BOX_ASPECT, legend_outside=True)

    if by != "none":
        ax1 = axes[1][0]
        if by not in df.columns:
            raise SystemExit(f"--by {by}: column not in the CSV "
                             f"(have: {sorted(df.columns)})")
        cats = sorted(df[by].dropna().unique())
        cmap = plt.get_cmap("tab20" if len(cats) > 10 else "tab10")
        for i, cat in enumerate(cats):
            frame = segment_means(df[df[by] == cat], x_key)
            _plot_series(ax1, frame, x_key, "success", str(cat), cmap(i % cmap.N),
                         smooth, raw_alpha=0.15)
        ax1.set_title(f"Per-segment success by {by}", fontsize=AXIS_LABEL_PT)
        style_curve_axes(ax1, x_axis=x_key, y_label=metric_axis_label("success"),
                         box_aspect=FLAT_BOX_ASPECT, legend_outside=True)
    return save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# --config mode: one main figure over all groups + one figure per group
# ---------------------------------------------------------------------------
#
#   <name>_rollout_success.png            every group, one hue each, drawn whole
#   <name>_rollout_success_<group>.png    one group, split at its own resets


@dataclass
class GroupCurve:
    """One group's aggregated series: mean ± std over its seeds, on `total_steps`."""
    label: str
    x: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    # Cumulative reset count aligned to `x`; NaN where no run recorded one.
    resets: np.ndarray
    n_series: int
    # Shortest `episode_len` among the group's runs, or None if no run said.
    episode_len: Optional[float]
    # `episode_len` of the run that produced each x (min across series), so a
    # T320 -> T2560 curriculum chain is split only on its T2560 leg. `inf` =
    # the run did not say (split on piece length alone); NaN = a gap point.
    horizons: Optional[np.ndarray] = None


def _episode_len(run_dir: Path, frame: pd.DataFrame) -> Optional[float]:
    """The run's `episode_len`, from `run_config.json` or measured from the CSV.

    The measured fallback is what keeps pre-`run_config.json` runs usable:
    segments-per-episode is visible in the CSV's own (episode, segment) pairs,
    and multiplying by the segment length recovers the horizon.
    """
    rc = read_run_config(run_dir) or {}
    try:
        return float(rc["episode_len"])
    except (KeyError, TypeError, ValueError):
        pass
    if frame.empty or "episode" not in frame.columns:
        return None
    segs = frame.groupby("episode")["segment"].nunique()
    if segs.empty:
        return None
    try:
        seg_len = float(rc.get("task_len") or rc.get("segment_len") or 80)
    except (TypeError, ValueError):
        seg_len = 80.0
    return float(segs.median()) * seg_len


def collect_group(group, *, direction: str, metric: str,
                  smooth: int) -> Optional[GroupCurve]:
    """Load one group's runs and aggregate its seeds into a single curve.

    Every reason a run contributes nothing — no file, an empty file, an older
    file without the column, or no rows left after the direction filter — is
    warned about by name and skipped. A group survives on whatever runs are
    left; it is dropped only when none are.
    """
    series, ep_lens = [], []
    for chain in group.chains:
        frames = []
        for run_dir in chain:
            run_dir = Path(run_dir)
            try:
                df = load_rollout(run_dir / "rollout_success.csv", required=False)
            except NoData as e:
                warn(f"group '{group.label}': {e}")
                continue
            if metric not in df.columns:
                warn(f"group '{group.label}': {run_dir} has no {metric!r} column "
                     f"(have: {sorted(c for c in _METRIC_COLS if c in df.columns)})")
                continue
            if direction != "all":
                sel = df[df["direction"] == direction]
                if sel.empty:
                    warn(f"group '{group.label}': {run_dir} has no "
                         f"direction={direction!r} rows "
                         f"(present: {sorted(df['direction'].unique())})")
                    continue
                df = sel
            frame = segment_means(df, "total_steps")
            if frame.empty:
                continue
            ep_len = _episode_len(run_dir, frame)
            frames.append(frame.assign(
                horizon=np.inf if ep_len is None else ep_len))
            ep_lens.append(ep_len)
        merged = concat_chain(frames, "total_steps")
        if len(merged):
            series.append(merged)

    if not series:
        warn(f"group '{group.label}' produced no rows")
        return None

    # Align the series on their shared x values. Same-config seeds land on
    # identical `total_steps`, so the align is exact; anything a series is
    # missing simply does not contribute to that x.
    wide = pd.concat(
        [s.set_index("total_steps")[metric].rename(k) for k, s in enumerate(series)],
        axis=1,
    ).sort_index()
    # Same alignment for the reset counter. Median across seeds: same-config
    # seeds reset in lockstep, and the median ignores a seed that stopped early
    # rather than letting it drag the boundary.
    res = pd.concat(
        [s.set_index("total_steps")["total_resets"].rename(k)
         for k, s in enumerate(series)],
        axis=1,
    ).sort_index().median(axis=1).reindex(wide.index)
    hor = pd.concat(
        [s.set_index("total_steps")["horizon"].rename(k)
         for k, s in enumerate(series)],
        axis=1,
    ).sort_index().min(axis=1).reindex(wide.index).to_numpy(dtype=float)
    if smooth > 1:
        wide = wide.rolling(smooth, min_periods=1).mean()
    mean, std = wide.mean(axis=1), wide.std(axis=1)
    n = wide.shape[1]

    x, mean_y, std_y = prepend_origin(mean.index.to_numpy(),
                                      mean.to_numpy(), std.to_numpy())
    resets = res.to_numpy(dtype=float)
    if x.size == resets.size + 1:
        # `prepend_origin` added the (0, 0) anchor. It belongs to the FIRST
        # reset piece, so it inherits that piece's count — prepending a 0 here
        # would invent a reset boundary at the very first recorded segment for
        # any run that starts mid-way (a resume).
        resets = np.concatenate(([resets[0] if resets.size else np.nan], resets))
        hor = np.concatenate((hor[:1], hor))
    # Segments no series recorded are a hole, not a straight line between the
    # points around them.
    x, mean_y, std_y, resets, hor = break_gaps(x, mean_y, std_y, resets, hor)

    known = [e for e in ep_lens if e is not None]
    return GroupCurve(label=group.label, x=x, mean=mean_y, std=std_y,
                      resets=resets, n_series=n,
                      episode_len=min(known) if known else None,
                      horizons=hor)


def reset_split_plan(curve: GroupCurve):
    """`(plan, reason_it_was_declined)` — exactly one of the two is meaningful.

    `plan` is `(pieces, colors, labels)`. Only the stretches whose runs have
    `episode_len >= RESET_SPLIT_MIN_EPISODE_LEN` are split at their resets, one
    colour per piece; a shorter-horizon stretch (the T320 leg of a T320 ->
    T2560 curriculum) is one piece in `SHORT_HORIZON_COLOR`. A group with no
    long-horizon stretch is drawn whole.

    Declining is the normal outcome for a short-horizon run and is reported, not
    silently applied: a T320 curve drawn whole next to a split T2560 one is only
    readable if the figure says which it is.
    """
    n = curve.x.size
    hor = curve.horizons
    if hor is None:
        hor = np.full(n, np.inf if curve.episode_len is None else curve.episode_len)
    # Gap points belong to the stretch before them.
    hor = pd.Series(hor).ffill().bfill().to_numpy(dtype=float)
    if np.isinf(hor).any():
        warn(f"group '{curve.label}': episode_len unknown for part of the curve "
             f"(no run_config.json and the CSV gave no segments-per-episode); "
             f"splitting it on piece length alone")
    long = hor >= RESET_SPLIT_MIN_EPISODE_LEN
    if not long.any():
        known = hor[np.isfinite(hor)]
        shown = f"{known.max():g}" if known.size else "?"
        return None, (f"episode_len={shown} < {RESET_SPLIT_MIN_EPISODE_LEN} "
                      f"(T{RESET_SPLIT_MIN_EPISODE_LEN}+ only)")

    # Contiguous stretches of one class; long ones are cut at their resets.
    pieces, is_long = [], []
    edges = np.flatnonzero(np.diff(long.astype(int))) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, n]):
        if long[lo]:
            for a, b in reset_pieces(curve.resets[lo:hi]):
                pieces.append((lo + a, lo + b))
                is_long.append(True)
        else:
            pieces.append((lo, hi))
            is_long.append(False)
    long_pieces = [pc for pc, lg in zip(pieces, is_long) if lg]
    if len(pieces) < 2:
        return None, "no reset boundary inside the plotted range"
    median_piece = float(np.median([hi - lo for lo, hi in long_pieces]))
    if median_piece < RESET_SPLIT_MIN_PIECE:
        return None, (f"resets every {median_piece:g} segments on average, under "
                      f"{RESET_SPLIT_MIN_PIECE} — the pieces would be shorter than "
                      f"the trend inside them")

    long_colors = iter(piece_colors(len(long_pieces)))
    long_labels = iter(piece_labels(curve.x, curve.resets, long_pieces))
    colors, labels = [], []
    short_named = set()
    for (lo, hi), lg in zip(pieces, is_long):
        if lg:
            colors.append(next(long_colors))
            name = next(long_labels)
            if name is not None and not np.isinf(hor[lo]):
                name = f"T{hor[lo]:g} {name}"
            labels.append(name)
        else:
            colors.append(SHORT_HORIZON_COLOR)
            tag = f"T{hor[lo]:g}" if np.isfinite(hor[lo]) else "short horizon"
            labels.append(None if tag in short_named else f"{tag} (not split)")
            short_named.add(tag)
    return (pieces, colors, labels), None


# ---------------------------------------------------------------------------
# --config figures. Axes, type, grid, line width and band are the shared curve
# style (`plot_common.style_curve_axes`), as in the eval figures. In a
# per-group figure the stretch before a horizon switch is grey; after it every
# inter-reset piece is drawn on its own, with a dotted rule and a marker at
# each reset, the shared rule at the switch, and each regime's T written above
# the box. `style` picks how the pieces are drawn:
#   plain     one line per piece, in the group's colour
#   fill      plus a wash under each piece, down to the piece's minimum
#   gradient  each piece coloured coolwarm by its position between resets
#             (blue right after a reset, red just before the next)
# ---------------------------------------------------------------------------

ROLLOUT_STYLES = ("plain", "fill", "gradient")
ROLLOUT_FIGSIZE = CURVE_FIGSIZE
GRADIENT_CMAP = "coolwarm"          # blue right after a reset -> red before the next
RESET_RULE = {"color": "0.45", "linewidth": 0.9, "linestyle": ":"}
RESET_MARKER = {"marker": "v", "color": "0.25", "markersize": 7}
FILL_ALPHA = 0.15


def _dress(ax, x_max: float, y_range, metric: str, axis_style=None, *,
           legend: bool = False) -> float:
    """The shared curve dressing under this tool's y title. Call it after the
    curves are drawn. Returns the top of the y axis, which the reset markers
    and the T labels hang from.

    `axis_style` = {"label_fontsize", "tick_fontsize"} (config `rollout_axis`)
    overrides the shared type sizes. `y_range` = (lower, upper), either end
    None for fitted. The plot box takes the figure's own proportions, which is
    the shared 4:3 at the default size.
    """
    a = axis_style or {}
    width, height = ax.figure.get_size_inches()
    style_curve_axes(ax, x_axis="total_steps",
                     y_label=f"Rollout {metric_axis_label(metric).lower()}",
                     x_max=x_max, y_range=y_range, legend=legend,
                     box_aspect=height / width,
                     label_pt=a.get("label_fontsize"),
                     tick_pt=a.get("tick_fontsize"))
    return ax.get_ylim()[1]


def render_main(curves, colors, out_path: Path, *, metric: str,
                figsize=ROLLOUT_FIGSIZE, y_range=None, axis_style=None) -> Path:
    """Every group on one axes, one colour each, each curve drawn whole."""
    fig, ax = new_curve_figure(figsize)
    x_max = 0.0
    for curve, color in zip(curves, colors):
        plot_group_curve(ax, curve.x, curve.mean, curve.std, color=color,
                         label=curve.label, n_series=curve.n_series)
        x_max = max(x_max, float(np.nanmax(curve.x)) if curve.x.size else 0.0)
    _dress(ax, x_max, y_range, metric, axis_style, legend=len(curves) > 1)
    return save_figure(fig, out_path)


def _stretches(curve: GroupCurve, plan):
    """[(lo, hi, is_long)] index ranges to draw, in order.

    With a reset-split plan these are its pieces (a short-horizon stretch is
    the grey pre-switch part). Without one the curve is cut only at horizon
    switches, and a panel with a single regime is drawn as one blue piece.
    """
    n = curve.x.size
    if plan:
        pieces, colors, _ = plan
        return [(lo, hi, c != SHORT_HORIZON_COLOR)
                for (lo, hi), c in zip(pieces, colors)]
    hor = curve.horizons
    if hor is None or not horizon_changes(curve.x, hor):
        return [(0, n, True)]
    hor = pd.Series(hor).ffill().bfill().to_numpy(dtype=float)
    long = hor >= RESET_SPLIT_MIN_EPISODE_LEN
    edges = np.flatnonzero(np.diff(long.astype(int))) + 1
    return [(lo, hi, bool(long[lo])) for lo, hi in zip(np.r_[0, edges], np.r_[edges, n])]


def plan_resets_at(stretches, k: int, plan) -> bool:
    """Whether stretch `k` starts at a reset (vs. at a horizon switch)."""
    return (bool(plan) and 0 < k < len(stretches)
            and stretches[k - 1][2] and stretches[k][2])


def render_group_panel(curve: GroupCurve, color, out_path: Path, *,
                       metric: str, split: bool, style: str = "plain",
                       figsize=ROLLOUT_FIGSIZE, y_range=None,
                       axis_style=None) -> Path:
    """One group on its own axes.

    Split at its resets when that is meaningful (`reset_split_plan`); a
    declined split is drawn whole and says why on stderr. No legend: the
    rules and the T labels are what the figure is read by, and the group is
    named by the filename.
    """
    plan, declined = reset_split_plan(curve) if split else (None, "--no-reset-split")
    x, y, sd = curve.x, curve.mean, curve.std
    # A gradient panel carries no ±std band: the colour is already the second
    # channel and a band under it muddies both.
    band = curve.n_series > 1 and style != "gradient"
    stretches = _stretches(curve, plan)
    hor_f = (pd.Series(curve.horizons).ffill().bfill().to_numpy(dtype=float)
             if curve.horizons is not None else np.full(x.size, np.nan))
    c_max = None                      # colour range = the longest horizon drawn
    fig, ax = new_curve_figure(figsize)
    resets = []
    for k, (lo, hi, is_long) in enumerate(stretches):
        if not is_long and k + 1 < len(stretches) and stretches[k + 1][2] \
                and not plan_resets_at(stretches, k + 1, plan):
            # Pre-switch stretch: run it on to the first post-switch point,
            # so the line does not break at the switch (no reset there).
            hi = min(hi + 1, x.size)
        xi, yi, si = x[lo:hi], y[lo:hi], sd[lo:hi]
        if is_long:
            # Run the piece out to the reset rules on either side (half a
            # segment each way), holding its end values, so the curve
            # meets the rule instead of stopping short of it. A piece that
            # starts at a reset also starts from where the previous piece
            # ended, so the drop at the reset is a vertical stroke on the
            # rule and the curve stays one unbroken line.
            if plan_resets_at(stretches, k, plan) and lo > 0:
                r0 = 0.5 * (x[lo - 1] + x[lo])
                xi = np.r_[r0, r0, xi]
                yi = np.r_[y[lo - 1], yi[0], yi]
                si = np.r_[sd[lo - 1], si[0], si]
            if plan_resets_at(stretches, k + 1, plan) and hi < x.size:
                r1 = 0.5 * (x[hi - 1] + x[hi])
                xi, yi, si = np.r_[xi, r1], np.r_[yi, yi[-1]], np.r_[si, si[-1]]
        if xi.size < 2:
            continue
        if not is_long:
            ax.plot(xi, yi, color=SHORT_HORIZON_COLOR, linewidth=CURVE_LINEWIDTH)
            if band:
                ax.fill_between(xi, yi - si, yi + si, color=SHORT_HORIZON_COLOR,
                                alpha=CURVE_BAND_ALPHA, linewidth=0)
            continue
        if plan and k > 0 and stretches[k - 1][2]:
            # A reset between two pieces of the same regime.
            resets.append(0.5 * (x[lo - 1] + x[lo]))
        if style == "gradient" and plan:
            # Colour = env steps since the reset: a piece spans one
            # episode, so its fraction times the horizon.
            h = hor_f[lo] if np.isfinite(hor_f[lo]) else 1.0
            t = (xi - xi[0]) / max(xi[-1] - xi[0], 1e-12) * h
            c_max = h if c_max is None else max(c_max, h)
            pts = np.array([xi, yi]).T.reshape(-1, 1, 2)
            lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1),
                                cmap=GRADIENT_CMAP, linewidth=CURVE_LINEWIDTH,
                                capstyle="round")
            lc.set_array(t[:-1])
            lc.set_clim(0, h)
            ax.add_collection(lc)
        else:
            # Also a gradient-style run with no reset split (T80, T320):
            # there is no "steps since reset" to colour, so one plain line.
            ax.plot(xi, yi, color=color, linewidth=CURVE_LINEWIDTH)
            if style == "fill" and np.isfinite(yi).any():
                ax.fill_between(xi, np.nanmin(yi), yi, color=color,
                                alpha=FILL_ALPHA, linewidth=0)
        if curve.n_series > 1 and (style != "gradient" or not plan):
            ax.fill_between(xi, yi - si, yi + si, color=color,
                            alpha=CURVE_BAND_ALPHA, linewidth=0)

    x_max = float(np.nanmax(x)) if x.size else 0.0
    top = _dress(ax, x_max, y_range, metric, axis_style)
    a = axis_style or {}
    label_pt = a.get("label_fontsize") or AXIS_LABEL_PT
    tick_pt = a.get("tick_fontsize") or TICK_LABEL_PT

    # Scene resets, then the curriculum switch and each regime's T.
    for r in resets:
        ax.axvline(r, **RESET_RULE)
        ax.plot(r, top, clip_on=False, zorder=5, **RESET_MARKER)
    if resets:
        # Named once, over the first marker.
        ax.annotate("Reset", xy=(resets[0], top), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=tick_pt, annotation_clip=False)
    changes = horizon_changes(curve.x, curve.horizons)
    for xc, _, _ in changes:
        ax.axvline(xc, **HORIZON_RULE)
    bounds = [0.0] + [xc for xc, _, _ in changes] + [x_max]
    if curve.horizons is not None:
        for lo_x, hi_x in zip(bounds[:-1], bounds[1:]):
            mid = 0.5 * (lo_x + hi_x)
            h = hor_f[np.searchsorted(x, mid).clip(0, x.size - 1)]
            if np.isfinite(h):
                # Same row as the "Reset" label, just above the top edge:
                # clear of the curve and of the rules.
                ax.annotate(f"$T={h:g}$", xy=(mid, top), xytext=(0, 6),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=tick_pt, annotation_clip=False)
    if style == "gradient" and c_max:
        sm = plt.cm.ScalarMappable(cmap=GRADIENT_CMAP,
                                   norm=plt.Normalize(0, c_max))
        # A narrow strip pinned beside the box, full height at any figsize.
        cax = ax.inset_axes([1.03, 0.0, 0.03, 1.0])
        cb = fig.colorbar(sm, cax=cax)
        cb.locator = matplotlib.ticker.MaxNLocator(3)
        cb.update_ticks()
        cb.set_label("Steps since reset", fontsize=label_pt)
        cb.ax.tick_params(labelsize=tick_pt)

    if plan:
        n_short = sum(not lg for _, _, lg in stretches)
        print(f"[rollout] {curve.label}: split into {len(stretches) - n_short} "
              f"inter-reset pieces"
              + (f" + {n_short} short-horizon stretch drawn grey" if n_short else ""),
              file=sys.stderr)
    else:
        print(f"[rollout] {curve.label}: drawn whole — {declined}", file=sys.stderr)
    if changes:
        print(f"[rollout] {curve.label}: horizon switch at "
              + ", ".join(f"{xc:.4g}" for xc, _, _ in changes), file=sys.stderr)
    return save_figure(fig, out_path)


def render_groups(cfg, out_path: Path, *, direction: str, x_key: str,
                  smooth: int, metric: str, per_group: bool = True,
                  reset_split: bool = True, style: str = "plain",
                  figsize=ROLLOUT_FIGSIZE, y_range=None,
                  axis_style=None) -> list:
    """The whole `--config` figure set. Returns the paths written."""
    curves = []
    for group in cfg.groups:
        curve = collect_group(group, direction=direction, metric=metric,
                              smooth=smooth)
        if curve is not None:
            curves.append(curve)

    if not curves:
        # Without this the figure saves as an empty pair of axes, which reads as
        # "the policy scored zero" rather than "no input was found".
        raise SystemExit(
            f"[rollout] no group produced a curve — nothing to plot.\n"
            f"  The [warn] lines above name the groups. Check that each `runs`\n"
            f"  entry points at a run's glob/ dir containing rollout_success.csv\n"
            f"  (an eval-only run has none), and that direction={direction!r} and\n"
            f"  metric={metric!r} exist in it.")

    for curve in curves:
        print(f"[group] {curve.label:<34s} {curve.n_series} series, "
              f"{curve.x.size} x-points, final {metric}={curve.mean[-1]:.4f}",
              file=sys.stderr)
    smooth_note = f", MA{smooth}" if smooth > 1 else ""
    print(f"[rollout] per-segment {metric} (direction={direction}{smooth_note}); "
          f"band = ±1 std across series", file=sys.stderr)

    # Colours are assigned over the groups that SURVIVED, so a skipped group
    # does not leave a hole in the palette — but the same hue is then used for a
    # group in both figures, which is the property that makes them comparable.
    labels = {c.label for c in curves}
    color_of = group_colors(g for g in cfg.groups if g.label in labels)
    colors = [color_of[c.label] for c in curves]
    # No title on the main figure: direction / smoothing / band meaning are
    # settings, not findings, and they are already on stderr above.
    written = [render_main(curves, colors, out_path, metric=metric,
                           figsize=figsize, y_range=y_range,
                           axis_style=axis_style)]

    if per_group:
        slugs = unique_slugs([c.label for c in curves])
        for curve, color in zip(curves, colors):
            written.append(render_group_panel(
                curve, color, out_variant(out_path, slugs[curve.label]),
                metric=metric, split=reset_split, style=style,
                figsize=figsize, y_range=y_range, axis_style=axis_style))
    return written


def summarize(df: pd.DataFrame, direction: str) -> None:
    sel = df if direction == "all" else df[df["direction"] == direction]
    if sel.empty:
        print(f"[rollout] no rows with direction={direction!r}", file=sys.stderr)
        return
    n_seg = sel[["episode", "segment"]].drop_duplicates().shape[0]
    print(f"[rollout] {len(sel)} rows, {n_seg} segments, "
          f"{sel['env_idx'].nunique()} envs, episodes "
          f"{int(sel['episode'].min())}..{int(sel['episode'].max())}", file=sys.stderr)
    counts = df["direction"].value_counts().to_dict()
    print(f"[rollout] rows by direction: {counts}", file=sys.stderr)
    for col in _METRIC_COLS:
        if col in sel.columns and sel[col].notna().any():
            print(f"[rollout] mean {col:<20s} = {sel[col].mean():.4f}", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(
        "plot_rollout_success",
        description="Per-segment (per-80-step) rollout success rate from rollout_success.csv",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="the run's glob dir (…/wandb/run-<ts>-<id>/glob)")
    src.add_argument("--csv", help="path to rollout_success.csv directly")
    src.add_argument("--config", help="JSON describing several groups of runs "
                                      "(see plotting/plot_common.py); one curve per group")
    add_output_args(p)
    p.add_argument("--out", default=None,
                   help="exact path of the main PNG, instead of "
                        "<out_dir>/<name>_rollout_success.png")
    p.add_argument("--metric", default=None, choices=list(_METRIC_COLS),
                   help="--config mode: which column to curve")
    p.add_argument("--direction", default=None,
                   choices=["forward", "backward", "backward_recep", "all"],
                   help="which segments to plot. Default 'forward' — reset segments "
                        "score `success` against a different goal, see the module "
                        "docstring. 'all' draws one series per direction.")
    p.add_argument("--by", default=None, choices=["none", "task", "group", "obj", "recep"],
                   help="add a second panel broken down by this column")
    p.add_argument("--x-axis", default="total_steps",
                   choices=["total_steps", "segment", "episode"])
    p.add_argument("--smooth", type=int, default=None,
                   help="rolling-mean window in segments (1 disables)")
    pg = p.add_mutually_exclusive_group()
    pg.add_argument("--per-group", dest="per_group", action="store_true",
                    default=None,
                    help="--config mode: also write one figure per group "
                         "(<name>_rollout_success_<group>.png). On by default.")
    pg.add_argument("--no-per-group", dest="per_group", action="store_false",
                    help="write only the all-group main figure")
    rs = p.add_mutually_exclusive_group()
    rs.add_argument("--reset-split", dest="reset_split", action="store_true",
                    default=None,
                    help=f"split each per-group curve at its reset boundaries "
                         f"and shade the pieces light->dark. On by default, and "
                         f"applied only to runs with episode_len >= "
                         f"{RESET_SPLIT_MIN_EPISODE_LEN} (T{RESET_SPLIT_MIN_EPISODE_LEN}+); "
                         f"a shorter run is drawn whole and says so on stderr.")
    rs.add_argument("--no-reset-split", dest="reset_split", action="store_false",
                    help="draw every per-group curve whole")
    p.add_argument("--style", default=None, choices=["plain", "fill", "gradient"],
                   help="--config mode: how the inter-reset pieces are drawn "
                        "(paper look, see the comment above the style helpers). Default plain.")
    args = p.parse_args(argv)

    if args.config:
        cfg = apply_output_args(load_plot_config(args.config), args)
        args.direction = cfg.option("direction", args.direction, "forward")
        args.by = cfg.option("by", args.by, "none")
        args.metric = cfg.option("metric", args.metric, "success")
        args.smooth = int(cfg.option("smooth", args.smooth, 5))
        args.per_group = bool(cfg.option("per_group", args.per_group, True))
        args.reset_split = bool(cfg.option("reset_split", args.reset_split, True))
        style = cfg.option("rollout_style", args.style, "plain")
        if style not in ROLLOUT_STYLES:
            raise SystemExit(f"rollout_style {style!r}: expected one of {ROLLOUT_STYLES}")
        figsize = tuple(cfg.option("rollout_figsize", None, ROLLOUT_FIGSIZE))
        yl = cfg.option("rollout_ylim", None, None) or {}
        if set(yl) - {"lower", "upper"}:
            raise SystemExit("rollout_ylim: expected only lower / upper")
        # `rollout_axis` overrides the shared type sizes for this tool only.
        import json
        raw_cfg = json.loads(Path(args.config).read_text())
        axis_style = raw_cfg.get("rollout_axis") or {}
        out = Path(args.out) if args.out else cfg.out_dir / f"{cfg.name}_rollout_success.png"
        for path in render_groups(cfg, out, direction=args.direction,
                                  x_key="total_steps", smooth=args.smooth,
                                  metric=args.metric, per_group=args.per_group,
                                  reset_split=args.reset_split, style=style,
                                  figsize=figsize,
                                  y_range=(yl.get("lower"), yl.get("upper")),
                                  axis_style=axis_style):
            print(f"[ok] wrote {path}", file=sys.stderr)
        return

    args.direction = args.direction or "forward"
    args.by = args.by or "none"
    args.metric = args.metric or "success"
    args.smooth = 5 if args.smooth is None else args.smooth
    csv_path = Path(args.csv) if args.csv else Path(args.run_dir) / "rollout_success.csv"
    df = load_rollout(csv_path)
    summarize(df, args.direction)

    out_dir = (Path(args.out_dir).expanduser().resolve() if args.out_dir
               else csv_path.parent)
    out = (Path(args.out) if args.out
           else out_dir / f"{args.name + '_' if args.name else ''}rollout_success.png")
    render(df, out, direction=args.direction, by=args.by, x_key=args.x_axis,
           smooth=args.smooth)
    print(f"[ok] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
