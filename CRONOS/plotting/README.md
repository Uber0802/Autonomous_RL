# CRONOS plotting tools

Offline tools that read the CSVs a run writes to its `glob/` directory and draw
the comparisons used in the paper. They need only `pandas`, `numpy` and
`matplotlib` (`scripts/requirements_plot.txt`, installed by `setup.sh`), no GPU
and no wandb access. Run them from the `CRONOS/` directory.

| Figure | Tool | Reads |
|---|---|---|
| Eval success-rate curves across runs | `plot_eval_success.py` | `eval_success.csv` (training run) |
| Rollout success rate during training | `plot_rollout_success.py` | `rollout_success.csv` (training run) |
| Object position distribution | `plot_segment_positions.py` | `segment_pose.csv` (training run) |
| Sequential eval: success by position in the sequence | `plot_sequence_eval.py` | `eval_per_trial.csv` (standalone eval) |
| Success per evaluation domain | `plot_eval_domains.py` | `eval_per_trial.csv` (standalone eval) |

The per-run live dashboard, `tools/plot_run_trends.py`, is described in the
top-level README.

## One command line

```bash
python plotting/plot.py <figure> --config <config.json> [options]   # several groups of runs
python plotting/plot.py <figure> --run-dir <glob dir>   [options]   # one run
```

`<figure>` is `eval-success`, `rollout-success`, `positions`, `sequence` or
`domains`; `python plotting/plot.py` lists them. Each tool can also be run
directly (`python plotting/plot_eval_success.py …`), with the same options:

| Option | Meaning |
|---|---|
| `--config <json>` | groups of runs to compare (next section) |
| `--run-dir <dir>` | one run's glob directory instead of a config |
| `--out-dir <dir>` | where the outputs go (default: the config's `out_dir`, or the run dir) |
| `--name <prefix>` | filename prefix (default: the config's `name`) |

Every other option is the figure's own; `python plotting/plot.py <figure> --help`
lists them.

**One look.** All figures share one style, set in `plot_common.py`: the same
typeface and type sizes, open axes (no top / right spine), sentence-case axis
titles, a framed legend, the same palette and resolution (`STYLE_RC`,
`SAVE_DPI`, the `*_PT` constants). The curve figures (eval success, rollout
success) also share one figure size (8 x 6 in, 4:3 box), line width, ±std band,
grid and fitted y range (`style_curve_axes`, the `CURVE_*` constants). Change
it there and every figure follows.

## Comparing runs: `--config`

Every tool takes a `--config` JSON that lists groups of runs. A group is one
condition (one curve, one bar colour, one table row); each entry of its `runs`
is one series, typically a seed. Curves and bars are the mean over a group's
series, with a ± 1 std band or error bar where one is drawn.

```json
{
  "out_dir": "",
  "name": "reset_interval",
  "groups": [
    { "label": "T=80",
      "runs": [ "/path/to/runs/T80-seed0/wandb/run-<ts>-<id>/glob",
                "/path/to/runs/T80-seed1/wandb/run-<ts>-<id>/glob" ] },
    { "label": "T=320",
      "runs": [ [ "/path/to/runs/T320-seed0/wandb/run-<ts>-<id>/glob",
                  "/path/to/runs/T320-seed0-resumed/wandb/run-<ts>-<id>/glob" ],
                "/path/to/runs/T320-seed1/wandb/run-<ts>-<id>/glob" ] }
  ]
}
```

- `runs` entries are **glob directories**. For the three training-run tools
  that is `<RUN_OUT_DIR>/wandb/run-<ts>-<id>/glob`; for the two eval tools it is
  the glob dir of a standalone eval (`scripts/eval.sh` puts it under
  `<run>/eval/wandb/offline-run-<ts>-<id>/glob`).
- An entry that is a **list** is one series made of several directories: a
  resume chain for a training run (stitched into one continuous series, the
  later run winning where they overlap), or the round shards of one eval.
- Outputs go to `out_dir` (empty = next to the config file), all prefixed
  `<name>_`.
- A tool option can be set in the config under the snake_case form of its flag
  (`"phase": "end"`, `"metric": "success"`); the command line wins. Keys a tool
  does not use are ignored, so one file can drive several tools. Keys starting
  with `_` are comments.
- A run that lacks the CSV a tool needs is named on stderr and skipped; a tool
  fails only when no group produced anything.
- **Colours.** A group keeps one colour in every figure of every tool: the
  default palette in config order, or its own `"color"`. Groups that share a
  `"family"` share one hue, light to dark in config order, e.g. two models at
  two settings each:

  ```json
  { "label": "OpenVLA T=80",     "family": "OpenVLA",    "runs": ["…"] },
  { "label": "OpenVLA T=320",    "family": "OpenVLA",    "runs": ["…"] },
  { "label": "SpatialVLA T=80",  "family": "SpatialVLA", "runs": ["…"] },
  { "label": "SpatialVLA T=320", "family": "SpatialVLA", "runs": ["…"] }
  ```

Ready-to-edit examples: [`configs/plot_runs_example.json`](configs/plot_runs_example.json)
(training-run tools), [`configs/plot_sequence_example.json`](configs/plot_sequence_example.json),
[`configs/plot_domains_example.json`](configs/plot_domains_example.json).

## Eval success rate — `plot_eval_success.py`

Success rate at the training-time eval points, one curve per group.

```bash
python plotting/plot.py eval-success --config plotting/configs/plot_runs_example.json
python plotting/plot.py eval-success --run-dir <RUN_OUT_DIR>/wandb/run-*/glob
```

| Output | Contents |
|---|---|
| `<name>_<eval_kind>_<x_axis>.png` | in-domain / out-of-domain × `total_steps` / `total_resets` |
| `<name>_gap_<eval_kind>.png` | success and grasp overlaid |
| `<name>_aggregated.csv` | mean and std per group, eval kind, x axis and x value |
| `<name>_summary.csv` | final value, mean ± std, per group and eval kind |

Config keys: `smoothing_window` (default 5), `n_interp_points` (500),
`end_steps` / `end_resets` (crop the x axis), `eval_kinds`, `x_axes`, `figsize`,
`aspect_ratio`, `sr_ylim`, `legend`, `axis`, `caption`, `horizon_lines`, and per
group `color`, `cronos_group_filter` (subset of scenes), `task_filter`.

## Rollout success rate — `plot_rollout_success.py`

Success rate of the training rollouts themselves, one point per 80-step
segment (the mean over that segment's envs).

```bash
python plotting/plot.py rollout-success --run-dir <RUN_OUT_DIR>/wandb/run-*/glob
python plotting/plot.py rollout-success --config plotting/configs/plot_runs_example.json
```

| Flag | Default | Description |
|---|---|---|
| `--direction` | `forward` | `forward` \| `backward` \| `backward_recep` \| `all`. Under a reset mode with LSR, reset segments score `success` against a different goal; `all` draws one series per direction |
| `--metric` | `success` | `success` \| `consecutive_grasp` \| `is_src_obj_grasped` |
| `--by` | `none` | add a panel split by `task` \| `group` \| `obj` \| `recep` (single run) |
| `--x-axis` | `total_steps` | `total_steps` \| `segment` \| `episode` |
| `--smooth` | 5 | rolling-mean window in segments (1 disables) |
| `--style` | `plain` | `--config` mode, how each stretch between resets is drawn in the per-group figures: `plain` (the group's colour) \| `fill` (plus a wash under the curve) \| `gradient` (coloured by the steps since the last reset) |
| `--no-per-group` / `--no-reset-split` | off | `--config` mode: skip the per-group figures / draw them without the split |

`--run-dir` writes one diagnostic figure of the run (success and grasp, and
the `--by` breakdown). In `--config` mode it writes
`<name>_rollout_success.png` (all groups, one colour each, in the same look as
the eval success curves) and one `<name>_rollout_success_<group>.png` per
group. A per-group figure is split at that group's scene resets, each stretch
drawn on its own with a dotted rule and a marker at the reset: the rate reached
within a stretch and the trend across stretches are different quantities. The
split applies to runs with `episode_len >= 1280`; shorter runs are drawn whole.
A change of reset interval inside a resume chain (curriculum) is marked with a
solid rule.

Config keys of this tool:

| Key | Default | Meaning |
|---|---|---|
| `rollout_style` | `plain` | as `--style` |
| `rollout_figsize` | `[8, 6]` | figure size in inches; the plot box takes the same proportions |
| `rollout_ylim` | fitted | `{"lower": 0.0, "upper": 0.6}`; either end may be `null` |
| `rollout_axis` | shared sizes | `{"label_fontsize": 18, "tick_fontsize": 15}`, in points |

## Object position distribution — `plot_segment_positions.py`

Top-down xy positions of the objects (`obj`) and receptacles (`recep`) at
segment boundaries. Each boundary is recorded twice: `phase=end`, the state the
policy produced, and `phase=start`, the state the next segment begins from
(after HSR / EER, and after `env.reset()` at an episode boundary). `--phase`
defaults to `start`.

```bash
python plotting/plot.py positions --run-dir <RUN_OUT_DIR>/wandb/run-*/glob
python plotting/plot.py positions --config plotting/configs/plot_runs_example.json \
    --phase end --step-range 0:163840,163841:327680 --color-by scene
```

One PNG per figure (`<...>_obj.png`, `<...>_recep.png`, one pair per group).
Every figure one invocation writes shares one view range and one count scale,
so separate PNGs are comparable.

| Flag | Description |
|---|---|
| `--phase` | `start` (default) \| `end` \| `all` |
| `--step-range LO:HI[,LO:HI...]` | which part of the run to draw. **The default is not the whole run** (`DEFAULT_STEP_RANGE`): pass `all` for everything. Several ranges (`--config` only) give one figure, or one colour, per range |
| `--density` | `emphasis` (default: every point, plus a larger marker on each `--bin-size` cell holding at least `--dense-min` points) \| `size` \| `shade` \| `scatter` |
| `--per-task` | one figure per (task, kind), showing only the task's own object / receptacle; `--all-slots` keeps every actor |
| `--color-by` | `--config` only. `item`: objects, one colour per (object, step range). `scene`: per scene, one figure per object and receptacle plus the whole scene, one colour per step range |
| `--actor-kind` / `--slot` / `--model` / `--task` | narrow to one actor kind, slot, model-name or task substring |
| `--segment` / `--episode-range LO:HI` / `--last-episodes N` | narrow in time |
| `--forward-only` | keep forward segments only (joins `rollout_success.csv`); useful under a reset mode with LSR |
| `--workspace-scale` | view size as a multiple of the spawn region (default 3) |
| `--no-clip` | plot the full coordinate range instead of a view robust to escaped actors |
| `--workspace=X0,X1,Y0,Y1` | overlay a rectangle (use the `=` form: the bounds are negative) |
| `--hexbin` | hexbin instead of `--density` |

`--color-by` takes the actor order from the run's `experiment_config.yaml`
(the `obj:` / `recep:` lists of each scene). A run that recorded only
`phase=end` rows gets its start rows rebuilt: the start of a segment is the
recorded end of the previous one, and the poses drawn at an `env.reset()` are
sampled from the same pose table the env uses (`--no-synth` skips those,
`--synth-seed` fixes the draw).

## Sequential eval — `plot_sequence_eval.py`

A sequential eval round runs every task of a scene in a row without resetting.
This tool shows the success rate by position in the sequence and by task.

```bash
python plotting/plot.py sequence --run-dir <EVAL_OUT_DIR>/wandb/offline-run-*/glob
python plotting/plot.py sequence --config plotting/configs/plot_sequence_example.json
python plotting/plot.py sequence --config plotting/configs/plot_sequence_example.json --cluster-by group
```

| Output | Contents |
|---|---|
| `<name>_seq_position_<metric>_<kind>_{in_domain,out_of_domain}.png` | by position (`Task 1` … `Task n` on the x axis, one bar per group), pooled over tasks, one figure per domain |
| `<name>_seq_position_<metric>_<kind>_{in_domain,out_of_domain}_by_group.png` | with `--cluster-by group` (in place of the row above) or `both`: the same numbers with the groups on the x axis and one bar per position, light to dark |
| `<name>_seq_position_<metric>_<kind>_per_task/…` | by position, one per task, both domains (`--no-per-task` to skip) |
| `<name>_seq_position.csv` | every plotted position number, with `n_trials` |
| `<name>_seq_task_<metric>_<kind>.png` | by task, both domains |
| `<name>_seq_task_<metric>_<kind>_per_scene/…` | by task, one per scene (`--no-per-scene` to skip) |
| `<name>_seq_task.csv` | the by-task numbers; pooled rows under `scene = __all__` |
| `<name>_final_eval_*` | the checkpoint's last training-time eval of the same tasks (`--no-final-eval` to skip) |

Where a figure holds both domains they share a bar: out-of-domain solid,
in-domain hatched over it.

| Flag | Default | Description |
|---|---|---|
| `--metric` | `success success_chained` | `success` (each task on its own) \| `success_chained` (a task counts only if every earlier task of the round succeeded) \| `grasp` \| `obj_grasped` |
| `--seq-kind` | `each` | `each` (seen and unseen task orders get their own figures) \| `pooled` \| `seen` \| `unseen` |
| `--cluster-by` | `position` | layout of the per-domain by-position figures: `position` \| `group` (`_by_group` figures instead) \| `both`; config: `cluster_by` |

`seen` orders are the ones training ran (`seq_kind = training` in the CSV),
`unseen` the others (`random`).

## Success per evaluation domain — `plot_eval_domains.py`

Puts the evaluation domains of a standalone eval side by side: `in_domain`,
`out_of_domain`, and the start-state domains an env adds (`stacked` and `close`
on `StackCubeBridge-v1`).

```bash
python plotting/plot.py domains --run-dir <EVAL_OUT_DIR>/wandb/offline-run-*/glob
python plotting/plot.py domains --config plotting/configs/plot_domains_example.json
```

| Output | Contents |
|---|---|
| `<name>_domains.md` | Markdown tables in percent: all tasks pooled, then one table per task |
| `<name>_domains.csv` | `metric, group, task, domain, mean, std, n_series, n_trials` (`task = __all__` for the pooled rows) |
| `<name>_domains_<metric>.png` | x = domain, one bar per group, error bar = std over series |
| `<name>_domains_<metric>_per_task/…` | the same per task (`--no-per-task` to skip) |

A series' rate is the mean over its trials; a group's value is the mean ± std
(ddof = 0) of its series' rates, so listing each eval seed as its own `runs`
entry gives the spread between seeds.

| Flag | Default | Description |
|---|---|---|
| `--metric` | `success` | one or more of `success` \| `success_chained` \| `grasp` \| `obj_grasped` |
| `--domains` | every domain found | which domains, in this order |
| `--domain-label DOMAIN=LABEL` | — | display name of a domain, repeatable (config: `domain_labels`) |
