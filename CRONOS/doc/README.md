# CRONOS documentation

Internal documentation (not released). The top-level
[`README.md`](../../README.md) covers only *how to use the codebase*; the
documents here record what changed, why things work the way they do, and what
the experiments found.

Current version: **V1.0** — see [`../version.py`](../version.py).

## Changelog

| Document | Contents |
|---|---|
| [`CHANGELOG.md`](CHANGELOG.md) | Every version from the initial refactor to V1.0, newest first. **[numbers-affected]** marks changes that alter results of earlier versions. |

## Results

| Document | Contents |
|---|---|
| [`results/paper_experiments.md`](results/paper_experiments.md) | Final numbers of the paper experiments Q1–Q6 (horizon, EER, reset strategy, curriculum, GRPO vs PPO, long-budget comparison and sequential eval), with a one-table summary of findings. |
| [`results/grpo.md`](results/grpo.md) | GRPO: review of AutoRL's implementation (V0.93) and the analysis of why it collapses (V0.95). **GRPO is experimental.** |
| [`results/stack_cube.md`](results/stack_cube.md) | StackCubeBridge-v1: T = 80 vs T = 320 on the in-domain, out-of-domain, close and stacked domains (written by `history/stack_cube_rebuttal/reb_results.py`). |
| [`results/bug_reports.md`](results/bug_reports.md) | Every defect whose fix changed earlier numbers, with what each invalidates, and the full sequential-eval accounting audit. Read before comparing runs across versions. |

## Design references

Describe the current tree; a change that makes one of them wrong updates it in the
same commit.

| Document | Read it when |
|---|---|
| [`reset_modes.md`](reset_modes.md) | You are choosing `train.sh`'s reset argument or comparing two reset modes: the four orthogonal flags, what each mode expands to, `RUN_TAG`s, and the start-state drift that makes bare `noep` metrics optimistic. |
| [`eval_sequential.md`](eval_sequential.md) | You are running standalone eval or reading its outputs: the `eval:` block, rounds and pose sets, the RNG contract, coverage, resume and shards. |
| [`data_schemas.md`](data_schemas.md) | You are reading a CSV out of a run's `glob/` and need to know what a column means. |
| [`rng_and_io_notes.md`](rng_and_io_notes.md) | You are changing how training or eval seeds, draws layouts, writes CSVs or resumes; includes the checklist of what training still lacks. |
| [`environments.md`](environments.md) | You want to know why there are four conda envs, what is bit-exact to what, and how checkpoints move between LM stacks. |

## Repository layout: what is and is not released

The public repository is <https://github.com/EmbodiedAI-NTU/CRONOS> (the code;
the project page is served from <https://embodiedai-ntu.github.io/cronos/>). This
branch, `code_refactoring`, is the full internal
tree; the public tree is this one minus the internal-only paths, with the public
`.gitignore` and a header on the README.

| Path | Public | Contents |
|---|---|---|
| `main.py`, `eval_only.py`, `envs/`, `training/`, `evaluation/`, `run_paths.py`, `oom_report.py`, `version.py`, `setup.sh` | yes | training and evaluation |
| `configs/` | yes | sample experiment configs |
| `scripts/` | yes | `train.sh`, `eval.sh`, plotting requirements |
| `tools/` | yes | live dashboard, eval-shard merging, run watchdog, checkpoint compatibility check, rollout benchmark |
| `tests/` | yes | CPU tests (`python -m pytest tests/ -q`) |
| `plotting/` | five tools | `plot.py` (the one entry point), `plot_common.py`, `plot_eval_success.py`, `plot_rollout_success.py`, `plot_segment_positions.py`, `plot_sequence_eval.py`, `plot_eval_domains.py`, `configs/`, `README.md`. Internal only: `hsr_need_common.py`, `plot_hsr_*.py`, `mcnemar_pair.py`, `parse_autorl_eval.py`, `extract_run_frames.py`, `render_*.py`, `figures/README.md` |
| `doc/` | no | this directory |
| `history/` | no | launch records, per-experiment plot configs with machine-specific paths, backups, experiment-specific tools ([`../history/README.md`](../history/README.md)) |

**Rule for shared files.** Everything outside the internal-only paths is
byte-identical in both trees (the README differs only by its public header), so
a public path must not mention an internal one, a machine path or an internal
name. Internal-only material goes under `doc/` or `history/`, or is listed in
`history/public_release/internal_paths.txt`.

**Exporting.** `python history/public_release/export_public.py <dir>` writes the
public tree to `<dir>` from the committed state of this branch and checks it
(no internal path, no machine path, README links resolve).
`history/public_release/README.md` has the steps for committing it on top of
the public repository.

## Conventions these documents follow

**Claims are marked with how they were checked.** "Verified", "measured" and
"reproduced" mean a script was run and its output pasted in; anything established
only by reading code says so, and end-to-end confirmation on hardware is called
out separately where it matters.

**Behaviour changes name what they invalidate.** When a fix changes numbers, the
document says which previously collected data stays comparable and which does not.

**Deliberate deviations from the papers or from AutoRL are recorded as such**, so a
difference is never mistaken for a bug — and the reverse.

Paths such as `$AUTORL_ROOT` and `$RL4VLA_ROOT` stand for a local checkout of the
corresponding upstream repository.
