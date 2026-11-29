# history/ — internal only

Never part of a public release. Launch records, per-experiment plot configs
with machine-specific paths, backups, and tools that are specific to one
experiment.

| Path | Contents |
|---|---|
| `public_release/` | how the public tree is exported from this branch: the list of internal-only paths, the public `.gitignore`, the public README header, and `export_public.py` |
| `paper_plot_configs_final/` | final plot configs of the paper figures (Q1–Q6) and the script that redraws them |
| `paper_plot_configs/` | the configs those were generated from |
| `stack_cube_rebuttal/` | StackCubeBridge-v1 experiment: launch commands, eval queues, watchdog job file, and `reb_results.py`, which writes `doc/results/stack_cube.md` |
| `hsr_vlm/` | HSR detector study: position sweep, re-render of training boundaries, VLM judge and its metrics |
| `configs_eval_legacy/` | reduced-env eval configs from before standalone eval read the training config (need `--allow-config-mismatch`) |
| `launch_queues/`, `_bak_*/` | launch queues and code backups |
| `rollout_success_style.py.txt` | style template of the rollout-success figure |
| `make_results_tables.py`, `merge_reports.py`, `linkcheck.py`, `readme_*.py`, `results_tables.md` | one-off scripts and outputs of the V0.99 documentation pass |
