# CRONOS_Reb — StackCubeBridge-v1 results

Generated 2026-11-18 21:51 by `history/stack_cube_rebuttal/reb_results.py` from the standalone evals
under `/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval`. Re-run the script as more evals finish.

## Setup

- Env `StackCubeBridge-v1`: two 3 cm cubes, one scene (background 0), two tasks per colour pair.
  Instructions given to the VLA (column headers use the short form):

  | Colour pair | Task 1 | Task 2 |
  |---|---|---|
  | green/yellow | `stack the green block on the yellow block` | `stack the yellow block on the green block` |
  | red/blue | `stack the red block on the blue block` | `stack the blue block on the red block` |
- Policy SpatialVLA-4B (sft-bridge) + LoRA PPO, seed 0, reset `normal`, EER on.
  T=80: every segment starts from a fresh reset. T=320: 4 segments per episode without reset
  (the two tasks alternate), so one reset per 320 steps.
- Standalone single-task eval: every trial starts from a fresh reset and runs one task for 80
  steps. 4 pose sets × 32 start poses = 128 trials per (domain, task) per eval seed; two eval seeds
  (0 and 1: different start poses, greedy decoding so the policy seed has no effect) are pooled,
  **n = 256 per cell** when both are done. Both tasks of a pair run on the same start poses. Domains:
  - **ID**: training grid ±(0.075, 0.075) m
  - **OOD**: the same grid stretched to ±(0.11, 0.15) m
  - **cluttered**: the two cubes 4.5 cm apart (centre to centre), 8 directions (eval domain `close`)
  - **stacked**: ID layout, then the task's target cube on top of its source (reverse stack)
- **success**: source cube on target with contact at step 80 (SimplerEnv definition; may still be
  held). **grasp**: source held for ≥ 5 consecutive steps at some point in the episode.
- Matched reset count: T=80 @ 327,680 steps and T=320 @ 1,310,720 steps both used
  64 episodes × 64 envs = 4,096 resets.

How to read the tables:
- Success rate (%). Columns: task 1 on ID / OOD / cluttered / stacked, then task 2 on the same
  four domains. One table per colour pair (RB = red/blue, YG = yellow/green) and section.
- Sections: 655K env steps; 1.31M env steps, where T=80 is shown at its last (1,310K) and
  second-last (1,147K) checkpoints and their mean (single greedy evals of T=80 swing a lot between
  neighbouring checkpoints); and @ 4,096 resets (T=80 @ 327,680 steps vs T=320 @ 1,310,720 steps,
  both 64 episodes x 64 envs).
- **Table 1.x (main)**: mean ± population std (ddof = 0) over eval seeds 0 and 1 (different start
  poses, 128 trials each). For the "avg of last two" row each seed first averages the two
  checkpoints. With two seeds the std is a rough spread between start-pose sets, not a CI
  (pooled n = 256 gives a 95% interval of about ±6 points on the mean).
- Appendix A1.x: eval seed 0 only (n = 128).
- `—` = not evaluated yet.

## Table 1 — success rate, mean ± std over two eval seeds

**Table 1.1 — RB (red/blue), 655K env steps: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 | 73.4 ± 3.1 | 52.7 ± 5.9 | 70.7 ± 0.4 | 7.4 ± 2.0 | 71.5 ± 0.4 | 61.3 ± 0.4 | 69.1 ± 1.2 | 3.1 ± 0.0 |
| T=320 | 73.8 ± 2.7 | 52.7 ± 1.2 | 54.3 ± 1.2 | 1.2 ± 1.2 | 72.7 ± 3.1 | 43.8 ± 3.9 | 55.1 ± 0.4 | 0.8 ± 0.8 |

**Table 1.2 — RB (red/blue), 1.31M env steps: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (last, 1,310K) | 83.2 ± 5.1 | 56.2 ± 6.2 | 71.1 ± 3.9 | 6.6 ± 2.0 | 50.4 ± 1.2 | 33.2 ± 7.4 | 52.0 ± 0.4 | 10.2 ± 0.8 |
| T=80 (second-last, 1,147K) | 85.9 ± 3.9 | 69.5 ± 1.6 | 76.6 ± 1.6 | 12.9 ± 2.7 | 73.0 ± 7.4 | 55.1 ± 0.4 | 63.7 ± 3.5 | 9.0 ± 0.4 |
| T=320 | 73.4 ± 0.8 | 58.6 ± 3.9 | 75.4 ± 3.5 | 48.4 ± 2.3 | 81.6 ± 2.7 | 66.0 ± 2.7 | 81.6 ± 0.4 | 57.0 ± 0.8 |
| T=80 (avg of last two) | 84.6 ± 4.5 | 62.9 ± 2.3 | 73.8 ± 2.7 | 9.8 ± 2.3 | 61.7 ± 4.3 | 44.1 ± 3.5 | 57.8 ± 2.0 | 9.6 ± 0.2 |

**Table 1.3 — RB (red/blue), @ 4,096 resets: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (327K) | 26.2 ± 8.2 | 23.0 ± 1.2 | 18.0 ± 1.6 | 1.6 ± 0.0 | 31.2 ± 3.1 | 25.0 ± 2.3 | 25.4 ± 2.7 | 2.0 ± 1.2 |
| T=320 (1.31M) | 73.4 ± 0.8 | 58.6 ± 3.9 | 75.4 ± 3.5 | 48.4 ± 2.3 | 81.6 ± 2.7 | 66.0 ± 2.7 | 81.6 ± 0.4 | 57.0 ± 0.8 |

**Table 1.4 — YG (green/yellow), 655K env steps: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 | 60.5 ± 3.5 | 56.2 ± 0.8 | 68.4 ± 0.4 | 14.1 ± 1.6 | 59.4 ± 1.6 | 52.7 ± 2.0 | 53.1 ± 0.8 | 8.2 ± 1.2 |
| T=320 | 63.3 ± 1.6 | 38.7 ± 4.3 | 16.4 ± 2.3 | 0.0 ± 0.0 | 44.1 ± 2.7 | 25.8 ± 0.8 | 12.9 ± 1.2 | 0.0 ± 0.0 |

**Table 1.5 — YG (green/yellow), 1.31M env steps: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (last, 1,310K) | 67.6 ± 3.5 | 41.0 ± 1.2 | 53.9 ± 2.3 | 5.5 ± 0.8 | 50.0 ± 3.1 | 23.8 ± 2.7 | 42.2 ± 1.6 | 5.1 ± 1.2 |
| T=80 (second-last, 1,147K) | 85.2 ± 1.6 | 55.9 ± 2.0 | 84.8 ± 2.7 | 31.2 ± 2.3 | 69.9 ± 0.4 | 38.7 ± 1.2 | 68.4 ± 1.2 | 9.8 ± 3.5 |
| T=320 | 91.0 ± 0.4 | 74.2 ± 0.8 | 85.2 ± 0.8 | 60.9 ± 3.1 | 87.5 ± 0.0 | 64.1 ± 1.6 | 78.9 ± 3.1 | 52.3 ± 1.6 |
| T=80 (avg of last two) | 76.4 ± 2.5 | 48.4 ± 1.6 | 69.3 ± 2.5 | 18.4 ± 0.8 | 60.0 ± 1.8 | 31.2 ± 0.8 | 55.3 ± 1.4 | 7.4 ± 2.3 |

**Table 1.6 — YG (green/yellow), @ 4,096 resets: success rate (%), mean ± std over 2 eval seeds, n = 128 per seed per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (327K) | 77.0 ± 7.4 | 46.9 ± 3.1 | 30.9 ± 2.0 | 0.4 ± 0.4 | 77.0 ± 1.2 | 48.4 ± 8.6 | 32.4 ± 6.6 | 0.0 ± 0.0 |
| T=320 (1.31M) | 91.0 ± 0.4 | 74.2 ± 0.8 | 85.2 ± 0.8 | 60.9 ± 3.1 | 87.5 ± 0.0 | 64.1 ± 1.6 | 78.9 ± 3.1 | 52.3 ± 1.6 |

## Table 2 — tasks merged

Each cell averages the colour pair's two tasks (RB: red on blue + blue on red; YG: green on yellow +
yellow on green) on the same start poses, then mean ± std over the two eval seeds.

**Table 2 — success rate (%), the two tasks of each colour pair merged, mean ± std over 2 eval seeds, n = 2 tasks x 128 per seed per cell**

| Setting | RB<br>ID | RB<br>OOD | RB<br>cluttered | RB<br>stacked | YG<br>ID | YG<br>OOD | YG<br>cluttered | YG<br>stacked |
|---|---|---|---|---|---|---|---|---|
| **655K env steps** | | | | | | | | |
| T=80 | 72.5 ± 1.4 | 57.0 ± 2.7 | 69.9 ± 0.8 | 5.3 ± 1.0 | 60.0 ± 1.0 | 54.5 ± 1.4 | 60.7 ± 0.6 | 11.1 ± 1.4 |
| T=320 | 73.2 ± 2.9 | 48.2 ± 1.4 | 54.7 ± 0.4 | 1.0 ± 1.0 | 53.7 ± 2.1 | 32.2 ± 2.5 | 14.6 ± 1.8 | 0.0 ± 0.0 |
| **1.31M env steps** | | | | | | | | |
| T=80 (last, 1,310K) | 66.8 ± 2.0 | 44.7 ± 0.6 | 61.5 ± 1.8 | 8.4 ± 1.4 | 58.8 ± 0.2 | 32.4 ± 2.0 | 48.0 ± 2.0 | 5.3 ± 0.2 |
| T=80 (second-last, 1,147K) | 79.5 ± 1.8 | 62.3 ± 0.6 | 70.1 ± 1.0 | 10.9 ± 1.2 | 77.5 ± 0.6 | 47.3 ± 0.4 | 76.6 ± 2.0 | 20.5 ± 2.9 |
| T=320 | 77.5 ± 1.8 | 62.3 ± 0.6 | 78.5 ± 1.6 | 52.7 ± 1.6 | 89.3 ± 0.2 | 69.1 ± 1.2 | 82.0 ± 2.0 | 56.6 ± 0.8 |
| T=80 (avg of last two) | 73.1 ± 0.1 | 53.5 ± 0.6 | 65.8 ± 0.4 | 9.7 ± 1.3 | 68.2 ± 0.4 | 39.8 ± 1.2 | 62.3 ± 2.0 | 12.9 ± 1.6 |
| **@ 4,096 resets** | | | | | | | | |
| T=80 (327K) | 28.7 ± 5.7 | 24.0 ± 1.8 | 21.7 ± 0.6 | 1.8 ± 0.6 | 77.0 ± 4.3 | 47.7 ± 2.7 | 31.6 ± 4.3 | 0.2 ± 0.2 |
| T=320 (1.31M) | 77.5 ± 1.8 | 62.3 ± 0.6 | 78.5 ± 1.6 | 52.7 ± 1.6 | 89.3 ± 0.2 | 69.1 ± 1.2 | 82.0 ± 2.0 | 56.6 ± 0.8 |

## Appendix

<details><summary>A1. Eval seed 0 only (n = 128 per cell)</summary>

**Table A1.1 — RB (red/blue), 655K env steps: success rate (%), eval seed 0, n = 128 per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 | 70.3 | 46.9 | 71.1 | 9.4 | 71.9 | 61.7 | 70.3 | 3.1 |
| T=320 | 71.1 | 51.6 | 53.1 | 2.3 | 69.5 | 47.7 | 55.5 | 1.6 |

**Table A1.2 — RB (red/blue), 1.31M env steps: success rate (%), eval seed 0, n = 128 per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (last, 1,310K) | 78.1 | 50.0 | 67.2 | 4.7 | 51.6 | 40.6 | 52.3 | 9.4 |
| T=80 (second-last, 1,147K) | 82.0 | 71.1 | 75.0 | 10.2 | 80.5 | 54.7 | 67.2 | 9.4 |
| T=320 | 72.7 | 62.5 | 71.9 | 46.1 | 78.9 | 63.3 | 82.0 | 56.2 |
| T=80 (avg of last two) | 80.1 | 60.5 | 71.1 | 7.4 | 66.0 | 47.7 | 59.8 | 9.4 |

**Table A1.3 — RB (red/blue), @ 4,096 resets: success rate (%), eval seed 0, n = 128 per cell**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (327K) | 34.4 | 24.2 | 19.5 | 1.6 | 34.4 | 27.3 | 22.7 | 3.1 |
| T=320 (1.31M) | 72.7 | 62.5 | 71.9 | 46.1 | 78.9 | 63.3 | 82.0 | 56.2 |

**Table A1.4 — YG (green/yellow), 655K env steps: success rate (%), eval seed 0, n = 128 per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 | 64.1 | 55.5 | 68.0 | 12.5 | 57.8 | 50.8 | 52.3 | 7.0 |
| T=320 | 61.7 | 34.4 | 14.1 | 0.0 | 41.4 | 25.0 | 11.7 | 0.0 |

**Table A1.5 — YG (green/yellow), 1.31M env steps: success rate (%), eval seed 0, n = 128 per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (last, 1,310K) | 64.1 | 39.8 | 56.2 | 6.2 | 53.1 | 21.1 | 43.8 | 3.9 |
| T=80 (second-last, 1,147K) | 83.6 | 53.9 | 87.5 | 28.9 | 70.3 | 39.8 | 69.5 | 6.2 |
| T=320 | 91.4 | 73.4 | 85.9 | 64.1 | 87.5 | 62.5 | 82.0 | 50.8 |
| T=80 (avg of last two) | 73.8 | 46.9 | 71.9 | 17.6 | 61.7 | 30.5 | 56.6 | 5.1 |

**Table A1.6 — YG (green/yellow), @ 4,096 resets: success rate (%), eval seed 0, n = 128 per cell**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 (327K) | 69.5 | 50.0 | 28.9 | 0.0 | 75.8 | 39.8 | 25.8 | 0.0 |
| T=320 (1.31M) | 91.4 | 73.4 | 85.9 | 64.1 | 87.5 | 62.5 | 82.0 | 50.8 |

</details>

<details><summary>A2. Success rate and grasp rate per checkpoint, eval seeds pooled (one row per checkpoint)</summary>

### green/yellow

**655K env steps**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 SR | 60.5 | 56.2 | 68.4 | 14.1 | 59.4 | 52.7 | 53.1 | 8.2 |
| T=320 SR | 63.3 | 38.7 | 16.4 | 0.0 | 44.1 | 25.8 | 12.9 | 0.0 |
| T=80 grasp | 100.0 | 95.7 | 96.9 | 25.8 | 98.8 | 93.8 | 88.7 | 17.2 |
| T=320 grasp | 93.0 | 79.3 | 29.3 | 0.0 | 82.4 | 62.9 | 23.4 | 0.0 |

**1.31M env steps**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 SR | 67.6 | 41.0 | 53.9 | 5.5 | 50.0 | 23.8 | 42.2 | 5.1 |
| T=80 @ 1147K SR | 85.2 | 55.9 | 84.8 | 31.2 | 69.9 | 38.7 | 68.4 | 9.8 |
| T=320 SR | 91.0 | 74.2 | 85.2 | 60.9 | 87.5 | 64.1 | 78.9 | 52.3 |
| T=80 grasp | 95.3 | 80.5 | 73.8 | 12.1 | 83.6 | 73.4 | 71.5 | 12.9 |
| T=80 @ 1147K grasp | 98.0 | 88.7 | 95.7 | 51.2 | 96.5 | 88.3 | 88.7 | 22.7 |
| T=320 grasp | 100.0 | 98.0 | 94.9 | 73.4 | 97.7 | 83.6 | 87.1 | 63.3 |

**matched reset count (4,096 resets)**

| Setting | green on yellow<br>ID | green on yellow<br>OOD | green on yellow<br>cluttered | green on yellow<br>stacked | yellow on green<br>ID | yellow on green<br>OOD | yellow on green<br>cluttered | yellow on green<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 @ 327K SR | 77.0 | 46.9 | 30.9 | 0.4 | 77.0 | 48.4 | 32.4 | 0.0 |
| T=320 @ 1.31M SR | 91.0 | 74.2 | 85.2 | 60.9 | 87.5 | 64.1 | 78.9 | 52.3 |
| T=80 @ 327K grasp | 93.4 | 78.1 | 42.2 | 0.4 | 96.1 | 78.5 | 42.6 | 0.0 |
| T=320 @ 1.31M grasp | 100.0 | 98.0 | 94.9 | 73.4 | 97.7 | 83.6 | 87.1 | 63.3 |

### red/blue

**655K env steps**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 SR | 73.4 | 52.7 | 70.7 | 7.4 | 71.5 | 61.3 | 69.1 | 3.1 |
| T=320 SR | 73.8 | 52.7 | 54.3 | 1.2 | 72.7 | 43.8 | 55.1 | 0.8 |
| T=80 grasp | 99.6 | 99.6 | 96.9 | 21.1 | 99.6 | 99.6 | 93.8 | 6.6 |
| T=320 grasp | 94.1 | 88.3 | 81.6 | 3.5 | 95.7 | 88.3 | 84.8 | 2.7 |

**1.31M env steps**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 SR | 83.2 | 56.2 | 71.1 | 6.6 | 50.4 | 33.2 | 52.0 | 10.2 |
| T=80 @ 1147K SR | 85.9 | 69.5 | 76.6 | 12.9 | 73.0 | 55.1 | 63.7 | 9.0 |
| T=320 SR | 73.4 | 58.6 | 75.4 | 48.4 | 81.6 | 66.0 | 81.6 | 57.0 |
| T=80 grasp | 99.6 | 98.0 | 98.4 | 23.4 | 99.2 | 99.2 | 97.7 | 28.5 |
| T=80 @ 1147K grasp | 99.2 | 97.7 | 91.4 | 20.7 | 99.2 | 96.9 | 92.6 | 18.8 |
| T=320 grasp | 98.4 | 93.8 | 96.5 | 77.0 | 98.8 | 94.1 | 94.9 | 79.3 |

**matched reset count (4,096 resets)**

| Setting | red on blue<br>ID | red on blue<br>OOD | red on blue<br>cluttered | red on blue<br>stacked | blue on red<br>ID | blue on red<br>OOD | blue on red<br>cluttered | blue on red<br>stacked |
|---|---|---|---|---|---|---|---|---|
| T=80 @ 327K SR | 26.2 | 23.0 | 18.0 | 1.6 | 31.2 | 25.0 | 25.4 | 2.0 |
| T=320 @ 1.31M SR | 73.4 | 58.6 | 75.4 | 48.4 | 81.6 | 66.0 | 81.6 | 57.0 |
| T=80 @ 327K grasp | 94.9 | 80.9 | 66.8 | 5.1 | 94.1 | 94.1 | 78.1 | 16.4 |
| T=320 @ 1.31M grasp | 98.4 | 93.8 | 96.5 | 77.0 | 98.8 | 94.1 | 94.9 | 79.3 |

</details>
<details><summary>A3. Rollout vs training-time eval vs extra eval (success %)</summary>

### Rollout vs training-time eval vs extra eval

Same checkpoint, three measurements:
- **rollout**: the training rollouts of the last 163,840 env steps before the checkpoint
  (T=80: 32 episodes x 64 envs; T=320: 8 episodes x 4 segments x 64 envs), sampled actions
  (temperature 1.0); success counted only if the source cube was grasped in that segment.
  T=320 segments 2-4 start from the previous segment's state, so **rollout seg1** keeps only
  segment 1 (fresh reset), comparable to the evals. For T=80 every segment is a fresh start (`=`).
- **train**: the training-time eval at that step (`eval_success.csv`): fresh reset per episode,
  greedy actions (temperature 0), 4 episodes x 32 envs = 128 trials per task, ID and OOD.
- **extra**: the standalone eval of Table 1 / Appendix A (greedy, both eval seeds pooled), ID and OOD.
train and extra use the same policy and decoding but different start poses, so their gap is
sampling + start-pose variation; rollout vs the two evals adds sampled vs greedy decoding.

### green/yellow

| Setting | green on yellow<br>rollout | green on yellow<br>rollout seg1 | green on yellow<br>train ID | green on yellow<br>extra ID | green on yellow<br>train OOD | green on yellow<br>extra OOD | yellow on green<br>rollout | yellow on green<br>rollout seg1 | yellow on green<br>train ID | yellow on green<br>extra ID | yellow on green<br>train OOD | yellow on green<br>extra OOD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T=80 @ 655K | 80.2 | = | 58.6 | 60.5 | 55.5 | 56.2 | 74.5 | = | 64.1 | 59.4 | 43.8 | 52.7 |
| T=320 @ 655K | 26.0 | 50.0 | 57.8 | 63.3 | 40.6 | 38.7 | 21.1 | 45.3 | 36.7 | 44.1 | 25.0 | 25.8 |
| T=80 @ 1310K | 86.1 | = | 64.1 | 67.6 | 35.2 | 41.0 | 81.7 | = | 51.6 | 50.0 | 28.9 | 23.8 |
| T=80 @ 1147K | 90.1 | = | 91.4 | 85.2 | 57.0 | 55.9 | 81.2 | = | 71.9 | 69.9 | 45.3 | 38.7 |
| T=320 @ 1310K | 63.3 | 87.9 | 93.0 | 91.0 | 78.9 | 74.2 | 63.5 | 88.7 | 84.4 | 87.5 | 68.8 | 64.1 |
| T=80 @ 327K | 37.5 | = | 75.0 | 77.0 | 51.6 | 46.9 | 34.8 | = | 76.6 | 77.0 | 49.2 | 48.4 |

### red/blue

| Setting | red on blue<br>rollout | red on blue<br>rollout seg1 | red on blue<br>train ID | red on blue<br>extra ID | red on blue<br>train OOD | red on blue<br>extra OOD | blue on red<br>rollout | blue on red<br>rollout seg1 | blue on red<br>train ID | blue on red<br>extra ID | blue on red<br>train OOD | blue on red<br>extra OOD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T=80 @ 655K | 79.7 | = | 77.3 | 73.4 | 51.6 | 52.7 | 75.7 | = | 74.2 | 71.5 | 63.3 | 61.3 |
| T=320 @ 655K | 30.3 | 45.3 | 67.2 | 73.8 | 46.1 | 52.7 | 26.9 | 43.0 | 70.3 | 72.7 | 42.2 | 43.8 |
| T=80 @ 1310K | 77.5 | = | 84.4 | 83.2 | 50.8 | 56.2 | 67.7 | = | 45.3 | 50.4 | 38.3 | 33.2 |
| T=80 @ 1147K | 73.0 | = | 85.9 | 85.9 | 73.4 | 69.5 | 74.8 | = | 70.3 | 73.0 | 59.4 | 55.1 |
| T=320 @ 1310K | 49.0 | 85.2 | 80.5 | 73.4 | 57.0 | 58.6 | 47.3 | 81.6 | 86.7 | 81.6 | 67.2 | 66.0 |
| T=80 @ 327K | 18.3 | = | 34.4 | 26.2 | 26.6 | 23.0 | 39.4 | = | 27.3 | 31.2 | 24.2 | 25.0 |

### 為什麼 rollout 和 eval 的成功率不同

三種量法在**同一個 checkpoint、同一組權重**上，差在三件事：

| | 動作 | 起點 | 樣本 |
|---|---|---|---|
| rollout | **取樣**（溫度 1.0） | T=80：乾淨起點；T=320：第 2–4 段接續上一段的狀態 | 每 task 約 1,024 次（T=80）/ 512 次（T=320），跨 163,840 步、跨多次 PPO 更新 |
| train eval | **greedy**（溫度 0） | 乾淨起點 | 每 task 128 次，固定一組權重 |
| extra eval | **greedy**（溫度 0） | 乾淨起點，起始位置與 train eval 不同 | 每 task 128 次，固定一組權重 |

1. **起點不同（只影響 T=320）**：T=320 的第 2–4 段從上一段留下的狀態開始，兩個 cube 常被推得很近、歪倒或疊著，
   比乾淨起點難得多，所以 T=320 的整體 rollout 遠低於 eval。只看第 1 段（`rollout seg1`）就和 eval 接近，
   例如綠黃 T=320 @ 1.31M：rollout 63% → seg1 88%，eval 84–93%。
2. **取樣 vs greedy（兩種 T 都有）**：rollout 每步從動作分布抽樣，成功率反映整個分布；eval 每步取機率最高的
   動作，只走一條固定路線。
   - **早期**，policy 還不確定，抽樣常抽到差的動作 → **greedy 較高**（綠黃 T=80 @ 327K：rollout 35–38%，eval 70–77%）。
   - **後期**，分布已集中在好的動作上，抽樣很穩；但 greedy 只要在關鍵步（對準、放下）兩個候選動作機率接近、
     被一次小的 PPO 更新翻轉，整條路線就失敗 → **取樣較高、greedy 上下跳**
     （綠黃 T=80 @ 1.31M：rollout 82–86%，eval 51–64%；同一段時間 rollout 一直穩定在 0.84–0.87）。
3. **樣本與時間窗不同**：rollout 是 163,840 步內、跨多次權重更新的平均；eval 是單一權重、128 次的快照，
   95% 信賴區間約 ±8 點。所以 eval 的單點起伏較大。

**T=80 後期「rollout 上升、eval 下降」**：是兩個原因疊加，要分開看 ID 和 OOD。
(數字：extra eval 的結束狀態 vs 同期訓練 rollout 的結束狀態，各 256 / 2,048 次)

| | greedy ID 成功 | greedy ID「夾到又掉回桌面」 | greedy OOD 成功 | greedy OOD「從沒夾到」 | rollout（取樣）成功 | rollout「夾到又掉回桌面」 |
|---|---|---|---|---|---|---|
| 綠黃 T=80 @ 655K | 61% | 11% | 53% | 4% | 77% | 12% |
| 綠黃 T=80 @ 1.31M | 59% | **22%** | **30%** | **21%** | 84% | 10% |
| 紅藍 T=80 @ 655K | 71% | 10% | 54% | 0% | 78% | 12% |
| 紅藍 T=80 @ 1.31M | 65% | **14%** | **45%** | 2% | 73% | 12% |

1. **ID：greedy 解碼的問題**。在訓練分布上，取樣 rollout 的「夾到又掉」一直穩定在 10–12%，greedy 卻從 10–11%
   升到 14–22%；ID 成功率因此持平或小降。PPO 最佳化的是**取樣下**的期望回報，不保證機率最高的那個動作也好；
   某些步（例如夾爪開/合）兩個動作機率接近時，greedy 固定選錯就會鬆手掉落，取樣則平均掉這個風險。
2. **OOD：過度擬合訓練分布**。rollout 只會遇到訓練的 ID 位置，量不到泛化；greedy OOD 成功率大幅下降
   （綠黃 53% → 30%，「從沒夾到」4% → 21%），代表 policy 越來越專精於訓練網格，對網格外的位置越來越差。
   這部分不是解碼造成的，換成取樣評估也不會消失。

所以 T=80 的 eval 下降（尤其 ID+OOD 平均）大半來自 OOD 的泛化變差，小部分來自 greedy 在 ID 上的脆弱；
rollout 上升只代表**在訓練分布上、用取樣時**變好。對照：綠黃 T=320 @ 1.31M 的 greedy OOD 是 63–73%，沒有這個退化。

**train eval vs extra eval**：兩者都是 greedy、都從乾淨起點開始，只差在起始位置；多數差距在 7 點以內，
在抽樣誤差範圍內，互相印證。

**怎麼用**：比較不同設定的最終能力看 eval（固定權重、乾淨起點、可對齊）；看學習進度與穩定性看 rollout
（T=320 用 `rollout seg1`）。T=80 後期 greedy eval 的起伏不代表 policy 退步，報告時建議附上相鄰評估點或 rollout。

</details>

## Eval status

| Eval dir | Status |
|---|---|
| `gy_T320_1310K` | s0: complete; s1: complete (`offline-run-20261118_162756-xtj3qs33`; 1 other run(s) in this dir ignored) |
| `gy_T320_655K` | s0: complete; s1: complete |
| `gy_T80_1147K` | s0: complete; s1: complete |
| `gy_T80_1310K` | s0: complete; s1: complete |
| `gy_T80_327K` | s0: complete; s1: complete |
| `gy_T80_655K` | s0: complete; s1: complete |
| `rb_T320_1310K` | s0: complete; s1: complete |
| `rb_T320_655K` | s0: complete; s1: complete |
| `rb_T80_1147K` | s0: complete; s1: complete (`offline-run-20261118_180142-xr9igkwk`; 1 other run(s) in this dir ignored) |
| `rb_T80_1310K` | s0: complete; s1: complete |
| `rb_T80_327K` | s0: complete; s1: complete |
| `rb_T80_655K` | s0: complete; s1: complete (`offline-run-20261118_175140-bpah0c34`; 1 other run(s) in this dir ignored) |
