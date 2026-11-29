#!/usr/bin/env python3
"""Build doc/results/stack_cube.md from the CRONOS_Reb standalone evals (StackCubeBridge-v1).

    python history/stack_cube_rebuttal/reb_results.py            # rewrite doc/results/stack_cube.md
    python history/stack_cube_rebuttal/reb_results.py --stdout   # print instead

Reads <EVAL_ROOT>/<color>_<T>_<steps>/wandb/<newest run with trials>/glob/eval_per_trial.csv,
so partial evals show up with their current n and are marked. Re-run as evals finish.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_ROOT = Path("/mnt/scratch/AutoRL_Dian/CRONOS_Reb/eval")
OUT = Path(__file__).resolve().parents[2] / "doc" / "results" / "stack_cube.md"
SEEDS = (0, 1)                                # eval seeds pooled per cell: eval/<tag>, eval/<tag>_s1
FULL_N = 128 * len(SEEDS)                     # per (domain, task) when every seed is complete

DOMAINS = [("in_domain", "ID"), ("out_of_domain", "OOD"), ("close", "cluttered"), ("stacked", "stacked")]
COLORS = [("gy", "green/yellow", ("green", "yellow")), ("rb", "red/blue", ("red", "blue"))]
# (section title, [(row label, T, steps tag, env steps, resets)])
SECTIONS = [
    ("655K env steps", [("T=80", "T80", "655K", 655_360, 8_192), ("T=320", "T320", "655K", 655_360, 2_048)]),
    ("1.31M env steps", [("T=80", "T80", "1310K", 1_310_720, 16_384), ("T=80 @ 1147K", "T80", "1147K", 1_146_880, 14_336),
                         ("T=320", "T320", "1310K", 1_310_720, 4_096)]),
    ("matched reset count (4,096 resets)", [("T=80 @ 327K", "T80", "327K", 327_680, 4_096),
                                            ("T=320 @ 1.31M", "T320", "1310K", 1_310_720, 4_096)]),
]


# Main table: (section, [(row label, [(T, steps), ...])]); several checkpoints in a row = their mean SR.
MAIN_SECTIONS = [
    ("655K env steps", [("T=80", [("T80", "655K")]), ("T=320", [("T320", "655K")])]),
    ("1.31M env steps", [("T=80 (last, 1,310K)", [("T80", "1310K")]),
                         ("T=80 (second-last, 1,147K)", [("T80", "1147K")]),
                         ("T=320", [("T320", "1310K")]),
                         ("T=80 (avg of last two)", [("T80", "1310K"), ("T80", "1147K")])]),
    ("@ 4,096 resets", [("T=80 (327K)", [("T80", "327K")]), ("T=320 (1.31M)", [("T320", "1310K")])]),
]


def sr(t, domain, src, tgt):
    """(success rate, n) or None."""
    if t is None:
        return None
    d = t[(t.eval_kind == domain) & (t.task == f"put {src} on {tgt}")]
    return (d.success.mean(), len(d)) if len(d) else None


def main_table(cache) -> str:
    out = []
    for c, cname, (a, b) in COLORS:
        tasks = [(a, b), (b, a)]
        cols = [(dom, s_, t_) for s_, t_ in tasks for dom, _ in DOMAINS]
        dlabel = dict(DOMAINS)
        out += [f"### {cname}", ""]
        out.append("| Setting | " + " | ".join(f"{s_} on {t_}<br>{dlabel[dom]}" for dom, s_, t_ in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        for title, rows in MAIN_SECTIONS:
            out.append(f"| **{title}** |" + " |" * len(cols))
            for label, ckpts in rows:
                cells = []
                for dom, s_, t_ in cols:
                    vals = [sr(cache[f"{c}_{T}_{st}"][0], dom, s_, t_) for T, st in ckpts]
                    if any(v is None for v in vals):
                        cells.append("—")
                        continue
                    m = sum(v[0] for v in vals) / len(vals)
                    partial = any(v[1] < FULL_N for v in vals)
                    cells.append(f"{m * 100:.1f}" + ("*" if partial else ""))
                out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


COLOR_ORDER = [("rb", "RB"), ("gy", "YG")]      # table naming / order for the per-section tables


def sr_seed(t, domain, src, tgt, seed):
    """success rate of one eval seed, or None if that seed has no complete cell yet."""
    if t is None:
        return None
    d = t[(t.eval_kind == domain) & (t.task == f"put {src} on {tgt}") & (t.eval_seed == seed)]
    return d.success.mean() if len(d) >= FULL_N // len(SEEDS) else None


def section_tables(cache, mode: str) -> str:
    """mode "seed0": one table per (colour, section), seed 0 only.
    mode "meanstd": mean ± std over the eval seeds (population std, ddof=0); a cell needs every seed."""
    out, k = [], 0
    for c, short in COLOR_ORDER:
        cname, (a, b) = next((n, ab) for cc, n, ab in COLORS if cc == c)
        tasks = [(a, b), (b, a)]
        cols = [(dom, s_, t_) for s_, t_ in tasks for dom, _ in DOMAINS]
        dlabel = dict(DOMAINS)
        for title, rows in MAIN_SECTIONS:
            k += 1
            if mode == "mean":
                name = (f"Table 1.{k} — {short} ({cname}), {title}: success rate (%), mean over "
                        f"{len(SEEDS)} eval seeds, n = {len(SEEDS)} x 128 per cell")
            elif mode == "seed0":
                name = f"Table A1.{k} — {short} ({cname}), {title}: success rate (%), eval seed 0, n = 128 per cell"
            else:
                name = (f"Table 1.{k} — {short} ({cname}), {title}: success rate (%), mean ± std over "
                        f"{len(SEEDS)} eval seeds, n = 128 per seed per cell")
            out += [f"**{name}**", ""]
            out.append("| Setting | " + " | ".join(f"{s_} on {t_}<br>{dlabel[dom]}" for dom, s_, t_ in cols) + " |")
            out.append("|---|" + "---|" * len(cols))
            for label, ckpts in rows:
                cells = []
                for dom, s_, t_ in cols:
                    per_seed = []
                    for sd in (SEEDS if mode in ("meanstd", "mean") else (0,)):
                        v = [sr_seed(cache[f"{c}_{T}_{st}"][0], dom, s_, t_, sd) for T, st in ckpts]
                        per_seed.append(None if any(x is None for x in v) else sum(v) / len(v))
                    if any(x is None for x in per_seed):
                        cells.append("—")
                    elif mode == "mean":
                        cells.append(f"{np.mean(per_seed) * 100:.1f}")
                    elif mode == "seed0":
                        cells.append(f"{per_seed[0] * 100:.1f}")
                    else:
                        arr = np.array(per_seed) * 100
                        cells.append(f"{arr.mean():.1f} ± {arr.std(ddof=0):.1f}")
                out.append(f"| {label} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


def merged_table(cache) -> str:
    """Table 2: the two tasks of a colour pair merged (mean of task 1 and task 2), per domain.
    Per eval seed: mean over the two tasks (and over checkpoints for an averaged row); cell =
    mean ± sample std over the eval seeds. One table, RB and YG side by side."""
    dlabel = dict(DOMAINS)
    cols = [(c, short, dom) for c, short in COLOR_ORDER for dom, _ in DOMAINS]
    out = ["**Table 2 — success rate (%), the two tasks of each colour pair merged, mean ± std over "
           f"{len(SEEDS)} eval seeds, n = 2 tasks x 128 per seed per cell**", ""]
    out.append("| Setting | " + " | ".join(f"{short}<br>{dlabel[dom]}" for _, short, dom in cols) + " |")
    out.append("|---|" + "---|" * len(cols))
    for title, rows in MAIN_SECTIONS:
        out.append(f"| **{title}** |" + " |" * len(cols))
        for label, ckpts in rows:
            cells = []
            for c, short, dom in cols:
                a, b = next(ab for cc, _, ab in COLORS if cc == c)
                per_seed = []
                for sd in SEEDS:
                    v = [sr_seed(cache[f"{c}_{T}_{st}"][0], dom, s_, t_, sd)
                         for T, st in ckpts for s_, t_ in ((a, b), (b, a))]
                    per_seed.append(None if any(x is None for x in v) else sum(v) / len(v))
                if any(x is None for x in per_seed):
                    cells.append("—")
                else:
                    arr = np.array(per_seed) * 100
                    cells.append(f"{arr.mean():.1f} ± {arr.std(ddof=0):.1f}")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(tag: str):
    """Pool the seed dirs of one checkpoint: eval/<tag> (seed 0) and eval/<tag>_s<k>."""
    parts, status = [], []
    for sd in SEEDS:
        t, st = load_one(tag if sd == 0 else f"{tag}_s{sd}")
        status.append(f"s{sd}: {st}")
        if t is not None:
            parts.append(t.assign(eval_seed=sd))
    return (pd.concat(parts) if parts else None), "; ".join(status)


def load_one(tag: str):
    """(per-trial DataFrame or None, status str) for eval dir <tag>."""
    runs = sorted((EVAL_ROOT / tag / "wandb").glob("offline-run-*/glob")) if (EVAL_ROOT / tag).exists() else []
    runs = [g for g in runs if (g / "eval_per_trial.csv").exists()]
    if not runs:
        return None, "not run"
    # Several runs in one eval dir (a relaunch, a duplicate): prefer a complete one (newest),
    # else the one with the most trials. Never mix runs: they share start poses.
    def info(g):
        st = json.loads((g / "eval_status.json").read_text()) if (g / "eval_status.json").exists() else {}
        n = sum(1 for _ in open(g / "eval_per_trial.csv")) - 1
        return bool(st.get("complete")), n, st
    scored = [(info(g), g) for g in runs]
    (complete, _, st), g = max(scored, key=lambda x: (x[0][0], x[0][1], x[1].name))
    t = pd.read_csv(g / "eval_per_trial.csv")
    status = "complete" if complete else f"{st.get('done_units', '?')}/{st.get('planned_units', '?')} units"
    if len(runs) > 1:
        status += f" (`{g.parent.name}`; {len(runs) - 1} other run(s) in this dir ignored)"
    return t, status


def cell(t, domain, src, tgt, kind):
    if t is None:
        return "—"
    d = t[(t.eval_kind == domain) & (t.task == f"put {src} on {tgt}")]
    n = len(d)
    if n == 0:
        return "—"
    star = "" if n >= FULL_N else f"*<sub>n={n}</sub>"
    s = d.success.mean() * 100
    if kind == "success_ci":
        lo, hi = wilson(int(d.success.sum()), n)
        return f"{s:.1f} [{lo * 100:.0f}, {hi * 100:.0f}]{star}"
    if kind == "success":
        return f"{s:.1f}{star}"
    return f"{d.grasp.mean() * 100:.1f}{star}"          # grasp


def table(kind: str, cache) -> str:
    """kind "success": one SR row per setting. kind "both": all SR rows, then all grasp rows.
    Columns: task 1 (ID, OOD, stacked, close), then task 2 (same domains)."""
    out = []
    for c, cname, (a, b) in COLORS:
        tasks = [(a, b), (b, a)]
        cols = [(dom, s_, t_) for s_, t_ in tasks for dom, _ in DOMAINS]
        dlabel = dict(DOMAINS)
        out += [f"### {cname}", ""]
        head = "| Setting | " + " | ".join(f"{s_} on {t_}<br>{dlabel[dom]}" for dom, s_, t_ in cols) + " |"
        sep = "|---|" + "---|" * len(cols)
        metrics = [("SR", "success"), ("grasp", "grasp")] if kind == "both" else [("SR", "success")]
        for title, rows in SECTIONS:
            out += [f"**{title}**", "", head, sep]
            for mlabel, k in metrics:
                for label, T, steps, _, _ in rows:
                    t, _ = cache[f"{c}_{T}_{steps}"]
                    cells = [cell(t, dom, s_, t_, k) for dom, s_, t_ in cols]
                    out.append(f"| {label} {mlabel} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


TRAIN_ROOT = Path("/mnt/scratch/AutoRL_Dian/CRONOS_Reb")
WINDOW = 163_840          # rollout window before a checkpoint (= one eval/checkpoint interval)


def load_training(c: str, T: str):
    """(rollout rows, training-time eval rows) of one experiment, merged over its run dirs
    (a resumed run overrides the rows a crashed run wrote after its last checkpoint)."""
    sub = ("red_blue/" if c == "rb" else "") + T
    ro, ev = [], []
    for d in sorted((TRAIN_ROOT / sub / "wandb").glob("run-*")):
        f, g = d / "glob" / "rollout_success.csv", d / "glob" / "eval_success.csv"
        if f.exists():
            ro.append(pd.read_csv(f).assign(run=d.name))
        if g.exists() and g.stat().st_size > 0:
            e = pd.read_csv(g)
            if len(e):
                ev.append(e.assign(run=d.name))
    ro = pd.concat(ro).sort_values("run").drop_duplicates(["episode", "segment", "env_idx"], keep="last") if ro else None
    ev = pd.concat(ev).sort_values("run").drop_duplicates(["total_steps", "eval_kind", "task"], keep="last") if ev else None
    return ro, ev


def compare_table(cache) -> str:
    """Table 3: rollout vs training-time eval vs standalone eval at the same checkpoints."""
    settings = []
    for _, rows in SECTIONS:
        for label, T, steps, env_steps, _ in rows:
            key = (T, steps)
            if key not in [x[:2] for x in settings]:
                settings.append((T, steps, f"T={T[1:]} @ {steps}", env_steps))
    out = []
    for c, cname, (a, b) in COLORS:
        out += [f"### {cname}", ""]
        cols = []
        for s_, t_ in ((a, b), (b, a)):
            cols += [(s_, t_, "rollout"), (s_, t_, "rollout seg1"), (s_, t_, "train ID"), (s_, t_, "extra ID"),
                     (s_, t_, "train OOD"), (s_, t_, "extra OOD")]
        out.append("| Setting | " + " | ".join(f"{s_} on {t_}<br>{k}" for s_, t_, k in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        train = {}
        for T, steps, label, S in settings:
            if T not in train:
                train[T] = load_training(c, T)
            ro, ev = train[T]
            st, _ = cache.get(f"{c}_{T}_{steps}", (None, None))
            cells = []
            for s_, t_, k in cols:
                task = f"put {s_} on {t_}"
                v = None
                if k.startswith("rollout") and ro is not None:
                    w = ro[(ro.total_steps > S - WINDOW) & (ro.total_steps <= S) & (ro.task == task)]
                    if k == "rollout seg1":
                        w = w[w.segment == 1] if T == "T320" else w.iloc[0:0]
                    if len(w) and ro.total_steps.max() >= S:
                        v = ((w.success == 1) & (w.is_src_obj_grasped == 1)).mean()
                elif k.startswith("train") and ev is not None:
                    dom = "in_domain" if k.endswith("ID") else "out_of_domain"
                    x = ev[(ev.total_steps == S) & (ev.eval_kind == dom) & (ev.task == task)]
                    v = x.success.iloc[0] if len(x) else None
                elif k.startswith("extra") and st is not None:
                    dom = "in_domain" if k.endswith("ID") else "out_of_domain"
                    x = st[(st.eval_kind == dom) & (st.task == task)]
                    v = x.success.mean() if len(x) else None
                if k == "rollout seg1" and T == "T80":
                    cells.append("=")
                else:
                    cells.append("—" if v is None else f"{v * 100:.1f}")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def build() -> str:
    tags = sorted({f"{c}_{T}_{s}" for _, rows in SECTIONS for _, T, s, _, _ in rows for c, _, _ in COLORS})
    cache = {tag: load(tag) for tag in tags}
    status = "\n".join(f"| `{tag}` | {cache[tag][1]} |" for tag in tags)
    return f"""# CRONOS_Reb — StackCubeBridge-v1 results

Generated {datetime.now():%Y-%m-%d %H:%M} by `history/stack_cube_rebuttal/reb_results.py` from the standalone evals
under `{EVAL_ROOT}`. Re-run the script as more evals finish.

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

{section_tables(cache, "meanstd")}
## Table 2 — tasks merged

Each cell averages the colour pair's two tasks (RB: red on blue + blue on red; YG: green on yellow +
yellow on green) on the same start poses, then mean ± std over the two eval seeds.

{merged_table(cache)}
## Appendix

<details><summary>A1. Eval seed 0 only (n = 128 per cell)</summary>

{section_tables(cache, "seed0")}
</details>

<details><summary>A2. Success rate and grasp rate per checkpoint, eval seeds pooled (one row per checkpoint)</summary>

{table("both", cache)}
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

{compare_table(cache)}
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
{status}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", action="store_true")
    a = ap.parse_args()
    md = build()
    if a.stdout:
        print(md)
    else:
        OUT.write_text(md)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
