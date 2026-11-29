"""CRONOS — compare Qwen's reset verdicts with the position-based HSR rules.

Joins `<sweep-dir>/labels.csv` (from `hsr_position_sweep.py`) with one or more
`<sweep-dir>/vlm/*.jsonl` (from `hsr_vlm_judge.py`) and writes, per JSONL:

    metrics/<name>__summary.csv     P / R / F1 / acc vs each ground truth, overall
                                    and split by target kind, group, visibility
    metrics/<name>__disagree.csv    every probe where VLM != low_z (for viewing)
    metrics/<name>__heatmap.png     over the (place_x, place_y) grid:
                                    low_z rate | aabb rate | VLM need_reset rate | disagreement
    metrics/summary.md              one table across all JSONLs

Ground truths:
    low_z        the rule every HSR run used (task obj/recep z < 0.7)
    aabb         workspace box (bounds given to the sweep)
    low_z|aabb   either
    invisible    task obj or recep has 0 visible pixels (camera-side truth)

Usage::

    python history/hsr_vlm/hsr_vlm_metrics.py --sweep-dir /path/to/sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GTS = ["low_z", "aabb", "low_z|aabb", "invisible"]


def prf(gt: pd.Series, pred: pd.Series) -> dict:
    gt, pred = gt.astype(bool), pred.astype(bool)
    tp = int((gt & pred).sum()); fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum()); tn = int((~gt & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return dict(n=len(gt), pos=int(gt.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=p, recall=r, f1=f1, acc=(tp + tn) / max(len(gt), 1),
                fpr=fp / (fp + tn) if fp + tn else float("nan"))


def load(sweep: Path, jsonl: Path) -> pd.DataFrame:
    lab = pd.read_csv(sweep / "labels.csv")
    lab["low_z|aabb"] = (lab.low_z | lab.aabb).astype(int)
    lab["invisible"] = ((lab.obj_px == 0) | (lab.recep_px == 0)).astype(int)
    lab["visibility"] = np.where(lab.target_px == 0, "target_invisible", "target_visible")
    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    v = pd.DataFrame(rows)[["probe_id", "need_reset", "sec_per_image"]]
    df = lab.merge(v, on="probe_id", how="inner")
    df["parse_fail"] = df.need_reset.isna()
    df["vlm"] = df.need_reset.fillna(False).astype(bool)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for gt in GTS:
        out.append({"gt": gt, "split": "all", "value": "all", **prf(df[gt], df.vlm)})
        for col in ("target_kind", "group_name", "visibility"):
            for val, sub in df.groupby(col):
                out.append({"gt": gt, "split": col, "value": val, **prf(sub[gt], sub.vlm)})
    return pd.DataFrame(out)


def heatmap(df: pd.DataFrame, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = df.assign(disagree=(df.vlm != df.low_z.astype(bool)).astype(int),
                   vlm_i=df.vlm.astype(int))
    panels = [("low_z", "low_z rate"), ("aabb", "aabb rate"),
              ("vlm_i", "VLM need_reset rate"), ("disagree", "VLM ≠ low_z")]
    kinds = sorted(df.target_kind.unique())
    fig, axes = plt.subplots(len(kinds), len(panels), figsize=(4.2 * len(panels), 3.8 * len(kinds)),
                             squeeze=False, constrained_layout=True)
    for i, k in enumerate(kinds):
        sub = df[df.target_kind == k]
        for j, (col, name) in enumerate(panels):
            piv = sub.pivot_table(index="place_y", columns="place_x", values=col, aggfunc="mean")
            ax = axes[i][j]
            im = ax.imshow(piv.values, origin="lower", vmin=0, vmax=1, cmap="viridis",
                           extent=[piv.columns.min(), piv.columns.max(),
                                   piv.index.min(), piv.index.max()], aspect="auto")
            ax.set_title(f"{k}: {name}", fontsize=10)
            ax.set_xlabel("place x (m)"); ax.set_ylabel("place y (m)")
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep-dir", type=Path, required=True)
    p.add_argument("--jsonl", type=Path, nargs="*", default=None,
                   help="default: every <sweep-dir>/vlm/*.jsonl")
    args = p.parse_args()
    files = args.jsonl or sorted((args.sweep_dir / "vlm").glob("*.jsonl"))
    mdir = args.sweep_dir / "metrics"
    mdir.mkdir(exist_ok=True)

    md = ["| run | n | parse fail | s/img | GT | pos | P | R | F1 | FPR |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for f in files:
        name = f.stem
        df = load(args.sweep_dir, f)
        s = summarize(df)
        s.to_csv(mdir / f"{name}__summary.csv", index=False)
        cols = ["probe_id", "image", "group_name", "target_kind", "task", "place_x", "place_y",
                "target_x", "target_y", "target_z", "low_z", "aabb", "obj_px", "recep_px", "vlm"]
        df[df.vlm != df.low_z.astype(bool)][cols].to_csv(mdir / f"{name}__disagree.csv", index=False)
        heatmap(df, mdir / f"{name}__heatmap.png", name)
        for gt in GTS:
            r = s[(s["gt"] == gt) & (s["split"] == "all")].iloc[0]
            md.append(f"| {name} | {r.n} | {int(df.parse_fail.sum())} | "
                      f"{df.sec_per_image.mean():.2f} | {gt} | {r.pos} | {r.precision:.3f} | "
                      f"{r.recall:.3f} | {r.f1:.3f} | {r.fpr:.3f} |")
        print(f"[{name}] n={len(df)} parse_fail={int(df.parse_fail.sum())}")
    (mdir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
