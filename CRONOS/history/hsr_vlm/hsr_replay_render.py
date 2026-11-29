"""CRONOS — re-render training HSR check points with the arm at home. No policy, no rollout.

For every (run, episode, segment) boundary recorded in a training run's
`segment_pose.csv` (phase=end, i.e. the state HSR checked, before any reset),
this tool puts every object and receptacle of all 64 envs back at the recorded
pose (position + quaternion), leaves the robot at its home pose (what EER does
at every boundary), and renders the policy camera. No physics step is taken
between placing and rendering, so the scene is exactly the recorded one minus
the arm.

Pairs 1:1 with `hsr_vlm/train_v1` (same probe_id): train_v1 = the frame the
policy left behind (arm wherever it was), this = the same object state with the
arm at home. As a self-check the `low_z` / `workspace_aabb` verdicts are
recomputed in the sim after placement and must equal the training labels.

Usage::

    cd CRONOS
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python history/hsr_vlm/hsr_replay_render.py \\
        --train-dir /mnt/scratch/AutoRL_Dian/CRONOS/hsr_vlm/train_v1 \\
        --out-dir /mnt/scratch/AutoRL_Dian/CRONOS/hsr_vlm/replay_v1 \\
        /mnt/scratch/AutoRL_Dian/CRONOS/HSR/wandb/run-* /mnt/scratch/AutoRL_Dian/CRONOS/noep/wandb/run-*

Outputs: <out>/images/<run>/ep{E}_seg{S}_env{i}.png and <out>/labels.csv (the
train_v1 columns + replay_low_z / replay_aabb / obj_px / recep_px). Re-running
skips boundaries whose 64 PNGs already exist.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hsr_position_sweep import make_env_args, masked_set_pose  # noqa: E402

CRONOS_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = CRONOS_DIR / "configs" / "four_group_sequential_2x2.yaml"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--train-dir", type=Path, required=True,
                   help="hsr_vlm/train_v1 (labels.csv gives probe ids, tasks, labels)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="the training YAML (groups of 16 envs, same order as training)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--obj-set", default="rand")
    p.add_argument("--low-z", type=float, default=0.7)
    p.add_argument("--aabb-x", type=float, nargs=2, default=(-0.34, 0.01))
    p.add_argument("--aabb-y", type=float, nargs=2, default=(-0.27, 0.30))
    p.add_argument("--aabb-z", type=float, nargs=2, default=(0.7, 1.2))
    p.add_argument("--max-batches", type=int, default=0, help="0 = all (smoke tests)")
    p.add_argument("runs", nargs="+", type=Path, help="wandb run dirs (run-*-<id>)")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    import imageio.v3 as iio

    import envs.bridge_multi  # noqa: F401
    from envs.config import get_group_starts, load_cronos_config
    from envs.suite import TaskSuite
    from envs.unsuitable import LowZDetector, WorkspaceAABBDetector
    from envs.wrapper import CronosWrapper

    with open(args.train_dir / "labels.csv", newline="") as f:
        rd = csv.DictReader(f)
        lab_cols = rd.fieldnames
        lab_idx = {(r["run"], int(r["episode"]), int(r["segment"]), int(r["env"])): r for r in rd}

    cfg = load_cronos_config(args.config)
    groups = cfg.groups
    starts = get_group_starts(groups)
    n_envs = starts[-1]
    env_n = max(len(g.obj) for g in groups)
    env_m = max(len(g.recep) for g in groups)
    device = torch.device("cuda:0")
    env = CronosWrapper(make_env_args(args, n_envs, env_n, env_m), None, TaskSuite(), device=device)
    env.set_group_specs(groups)
    uw = env.env.unwrapped
    low_z = LowZDetector()
    low_z.z_threshold = args.low_z
    aabb = WorkspaceAABBDetector(x=args.aabb_x, y=args.aabb_y, z=args.aabb_z)
    cam = uw.rgb_camera_name
    actors = {**uw.objs_carrot, **uw.objs_plate}

    out = args.out_dir
    (out / "images").mkdir(parents=True, exist_ok=True)
    csv_path = out / "labels.csv"
    new_file = not csv_path.exists()
    done_rows = set()
    if not new_file:
        with open(csv_path, newline="") as f:
            done_rows = {r["probe_id"] for r in csv.DictReader(f)}
    fh = open(csv_path, "a", newline="")
    cols = list(lab_cols) + ["train_image", "replay_low_z", "replay_aabb",
                                "replay_obj_z", "replay_recep_z", "obj_px", "recep_px"]
    writer = csv.DictWriter(fh, fieldnames=cols)
    if new_file:
        writer.writeheader()

    # all boundaries to render
    jobs = []
    for run_dir in args.runs:
        rid = run_dir.name.split("-")[-1]
        by_b = defaultdict(list)
        with open(run_dir / "glob" / "segment_pose.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["phase"] == "end" and r["actor_kind"] != "gripper":
                    by_b[(int(r["episode"]), int(r["segment"]))].append(r)
        for (ep, seg), g in sorted(by_b.items()):
            jobs.append((rid, ep, seg, g))
    if args.max_batches:
        jobs = jobs[:args.max_batches]
    print(f"[plan] {len(jobs)} boundaries x {n_envs} envs from {len(args.runs)} runs")

    n_mismatch = 0
    t_all = time.time()
    for bi, (rid, ep, seg, g) in enumerate(jobs):
        pids = [f"{rid}_ep{ep}_seg{seg}_env{e}" for e in range(n_envs)]
        if all(p in done_rows for p in pids):
            continue
        t0 = time.time()
        torch.manual_seed(args.seed)
        env.reset(same_init=True)          # clean scene, robot at home, correct groups/background

        rows = [lab_idx[(rid, ep, seg, e)] for e in range(n_envs)]
        env.set_task([r["obj_name"] for r in rows], [r["recep_name"] for r in rows])

        # every recorded actor back to its recorded pose (grouped per actor, masked per env)
        per_actor = defaultdict(list)
        for r in g:
            per_actor[r["model_name"]].append(r)
        for name, ga in per_actor.items():
            if name not in actors:
                raise KeyError(f"{name} not in sim actors")
            ga.sort(key=lambda r: int(r["env"]))       # masked set_pose expects env order
            ids = [int(r["env"]) for r in ga]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} appears twice in one env at {rid} ep{ep} seg{seg}")
            pp = torch.tensor([[float(r[k]) for k in ("px", "py", "pz")] for r in ga],
                              dtype=torch.float32, device=device)
            qq = torch.tensor([[float(r[k]) for k in ("qw", "qx", "qy", "qz")] for r in ga],
                              dtype=torch.float32, device=device)
            masked_set_pose(actors[name], ids, pp, qq)
        uw.scene._gpu_apply_all()
        uw.scene._gpu_fetch_all()

        info = uw.get_info()                # evaluate() -> obj/recep positions for detectors
        obs = uw.get_obs(info)
        rgb = obs["sensor_data"][cam]["rgb"].to(torch.uint8).cpu().numpy()
        seg_img = obs["sensor_data"][cam]["segmentation"][..., 0]
        lz = low_z.per_actor_class(uw)["any"].cpu().numpy()
        ab = aabb.per_actor_class(uw)["any"].cpu().numpy()
        oz = uw.get_obj_pos()[:, 2].cpu().numpy()
        rz = uw.get_recep_pos()[:, 2].cpu().numpy()

        def px(acts):
            return [int((seg_img[e] == int(a._objs[0].per_scene_id)).sum().item())
                    for e, a in enumerate(acts)]
        opx, rpx = px(uw.get_carrot_actors()), px(uw.get_plate_actors())

        (out / "images" / rid).mkdir(parents=True, exist_ok=True)
        for e, r in enumerate(rows):
            img_rel = f"images/{rid}/ep{ep}_seg{seg}_env{e}.png"
            iio.imwrite(out / img_rel, rgb[e])
            d = dict(r)
            d.update(run=rid, episode=ep, segment=seg, env=e, probe_id=pids[e], image=img_rel,
                     train_image=str(args.train_dir / r["image"]),
                     replay_low_z=int(lz[e]), replay_aabb=int(ab[e]),
                     replay_obj_z=round(float(oz[e]), 4), replay_recep_z=round(float(rz[e]), 4),
                     obj_px=opx[e], recep_px=rpx[e])
            writer.writerow(d)
            n_mismatch += int(int(lz[e]) != int(r["low_z"])) + int(int(ab[e]) != int(r["aabb"]))
        fh.flush()
        print(f"[{bi + 1}/{len(jobs)}] {rid} ep{ep} seg{seg}  {time.time() - t0:.1f}s  "
              f"low_z={int(lz.sum())} aabb={int(ab.sum())}  label mismatches so far={n_mismatch}",
              flush=True)

    fh.close()
    env.env.close()
    print(f"[done] {csv_path}  ({time.time() - t_all:.0f}s)  label mismatches={n_mismatch}")


if __name__ == "__main__":
    main()
