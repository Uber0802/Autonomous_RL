"""CRONOS — HSR position sweep: place actors on a grid, keep the photo + the
position-based HSR verdict for every placement. No policy, no rollout.

For each probe (one actor of the current task moved to one (x, y) point) the
tool:

1. resets the batch to a clean layout (seeded, so it is reproducible),
2. sets every env's task so the moved actor is task-relevant (the `low_z`
   detector only looks at the task's obj + recep, see `envs/unsuitable.py`),
3. drops the actor at (x, y, z_rest + --lift) with a masked `set_pose` (same
   trick as `BasePickPlace.reset_unsuitable_envs`), lets physics settle for
   --settle seconds and puts the arm back where it was,
4. renders the 3rd-view camera (green-screened, i.e. exactly what the policy
   sees) and the segmentation,
5. evaluates the position rules on the SETTLED pose — `low_z` (the rule every
   HSR run used) and `workspace_aabb` (bounds from --aabb-*) — and counts how
   many pixels of the task obj / recep are visible,
6. writes one PNG per env and one row per env in `labels.csv`.

The 64 envs of a batch each take a different probe, so a batch is 64 probes.
Probes are split per YAML group (each group has its own objects/background):
group g's probe list is (actor slot) x (grid point), dealt out over that
group's envs.

Outputs (under --out-dir)::

    images/<probe_id>.png    640x480 RGB, what the policy camera sees
    labels.csv               one row per probe (columns: see `ROW_KEYS`)
    sweep_config.json        the arguments + grid, for provenance

`labels.csv` + `images/` are the input of `history/hsr_vlm/hsr_vlm_judge.py`.

Usage::

    cd CRONOS
    # smoke test (2 batches, 4 envs per group):
    CUDA_VISIBLE_DEVICES=0 python history/hsr_vlm/hsr_position_sweep.py \\
        --out-dir /path/to/sweep_smoke --envs-per-group 4 --max-batches 2
    # full sweep:
    CUDA_VISIBLE_DEVICES=0 python history/hsr_vlm/hsr_position_sweep.py --out-dir /path/to/sweep
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CRONOS_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = CRONOS_DIR / "configs" / "four_group_sequential_2x2.yaml"

ROW_KEYS = [
    "probe_id", "image", "batch", "env", "group", "group_name",
    "target_kind", "target_slot", "target_model", "task", "obj_name", "recep_name",
    # where we dropped it
    "place_x", "place_y", "place_z",
    # where it came to rest (target actor)
    "target_x", "target_y", "target_z",
    # task obj / recep after settling (what the detectors read)
    "obj_x", "obj_y", "obj_z", "recep_x", "recep_y", "recep_z",
    # max displacement of every NON-target actor during settling (collisions)
    "others_max_disp",
    # position rules
    "low_z", "low_z_obj", "low_z_recep", "low_z_reason",
    "aabb", "aabb_obj", "aabb_recep", "aabb_reason",
    # visibility in the camera image (segmentation pixel counts)
    "obj_px", "recep_px", "target_px",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="YAML config supplying the groups (objects, receptacles, background)")
    p.add_argument("--envs-per-group", type=int, default=16,
                   help="envs per group (16 = training batch of 64 with 4 groups)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--obj-set", default="rand")
    # grid (world frame, same frame as segment_pose.csv)
    p.add_argument("--x-range", type=float, nargs=2, default=(-0.45, 0.15))
    p.add_argument("--y-range", type=float, nargs=2, default=(-0.35, 0.35))
    p.add_argument("--step", type=float, default=0.04)
    p.add_argument("--targets", default="obj,recep",
                   help="which actor kinds to move: obj, recep or both")
    p.add_argument("--lift", type=float, default=0.02,
                   help="drop height above the actor's reset z (avoids penetration)")
    p.add_argument("--settle", type=float, default=5.0,
                   help="argument to `_settle(t)`, which simulates only "
                        "t / control_freq (=5) seconds: 5.0 -> 1.0 s of physics. "
                        "An off-table drop needs ~0.45 s to hit the floor; "
                        "1.0 here (0.2 s) leaves objects mid-air at z~0.70")
    p.add_argument("--repeats", type=int, default=1,
                   help="repeat the whole grid with different reset layouts "
                        "(other actors / orientation differ)")
    # detectors
    p.add_argument("--low-z", type=float, default=0.7)
    p.add_argument("--aabb-x", type=float, nargs=2, default=(-0.34, 0.01))
    p.add_argument("--aabb-y", type=float, nargs=2, default=(-0.27, 0.30))
    p.add_argument("--aabb-z", type=float, nargs=2, default=(0.7, 1.2))
    p.add_argument("--max-batches", type=int, default=0, help="0 = all (for smoke tests)")
    return p.parse_args()


def make_env_args(args, n_envs: int, env_n: int, env_m: int):
    """Namespace `CronosWrapper` reads. Only env fields matter: we never step."""
    class _NS:
        pass
    ns = _NS()
    for k, v in dict(
        env_id="PickPlaceNxM-v1", num_envs=n_envs, env_n=env_n, env_m=env_m,
        scene="", seed=args.seed, obj_set=args.obj_set,
        obj1_index=7, obj2_index=2, obj3_index=10,
        plate1_index=1, plate2_index=2, plate3_index=3,
        segment_len=80, episode_len=80, task_len=80,
        reset_mode="per_episode", reset_robot=True, reset_unsuitable=False,
        unsuitable_detector="low_z", hsr_reset_scope="per_env",
        enable_backward=False, backward_interval=1, task_order="sequential",
    ).items():
        setattr(ns, k, v)
    return ns


def build_probes(args, groups):
    """Per group: list of (kind, slot, x, y, repeat)."""
    xs = np.round(np.arange(args.x_range[0], args.x_range[1] + 1e-9, args.step), 4)
    ys = np.round(np.arange(args.y_range[0], args.y_range[1] + 1e-9, args.step), 4)
    kinds = [k.strip() for k in args.targets.split(",") if k.strip()]
    per_group = []
    for g in groups:
        lst = []
        for r in range(args.repeats):
            for kind in kinds:
                n_slots = len(g.obj) if kind == "obj" else len(g.recep)
                for slot in range(n_slots):
                    for x in xs:
                        for y in ys:
                            lst.append((kind, slot, float(x), float(y), r))
        per_group.append(lst)
    return xs, ys, per_group


def masked_set_pose(actor, env_ids, p, q):
    """`set_pose` on a subset of envs; p/q are (len(env_ids), 3/4) in env order."""
    import torch
    from mani_skill.utils.structs.pose import Pose
    scene = actor.scene
    prev = scene._reset_mask.clone()
    scene._reset_mask[:] = False
    scene._reset_mask[torch.as_tensor(env_ids, device=scene._reset_mask.device)] = True
    actor.set_pose(Pose.create_from_pq(p=p, q=q))
    scene._reset_mask = prev


def main() -> None:
    args = parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device visible (PickPlaceNxM-v1 needs GPU PhysX)")

    import envs.bridge_multi  # noqa: F401 — registers PickPlaceNxM-v1
    from envs.config import get_group_starts, load_cronos_config
    from envs.suite import TaskSuite
    from envs.unsuitable import LowZDetector, WorkspaceAABBDetector
    from envs.wrapper import CronosWrapper
    import imageio.v3 as iio

    cfg = load_cronos_config(args.config)
    groups = [dataclasses.replace(g, num_envs=args.envs_per_group) for g in cfg.groups]
    starts = get_group_starts(groups)
    n_envs = starts[-1]
    env_n = max(len(g.obj) for g in groups)
    env_m = max(len(g.recep) for g in groups)

    xs, ys, probes = build_probes(args, groups)
    n_batches = max(-(-len(p) // args.envs_per_group) for p in probes)
    if args.max_batches:
        n_batches = min(n_batches, args.max_batches)
    print(f"[plan] {len(groups)} groups x {args.envs_per_group} envs = {n_envs} envs; "
          f"grid {len(xs)}x{len(ys)}; probes/group {len(probes[0])}; batches {n_batches}")

    out = args.out_dir
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sweep_config.json").write_text(json.dumps(
        {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
         "grid_x": xs.tolist(), "grid_y": ys.tolist(),
         "groups": [{"name": g.name, "obj": g.obj, "recep": g.recep,
                     "background": g.background} for g in groups]}, indent=2))

    device = torch.device("cuda:0")
    env = CronosWrapper(make_env_args(args, n_envs, env_n, env_m), None, TaskSuite(),
                        device=device)
    env.set_group_specs(groups)
    uw = env.env.unwrapped
    low_z = LowZDetector()
    low_z.z_threshold = args.low_z
    aabb = WorkspaceAABBDetector(x=args.aabb_x, y=args.aabb_y, z=args.aabb_z)
    cam = uw.rgb_camera_name

    group_of = np.zeros(n_envs, dtype=int)
    for gi in range(len(groups)):
        group_of[starts[gi]:starts[gi + 1]] = gi

    csv_path = out / "labels.csv"
    fh = open(csv_path, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=ROW_KEYS)
    writer.writeheader()

    t_all = time.time()
    for b in range(n_batches):
        t0 = time.time()
        # 1. clean, reproducible layout
        torch.manual_seed(args.seed * 100003 + b)
        torch.cuda.manual_seed_all(args.seed * 100003 + b)
        env.reset(same_init=True)

        obj_display = uw.object_name()       # [env][slot] display names
        recep_display = uw.receptacle_name()

        # 2. assign one probe per env, choose the task so the moved actor is task-relevant
        assign = [None] * n_envs
        task_obj, task_recep = [], []
        for e in range(n_envs):
            gi = group_of[e]
            k = b * args.envs_per_group + (e - starts[gi])
            pr = probes[gi][k] if k < len(probes[gi]) else None
            assign[e] = pr
            o_slot, r_slot = 0, 0
            if pr is not None:
                kind, slot = pr[0], pr[1]
                if kind == "obj":
                    o_slot, r_slot = slot, (b + e) % len(recep_display[e])
                else:
                    o_slot, r_slot = (b + e) % len(obj_display[e]), slot
            task_obj.append(obj_display[e][o_slot])
            task_recep.append(recep_display[e][r_slot])
        env.set_task(task_obj, task_recep)

        # snapshot all actor poses before moving anything
        before = uw.get_all_slot_poses()

        # 3. drop each env's target actor at its probe point (grouped by actor)
        by_actor = {}  # actor name -> (actor, [env], [p], [q])
        for e, pr in enumerate(assign):
            if pr is None:
                continue
            kind, slot, x, y, _ = pr
            if kind == "obj":
                cid = int(uw._all_carrot_ids[slot][e].item())
                name, actor = uw.carrot_names[cid], uw.objs_carrot[uw.carrot_names[cid]]
                p0, q0 = before["obj"][slot]
            else:
                pid = int(uw._all_plate_ids[slot][e].item())
                name, actor = uw.plate_names[pid], uw.objs_plate[uw.plate_names[pid]]
                p0, q0 = before["recep"][slot]
            z = float(p0[e, 2].item()) + args.lift
            ent = by_actor.setdefault(name, (actor, [], [], []))
            ent[1].append(e)
            ent[2].append([x, y, z])
            ent[3].append(q0[e].tolist())
        for actor, ids, ps, qs in by_actor.values():
            masked_set_pose(actor, ids,
                            torch.tensor(ps, dtype=torch.float32, device=device),
                            torch.tensor(qs, dtype=torch.float32, device=device))

        qpos = uw.agent.robot.get_qpos().clone()
        uw._settle(args.settle)
        uw.agent.reset(init_qpos=qpos)
        uw.scene._gpu_apply_all()
        uw.scene.px.gpu_update_articulation_kinematics()
        uw.scene._gpu_fetch_all()

        # 4. render (get_info -> evaluate() refreshes the obj/recep positions the detectors read)
        info = uw.get_info()
        obs = uw.get_obs(info)
        rgb = obs["sensor_data"][cam]["rgb"].to(torch.uint8).cpu().numpy()
        seg = obs["sensor_data"][cam]["segmentation"][..., 0]

        # 5. position rules on the settled state
        lz = low_z.per_actor_class(uw)
        ab = aabb.per_actor_class(uw)
        obj_pos = uw.get_obj_pos().cpu().numpy()
        recep_pos = uw.get_recep_pos().cpu().numpy()
        after = uw.get_all_slot_poses()

        def px_count(actors):
            """Visible pixels of each env's actor (per-env actor list)."""
            cnt = np.zeros(n_envs, dtype=int)
            for e, a in enumerate(actors):
                sid = int(a._objs[0].per_scene_id)
                cnt[e] = int((seg[e] == sid).sum().item())
            return cnt
        obj_px = px_count(uw.get_carrot_actors())
        recep_px = px_count(uw.get_plate_actors())

        # 6. write
        for e, pr in enumerate(assign):
            if pr is None:
                continue
            kind, slot, x, y, rep = pr
            tp = after[kind][slot][0][e].cpu().numpy()
            tname = (after["obj_names"] if kind == "obj" else after["recep_names"])[slot][e]
            disp = 0.0
            for k2 in ("obj", "recep"):
                for s2, ((pb, _), (pa, _)) in enumerate(zip(before[k2], after[k2])):
                    if k2 == kind and s2 == slot:
                        continue
                    d = float(torch.linalg.norm(pa[e] - pb[e]).item())
                    if not np.isnan(d):
                        disp = max(disp, d)
            gi = group_of[e]
            pid = (f"g{gi}_{kind}{slot}_x{x:+.3f}_y{y:+.3f}_r{rep}")
            img_rel = f"images/{pid}.png"
            iio.imwrite(out / img_rel, rgb[e])
            writer.writerow({
                "probe_id": pid, "image": img_rel, "batch": b, "env": e,
                "group": gi, "group_name": groups[gi].name,
                "target_kind": kind, "target_slot": slot, "target_model": tname,
                "task": f"put {task_obj[e]} on {task_recep[e]}",
                "obj_name": task_obj[e], "recep_name": task_recep[e],
                "place_x": x, "place_y": y,
                "place_z": round(float(before[kind][slot][0][e, 2].item()) + args.lift, 4),
                "target_x": round(float(tp[0]), 4), "target_y": round(float(tp[1]), 4),
                "target_z": round(float(tp[2]), 4),
                "obj_x": round(float(obj_pos[e, 0]), 4), "obj_y": round(float(obj_pos[e, 1]), 4),
                "obj_z": round(float(obj_pos[e, 2]), 4),
                "recep_x": round(float(recep_pos[e, 0]), 4), "recep_y": round(float(recep_pos[e, 1]), 4),
                "recep_z": round(float(recep_pos[e, 2]), 4),
                "others_max_disp": round(disp, 4),
                "low_z": int(lz["any"][e].item()), "low_z_obj": int(lz["obj"][e].item()),
                "low_z_recep": int(lz["recep"][e].item()),
                "low_z_reason": next(iter(lz["reasons"][e].values()), ""),
                "aabb": int(ab["any"][e].item()), "aabb_obj": int(ab["obj"][e].item()),
                "aabb_recep": int(ab["recep"][e].item()),
                "aabb_reason": next(iter(ab["reasons"][e].values()), ""),
                "obj_px": int(obj_px[e]), "recep_px": int(recep_px[e]),
                "target_px": int(obj_px[e] if kind == "obj" else recep_px[e]),
            })
        fh.flush()
        n_pos = int(lz["any"].sum().item())
        print(f"[batch {b + 1}/{n_batches}] {time.time() - t0:.1f}s  low_z={n_pos}/{n_envs} "
              f"aabb={int(ab['any'].sum().item())}/{n_envs}")

    fh.close()
    env.env.close()
    print(f"[done] {csv_path}  ({time.time() - t_all:.0f}s)")


if __name__ == "__main__":
    main()
