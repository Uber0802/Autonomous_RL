import logging
logging.getLogger("mani_skill").setLevel(logging.ERROR)

import gc
import os
import sys
import signal
import atexit
import json
import random
import datetime
import subprocess
import numpy as np
import torch
import tyro
import wandb
from tqdm import tqdm
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import pprint

from version import __version__ as CRONOS_VERSION
from run_paths import prepare_wandb_dir, verify_run_dir
from envs.wrapper import CronosWrapper
from envs.suite import TaskSuite
from envs.scheduler import TaskScheduler
from envs import rng_streams
from oom_report import is_oom, write_oom_report
import envs.bridge_multi  # registers PickPlaceNxM-v1
import envs.stack_cube  # registers StackCubeBridge-v1
from training.ppo import CronosPPO, aggregate_train_results
from training.grpo import CronosGRPO
from training.buffer import CronosReplayBuffer
from evaluation.records import SegmentPoseWriter
from training.metrics import SuccessRecorder
from mani_skill.utils.visualization.misc import images_to_video

@dataclass
class Args:
    # --- Run ---

    name: str = "CRONOS-PPO"
    seed: int = 0
    resume_episode: int = 0
    # Scenes (layouts, HSR respawns, training-time eval layouts) and the task
    # schedule draw from separate keyed CPU streams (envs/rng_streams.py), so
    # neither the task order nor GPU action sampling moves a scene. --legacy-rng
    # draws them from the global generators instead.
    legacy_rng: bool = False

    # --- Environment ---

    # PickPlaceNxM-v1 (shape from --env-n / --env-m) or StackCubeBridge-v1.
    env_id: str = "PickPlaceNxM-v1"
    env_n: int = 2  # number of objects
    env_m: int = 2  # number of receptacles
    num_envs: int = 64
    obj_set: str = "rand"
    obj1_index: int = 7             # 1-based object indices (passed to env via options)
    obj2_index: int = 2
    obj3_index: int = 10
    plate1_index: int = 1           # 1-based plate indices
    plate2_index: int = 2
    plate3_index: int = 3
    scene: str = ""                 # named scene (empty = default lighting/overlay)

    # --- Training lengths ---

    segment_len: int = 80           # ManiSkill horizon — one robot execution segment
    episode_len: int = 320          # steps between scene resets (the reset interval T)
    task_len: int = 80              # steps between task switches (usually = segment_len)
    ppo_update_len: int = 160       # steps accumulated before one PPO update

    # --- Stopping conditions (all RELATIVE to this run, not cumulative) ---

    max_episodes: int = 32          # how many episodes to run in THIS invocation
    max_steps: int = 0              # env-step budget for THIS run; 0 = derive from max_episodes
    max_reset: int = 8192           # reset budget for THIS run; added to prior resets from checkpoint

    # --- Task control ---

    config_path: str = ""           # YAML experiment config (overrides below when set)
    task_order: str = "sequential"  # sequential | pure_random | sequence_random
    task_filter: str = ""           # comma-separated indices or task strings; empty = all

    # --- Non-episodic reset ---

    reset_mode: str = "per_episode"  # per_episode | none
    reset_robot: bool = True
    reset_unsuitable: bool = False
    unsuitable_detector: str = "low_z"
    # HSR respawn scope:
    #   per_env    respawn the object and the receptacle of every flagged env
    #   per_actor  respawn only the flagged actor
    #   all        respawn every env whenever any env is flagged
    # A YAML `unsuitable_detector.reset_scope` overrides it.
    hsr_reset_scope: str = "per_env"
    # Write every object / receptacle slot and the gripper (position +
    # quaternion) at every segment boundary to glob/segment_pose.csv.
    record_segment_pose: bool = True
    # Which side of a segment boundary to record:
    #   start  the state the next segment begins from, after the boundary's resets
    #   end    the state the policy produced, before them
    #   both   both, told apart by the `phase` column
    segment_pose_phase: str = "both"   # start | end | both
    # Deprecated alias of --record-segment-pose.
    record_end_of_segment_xyz: bool = False
    enable_backward: bool = False
    backward_interval: int = 1
    # Perturbation: the goal of the LSR reset segment.
    #   table  always "put X on table"
    #   recep  always a receptacle other than the forward task's
    #   mixed  per-env, per-segment draw between the two (--backward-recep-prob)
    # Needs --enable-backward; an env with one receptacle falls back to `table`.
    backward_goal: str = "table"       # table | recep | mixed
    backward_recep_prob: float = 0.5   # P(receptacle variant) under "mixed"
    num_groups: int = 0             # 0 = dynamically scale with available tasks

    # --- Algorithm ---

    # ppo (actor-critic, GAE) or grpo (critic-free, group-normalized reward-to-go).
    alg_name: str = "ppo"                # ppo | grpo
    # GRPO: compute the reward statistics from non-zero rewards only. The shaped
    # reward is a potential difference, so most steps are exactly 0.
    alg_grpo_fix: bool = True
    # GRPO group, always within one segment (sizes for four_group_sequential_2x2):
    #   batch [64]  every env of the segment
    #   scene [16]  one group per YAML group (same objects, receptacles, background)
    #   task  [4]   one group per fan-out sub-block (same object and receptacle)
    # "scene" here is a YAML `groups:` entry, not `--scene`.
    grpo_group_scope: str = "batch"      # batch | scene | task
    # What the group-centred rewards are divided by:
    #   group   the group's own std
    #   global  the std over the whole update
    #   none    centring only
    # With grpo_group_scope=batch, `group` and `global` are the same.
    grpo_std_scope: str = "group"        # group | global | none

    # --- PPO / buffer ---

    alg_ppo_epoch: int = 1
    alg_gradient_accum: int = 20
    alg_entropy_coef: float = 0.0
    buffer_gamma: float = 0.99
    buffer_lambda: float = 0.95
    buffer_minibatch: int = 8
    buffer_inferbatch: int = 32

    # --- VLA model ---

    # Policy adapter: openvla or spatialvla. vla_path / vla_unnorm_key default to
    # OpenVLA; a YAML config can set all three (configs/spatialvla_2x2_train.yaml).
    policy: str = "openvla"          # "openvla" | "spatialvla"
    vla_path: str = "openvla/openvla-7b"
    vla_load_path: str = ""
    vla_unnorm_key: str = "bridge_orig"
    vla_lora_rank: int = 32
    vla_lr: float = 1e-4
    vla_vhlr: float = 3e-3
    vla_grad_norm: float = 10.0
    vla_optim_beta1: float = 0.9
    vla_optim_beta2: float = 0.999
    vla_temperature: float = 1.0
    vla_temperature_eval: float = 0.6

    # --- Evaluation ---

    eval_interval: int = 4
    # Episodes per training-time eval; every env runs one task per episode.
    num_eval_episode: int = 4
    eval_at_start: bool = False     # run eval before first training episode
    eval_single: bool = False
    eval_sequential: bool = False
    # Standalone eval (--eval-single / --eval-sequential) settings; same names and
    # meaning as eval_only.py, also settable from the config's `eval:` block (CLI
    # wins). See evaluation/plan.py::EVAL_SETTING_SPEC.
    eval_mode: str = "sequential"
    eval_pose_sets: int = 1
    eval_rounds: str = "all"
    eval_layout_slots: int = -1
    eval_policy_seed: int = -1
    allow_config_mismatch: bool = False
    eval_sequence_seed: int = -1
    eval_layout_seed: int = -1
    eval_scene_schedule: str = "parallel"
    eval_domains: str = "in_domain,out_of_domain"
    video_envs_per_block: int = -1
    record_eval_pose: bool = True
    eval_pose_phase: str = "both"
    vla_checkpoint_interval: int = 8
    resume_from: str = ""           # path to checkpoint dir (auto-loads config + weights)
    # With --resume-from and --reset-mode none: restore the scene the checkpoint's
    # run left (object / receptacle poses from its segment_pose.csv) instead of the
    # re-randomised scene a new process starts with. That boundary's HSR is
    # replayed and the reset is not counted. Object velocities and the arm pose are
    # not restored.
    resume_scene: bool = False
    # segment_pose.csv to restore from; empty = <resume_from>/../segment_pose.csv
    resume_scene_pose: str = ""

    # --- Logging ---

    wandb: bool = True
    wandb_dir: str = ""
    record_video: bool = True
    ppo_log: str = "ppo_log.txt"            # per-minibatch PPO progress (in glob_dir)
    eval_report: str = "eval_report.txt"    # per-eval success rate summary (in glob_dir)
    log_file: str = "run.log"               # tee of stdout for the whole run (in the wandb files/ dir, NOT glob/); empty string disables

# RewardShaper goal mode -> `direction` column of rollout_success.csv.
_DIRECTION_LABEL = {0: "forward", 1: "backward", 2: "backward_recep"}


class CronosRunner:
    """Coordinates the CRONOS training workflow."""
    
    def __init__(self, args):
        self.args = args
        # Where the run is, for the OOM report (oom_report.py).
        self.oom_context = {"phase": "init"}
        # --resume-from sets vla_load_path from the checkpoint dir
        if args.resume_from:
            ckpt = Path(args.resume_from)
            if not ckpt.exists():
                raise FileNotFoundError(f"--resume_from path does not exist: {ckpt}")
            args.vla_load_path = str(ckpt)
            sched_path = ckpt / "scheduler_state.json"
            if sched_path.exists():
                self._resume_scheduler_state = json.loads(sched_path.read_text())
            print(f"[RESUME] from {ckpt}, vla_load_path set")

        self.iteration = args.resume_episode
        self._validate_args()

        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        
        wandb_kwargs = dict(
            project="CRONOS",
            name=args.name,
            config=args.__dict__,
            mode="online" if args.wandb else "offline",
        )
        # Create and validate the root dir before wandb.init: wandb falls back to the
        # system temp dir on a path it cannot use (see run_paths.py).
        wandb_root = prepare_wandb_dir(args.wandb_dir)
        if wandb_root:
            wandb_kwargs["dir"] = wandb_root
        run = wandb.init(**wandb_kwargs)
        verify_run_dir(run.dir, wandb_root)
        # X-axis: all metrics keyed on total_steps (environment steps)
        wandb.define_metric("total_steps")
        wandb.define_metric("eval_*", step_metric="total_steps")
        # glob/ is a sibling of files/, so wandb does not upload it: CSVs, checkpoints
        # and videos stay local.
        self.glob_dir = Path(run.dir).parent / "glob"
        self.glob_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir = Path(run.dir)  # wandb files/ dir (auto-synced)

        # Tee stdout to a log file in wandb files/ dir (auto-synced by wandb).
        # tqdm/wandb still write to stderr untouched.
        if args.log_file:
            log_path = self.files_dir / args.log_file
            log_fp = open(log_path, "a", buffering=1)
            class _Tee:
                def __init__(self, *streams): self.streams = streams
                def write(self, s):
                    for st in self.streams: st.write(s)
                def flush(self):
                    for st in self.streams: st.flush()
            sys.stdout = _Tee(sys.__stdout__, log_fp)

        self.recorder = SuccessRecorder(self.glob_dir)

        # Written before the env is built, so a crash during init still leaves a
        # record of what was attempted.
        self._dump_run_config()

        # config_history.jsonl: initial or resume entry, with the diff against the
        # checkpoint's run_config.json.
        prev_config = None
        if args.resume_from:
            prev_config_path = Path(args.resume_from).parent / "run_config.json"
            if prev_config_path.exists():
                try:
                    prev_config = json.loads(prev_config_path.read_text())
                except Exception:
                    pass
        history_path = self.glob_dir / "config_history.jsonl"
        if not history_path.exists():
            self._append_config_history("initial", episode=args.resume_episode)
        if args.resume_from and prev_config is not None:
            self._append_config_history("resume", episode=args.resume_episode,
                                         prev_config=prev_config)

        device_id = 0
        device_id_other = 1 if torch.cuda.device_count() > 1 else 0
        self.device = torch.device(f"cuda:{device_id}")
        
        # YAML config before the env (env_n / env_m) and before the policy (a YAML
        # `policy` / `vla_path` / `vla_unnorm_key` must reach the adapter constructor).
        self.yaml_config = None
        if args.config_path:
            from envs.config import load_cronos_config
            self.yaml_config = load_cronos_config(args.config_path)
            # YAML -> Args; a flag given on the command line wins.
            for field_name in ("env_n", "env_m", "num_envs",
                               "obj1_index", "obj2_index", "obj3_index",
                               "plate1_index", "plate2_index", "plate3_index",
                               "scene", "task_order",
                               "policy", "vla_path", "vla_unnorm_key",
                               "vla_lr", "vla_vhlr"):
                yaml_val = getattr(self.yaml_config, field_name, None)
                if yaml_val is not None and not self._cli_provided(field_name):
                    setattr(args, field_name, yaml_val)
            # env_n/env_m = max across groups (mixed N/M support)
            if self.yaml_config.groups and not self._cli_provided("env_n"):
                args.env_n = max(len(g.obj) for g in self.yaml_config.groups)
            if self.yaml_config.groups and not self._cli_provided("env_m"):
                args.env_m = max(len(g.recep) for g in self.yaml_config.groups)

        if (args.eval_single or args.eval_sequential) and args.vla_load_path:
            # Standalone eval: use the policy settings the checkpoint was trained
            # with (CLI still wins), as eval_only.py does.
            from evaluation.provenance import resolve_policy_args
            self._eval_policy_args = resolve_policy_args(args, sys.argv[1:], args.vla_load_path,
                                                         self.yaml_config)
            for w in self._eval_policy_args["warnings"]:
                print(f"[eval] WARNING: {w}")
            self._dump_run_config()   # the first dump predates the resolution

        # Policy adapter. Both expose get_action / evaluate_actions / get_value /
        # save / load and `act_token_len`, which sizes the replay buffer.
        if args.policy == "spatialvla":
            from simpler_env.policies.spatialvla.spatialvla_train import SpatialVLAPolicy as _Policy
        elif args.policy == "openvla":
            from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy as _Policy
        else:
            raise ValueError(
                f"--policy='{args.policy}' is not supported; expected one of "
                "'openvla' or 'spatialvla'."
            )
        self.policy = _Policy(args, device_id=device_id_other)
        # PPO and GRPO share the constructor signature and the train_epoch contract.
        if args.alg_name == "grpo":
            self.trainer = CronosGRPO(args, self.policy)
        else:
            self.trainer = CronosPPO(args, self.policy)

        unnorm_state = self.policy.vla.get_action_stats(args.vla_unnorm_key)
        self.suite = TaskSuite()
        # The YAML `unsuitable_detector` block, if any, configures the HSR detector.
        det_cfg = getattr(self.yaml_config, "unsuitable_detector", None) if self.yaml_config else None
        # OpenVLA actions are decoded by the wrapper's own 256-bin table; SpatialVLA
        # passes its action tokenizer.
        wrapper_action_tokenizer = None
        if args.policy == "spatialvla":
            wrapper_action_tokenizer = self.policy.vla.action_tokenizer
        self.env = CronosWrapper(args, unnorm_state, self.suite, device=self.device,
                                 unsuitable_detector_cfg=det_cfg,
                                 action_tokenizer=wrapper_action_tokenizer)

        task_filter = None
        if args.task_filter:
            parts = [p.strip() for p in args.task_filter.split(",")]
            task_filter = []
            for p in parts:
                try:
                    task_filter.append(int(p))
                except ValueError:
                    task_filter.append(p)
        elif self.yaml_config and self.yaml_config.task_filter:
            task_filter = self.yaml_config.task_filter

        task_pool = self.env.get_task_pool()

        # Resolve symbolic refs (obj1, recep2, ...) in YAML groups and task_filter
        from envs.config import resolve_symbolic_task, has_symbolic_refs, build_obj_recep_name_maps
        from envs.scheduler import GroupState
        obj_names, recep_names = self._build_symbolic_map(task_pool)

        # Per-group GroupState from the YAML, or one group from the flat task pool
        group_states = []
        if self.yaml_config and self.yaml_config.groups:
            env_unwrapped = self.env.env.unwrapped
            model_db_carrot = env_unwrapped.model_db_carrot
            model_db_plate = env_unwrapped.model_db_plate

            for g in self.yaml_config.groups:
                g_obj_names, g_recep_names = build_obj_recep_name_maps(
                    g.obj, g.recep, model_db_carrot, model_db_plate)
                resolved_seq = [
                    resolve_symbolic_task(t, g_obj_names, g_recep_names) if has_symbolic_refs(t) else t
                    for t in g.task_sequence
                ]
                resolved_eval = [
                    resolve_symbolic_task(t, g_obj_names, g_recep_names) if has_symbolic_refs(t) else t
                    for t in g.eval_tasks
                ]
                group_states.append(GroupState.from_sequence(
                    name=g.name,
                    task_sequence=resolved_seq,
                    eval_tasks=resolved_eval,
                    num_envs=g.num_envs,
                ))
            self.scheduler = TaskScheduler(
                group_states=group_states,
                mode=args.task_order,
                num_envs=args.num_envs,
                fan_out=self.yaml_config.fan_out,
            )
            # Per-env object indices for the wrapper
            self.env.set_group_specs(self.yaml_config.groups)
        else:
            # No YAML groups: the env's task pool, optionally filtered
            if task_filter:
                task_filter = [
                    resolve_symbolic_task(t, obj_names, recep_names)
                    if isinstance(t, str) and has_symbolic_refs(t) else t
                    for t in task_filter
                ]
            self.scheduler = TaskScheduler.from_flat_pool(
                task_pool=task_pool,
                mode=args.task_order,
                num_envs=args.num_envs,
                task_filter=task_filter,
            )
        self.env.set_scheduler(self.scheduler)

        # Task schedule on its own generator (installed before the checkpoint
        # restore below, which also restores its state).
        if not args.legacy_rng:
            self.scheduler.set_rng(rng_streams.task_rng(args.seed))

        # Scheduler cursor from the checkpoint
        if hasattr(self, '_resume_scheduler_state'):
            self.scheduler.load_state(self._resume_scheduler_state)
            print(f"[SCHEDULER] restored cursor from checkpoint")
        print(f"[SCHEDULER] mode={args.task_order}, pool={self.scheduler.task_pool}")

        # GRPO grouping: per-env sub-block id, fixed for the whole run.
        self._build_grpo_env_blocks()

        # Own RNG for the backward-goal draw, so perturbation does not shift any other
        # random stream.
        self._backward_rng = random.Random(args.seed + 977)

        # Buffer width = action tokens per step (OpenVLA 7, SpatialVLA 3), not the 7
        # continuous DoF.
        self.buffer = CronosReplayBuffer(args, act_dim=self.policy.act_token_len)

        # Clean the mmap files up on SIGINT too: atexit alone runs too late.
        atexit.register(self.buffer.cleanup)
        self._install_sigint_handler()

        # Reset counters, continued from the checkpoint when there is one
        self.hard_reset_count = 0
        self.soft_reset_count = 0
        if args.vla_load_path:
            self._restore_training_state(args.vla_load_path)
            # The strategy's counter continues from the checkpoint value
            self.env.reset_strategy.reset_unsuitable_count = self.soft_reset_count

        # --resume-scene: restore the prior run's scene in the first episode.
        self._resume_scene_pending = False
        self._resume_scene_done = False
        if args.resume_scene:
            if args.reset_mode != "none":
                raise ValueError("--resume-scene needs --reset-mode none (per_episode "
                                 "re-randomises the scene every episode anyway)")
            if not (args.resume_from or args.vla_load_path) or args.resume_episode <= 0:
                raise ValueError("--resume-scene needs a checkpoint with training_state.pt "
                                 "(--resume-from .../episode_XXXX)")
            if args.enable_backward:
                print("[WARN] --resume-scene with LSR: the interrupted run's position in "
                      "the forward / reset alternation is not restored; the first "
                      "segment runs a forward task.")
            self._resume_scene_pending = True

        if args.record_video:
            self.video_frames = [[] for _ in range(args.num_envs)]

    def _build_grpo_env_blocks(self):
        """Map each env to a block id, once per scope, fixed for the whole run.

        The scheduler lays every YAML group's envs out contiguously and, with
        `fan_out=True`, splits each group evenly into one sub-block per unique task:

            batch block     ->  all envs
            scene block g   ->  envs [starts[g], starts[g+1])
            task block g,t  ->  envs [starts[g] + t*sub, starts[g] + (t+1)*sub)
                                sub = groups[g].num_envs // len(task_pool)

        Which task a sub-block runs rotates every segment, so the buffer-side key
        combines the block id with the segment index (`_grpo_group_ids`). With
        `fan_out=False`, or a single-task group, the task block is the scene block.

        Sets `self._grpo_blocks`: {scope: (per-env id array, block count)}.
        """
        scene_blocks, n_scene = [], 0
        task_blocks, n_task = [], 0
        for gs in self.scheduler.group_states:
            scene_blocks.extend([n_scene] * gs.num_envs)
            n_scene += 1

            n_tasks = len(gs.task_pool)
            if self.scheduler.fan_out and n_tasks > 1:
                sub = gs.num_envs // n_tasks
                for t in range(n_tasks):
                    task_blocks.extend([n_task + t] * sub)
                # Remainder envs join the last block.
                remainder = gs.num_envs - sub * n_tasks
                if remainder > 0:
                    task_blocks.extend([n_task + n_tasks - 1] * remainder)
                n_task += n_tasks
            else:
                task_blocks.extend([n_task] * gs.num_envs)
                n_task += 1

        ne = self.args.num_envs
        # Envs not covered by a group go to a final catch-all block.
        for blocks, n in ((scene_blocks, n_scene), (task_blocks, n_task)):
            if len(blocks) < ne:
                blocks.extend([n] * (ne - len(blocks)))

        # Block counts are read off the arrays, so a catch-all block counts once.
        self._grpo_blocks = {"batch": (np.zeros(ne, dtype=np.int64), 1)}
        for scope, blocks in (("scene", scene_blocks), ("task", task_blocks)):
            arr = np.asarray(blocks[:ne], dtype=np.int64)
            self._grpo_blocks[scope] = (arr, int(arr.max()) + 1)

        self._report_grpo_grouping()

    def _report_grpo_grouping(self):
        """Print the selected grouping and warn when it is too narrow to help."""
        scope = self.args.grpo_group_scope
        if self.args.alg_name != "grpo":
            return
        arr, n_blocks = self._grpo_blocks[scope]
        sizes = np.bincount(arr, minlength=n_blocks)
        print(f"[GRPO] group_scope={scope}: {n_blocks} blocks/segment, "
              f"sizes={sizes.tolist()}, std_scope={self.args.grpo_std_scope}")
        smallest = int(sizes.min())
        if smallest < 8:
            # A group whose rewards are all identical contributes no gradient, which
            # gets more likely as the group shrinks (`grpo_adv_zero_frac` in wandb).
            print(f"[WARN] smallest GRPO group has {smallest} envs. With few envs "
                  f"per group the reward spread is often zero, which makes the "
                  f"whole group's advantage zero — watch `grpo_adv_zero_frac`. "
                  f"Raise per-group num_envs, widen --grpo-group-scope, or accept "
                  f"the sparser signal.")
            if self.args.grpo_std_scope == "group":
                print(f"[WARN] --grpo-std-scope group divides by each group's own "
                      f"std, which at this group size is both noisy and acts as a "
                      f"per-group weight (imbalanced groups get amplified). "
                      f"--grpo-std-scope global keeps the scale but drops the bias.")

    def _grpo_group_ids(self, n_slots):
        """Per-slot group id for `buffer.compute_grpo_returns`.

        Buffer slot `k` is segment `k // num_envs`, env `k % num_envs`. Every scope
        keys on (segment, block): a task sub-block runs a different task in the
        next segment, and under non-episodic training consecutive segments do not
        start from the same state distribution. `batch` is one block, so its group
        is the segment's `num_envs` trajectories.
        """
        env_block, n_blocks = self._grpo_blocks[self.args.grpo_group_scope]
        ne = self.args.num_envs
        idx = np.arange(n_slots, dtype=np.int64)
        return (idx // ne) * n_blocks + env_block[idx % ne]

    def _dump_run_config(self):
        """Write glob_dir/run_config.{json,yaml}: resolved Args, seed, start time,
        git revision (best effort) and cronos_version."""
        cfg = dict(self.args.__dict__)
        cfg["start_time"] = datetime.datetime.utcnow().isoformat() + "Z"
        cfg["cronos_version"] = CRONOS_VERSION
        try:
            rev = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=str(Path(__file__).resolve().parent),
            ).decode().strip()
            cfg["git_rev"] = rev
        except Exception:
            cfg["git_rev"] = None

        # Snapshot the experiment config: run_config only records its path, and the
        # file can change after training. Standalone eval reads this copy.
        if self.args.config_path and Path(self.args.config_path).exists():
            import shutil as _shutil
            _shutil.copy2(self.args.config_path, self.glob_dir / "experiment_config.yaml")

        (self.glob_dir / "run_config.json").write_text(
            json.dumps(cfg, indent=2, default=str, sort_keys=False) + "\n"
        )
        try:
            import yaml  # type: ignore
            (self.glob_dir / "run_config.yaml").write_text(
                yaml.safe_dump(cfg, sort_keys=False)
            )
        except Exception:
            # yaml is optional; the .json file is authoritative.
            pass

    def _append_config_history(self, event: str, episode: int = 0,
                                prev_config: dict = None, reason: str = ""):
        """Append an entry to config_history.jsonl.

        Args:
            event: "initial" or "resume"
            episode: current episode count at time of event
            prev_config: previous config dict (for diff on resume)
            reason: optional human reason for the config change
        """
        import datetime as _dt
        history_path = self.glob_dir / "config_history.jsonl"

        entry = {
            "episode": episode,
            "timestamp": _dt.datetime.utcnow().isoformat() + "Z",
            "event": event,
        }

        current_cfg = dict(self.args.__dict__)
        for k, v in current_cfg.items():
            if isinstance(v, Path):
                current_cfg[k] = str(v)

        if event == "initial":
            entry["config"] = current_cfg
        elif event == "resume" and prev_config is not None:
            diff = {}
            all_keys = set(current_cfg.keys()) | set(prev_config.keys())
            for k in all_keys:
                old_v = prev_config.get(k)
                new_v = current_cfg.get(k)
                if old_v != new_v:
                    diff[k] = [old_v, new_v]
            entry["diff"] = diff
            if reason:
                entry["reason"] = reason
        else:
            entry["config"] = current_cfg

        with open(history_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def _install_sigint_handler(self):
        """Ensure buffer.cleanup() runs synchronously on Ctrl-C before the
        interpreter tears down (atexit runs too late relative to the mmap
        fd release window on NFS)."""
        prev = signal.getsignal(signal.SIGINT)

        def handler(signum, frame):
            try:
                self.buffer.cleanup()
            except Exception as e:
                print(f"[SIGINT] buffer cleanup error (non-fatal): {e}")
            # Chain to the previous handler (tyro / default) so Ctrl-C still
            # terminates the process as expected.
            if callable(prev) and prev not in (signal.SIG_DFL, signal.SIG_IGN):
                try:
                    prev(signum, frame)
                    return
                except Exception:
                    pass
            raise KeyboardInterrupt

        try:
            signal.signal(signal.SIGINT, handler)
        except ValueError:
            # Not in main thread — skip silently.
            pass

    @staticmethod
    def _build_symbolic_map(task_pool):
        """Build obj1→name and recep1→name maps from the env's task pool.

        The task pool has strings like "put ketchup bottle on yellow_plate".
        We extract unique objects and receptacles in the order they first appear,
        and assign them symbolic names obj1, obj2, ..., recep1, recep2, ...
        """
        from envs.scheduler import TaskScheduler
        objs_seen, receps_seen = [], []
        for task in task_pool:
            obj, recep = TaskScheduler._extract_obj_recep(task)
            if obj and obj not in objs_seen:
                objs_seen.append(obj)
            if recep and recep not in receps_seen:
                receps_seen.append(recep)
        obj_map = {f"obj{i+1}": name for i, name in enumerate(objs_seen)}
        recep_map = {f"recep{i+1}": name for i, name in enumerate(receps_seen)}
        return obj_map, recep_map

    def _restore_training_state(self, load_path):
        """Restore training progress from a checkpoint."""
        state_path = Path(load_path) / "training_state.pt"
        if not state_path.exists():
            return
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if "resume_episode" in state:
            self.args.resume_episode = state["resume_episode"]
            self.iteration = self.args.resume_episode
            self.hard_reset_count = state.get("hard_reset_count", 0)
            self.soft_reset_count = state.get("soft_reset_count", 0)
            # total_steps from the checkpoint; a checkpoint without it falls back to
            # resume_episode x the current episode_len.
            self.prior_total_steps = state.get(
                "total_steps",
                self.args.resume_episode * self.args.episode_len * self.args.num_envs
            )
            prior_resets = self.hard_reset_count + self.soft_reset_count
            print(f"Checkpoint loaded: episode={self.args.resume_episode}, "
                  f"total_steps={self.prior_total_steps}, total_resets={prior_resets}")

    def _restore_scene_from_pose(self, prior_episode):
        """--resume-scene: rebuild the scene the prior run left at the end of
        `prior_episode`, right after this run's first `env.reset()`.

        Replays that episode's last segment boundary in the training-loop order:
          1. every obj/recep slot back to its recorded `phase=end` pose (the
             state the policy produced, recorded before that boundary's resets);
          2. the task that segment ran is evaluated, which is what the HSR
             detector reads (the positions as of the segment's last step);
          3. the next task (scheduler cursor restored from the checkpoint);
          4. HSR — the prior run already counted these respawns, so the
             counter is put back afterwards;
          5. EER, if on.
        Returns the observation image the first segment starts from.
        """
        import csv as _csv
        from collections import defaultdict
        from mani_skill.utils.structs.pose import Pose
        from envs.scheduler import TaskScheduler

        src = self.args.resume_scene_pose or str(
            Path(self.args.resume_from or self.args.vla_load_path).parent / "segment_pose.csv")
        src = Path(src)
        if not src.exists():
            raise FileNotFoundError(f"--resume-scene: {src} not found")
        rows = []
        with open(src, newline="") as f:
            for r in _csv.DictReader(f):
                if int(r["episode"]) == prior_episode and r["phase"] == "end":
                    rows.append(r)
        if not rows:
            raise ValueError(f"--resume-scene: no phase=end rows for episode {prior_episode} in {src}")
        last_seg = max(int(r["segment"]) for r in rows)
        rows = [r for r in rows if int(r["segment"]) == last_seg]
        rec_steps = int(rows[0]["total_steps"])
        prior_steps = getattr(self, "prior_total_steps", None)
        if prior_steps is not None and rec_steps != prior_steps:
            raise ValueError(f"--resume-scene: {src} episode {prior_episode} segment {last_seg} "
                             f"is at total_steps={rec_steps}, checkpoint is at {prior_steps}")

        uw = self.env.env.unwrapped
        n = self.args.num_envs
        # the env's slot -> model layout must be the one the prior run recorded
        sim_names = {"obj": [[uw.carrot_names[i] if i >= 0 else "" for i in ids.tolist()]
                             for ids in uw._all_carrot_ids],
                     "recep": [[uw.plate_names[i] if i >= 0 else "" for i in ids.tolist()]
                               for ids in uw._all_plate_ids]}
        actors = {**uw.objs_carrot, **uw.objs_plate}
        per_actor = defaultdict(list)
        ran_task = [""] * n
        for r in rows:
            e = int(r["env"])
            if r["actor_kind"] == "gripper":
                ran_task[e] = r["task"]
                continue
            if r["model_name"] == "":
                continue                                # hidden slot
            want = sim_names[r["actor_kind"]][int(r["slot"])][e]
            if want != r["model_name"]:
                raise ValueError(f"--resume-scene: env {e} {r['actor_kind']} slot {r['slot']} is "
                                 f"{want!r} in the sim but {r['model_name']!r} in {src}")
            per_actor[r["model_name"]].append(r)

        # 1. recorded poses, one masked set_pose per actor (envs in order)
        dev = self.device
        for name, ga in per_actor.items():
            ga.sort(key=lambda r: int(r["env"]))
            ids = [int(r["env"]) for r in ga]
            if len(set(ids)) != len(ids):
                raise ValueError(f"--resume-scene: {name} twice in one env in {src}")
            p = torch.tensor([[float(r[k]) for k in ("px", "py", "pz")] for r in ga],
                             dtype=torch.float32, device=dev)
            q = torch.tensor([[float(r[k]) for k in ("qw", "qx", "qy", "qz")] for r in ga],
                             dtype=torch.float32, device=dev)
            actor = actors[name]
            prev = actor.scene._reset_mask.clone()
            actor.scene._reset_mask[:] = False
            actor.scene._reset_mask[torch.as_tensor(ids, device=actor.scene._reset_mask.device)] = True
            actor.set_pose(Pose.create_from_pq(p=p, q=q))
            actor.scene._reset_mask = prev
        uw.scene._gpu_apply_all()
        uw.scene._gpu_fetch_all()

        # 2. the task the last segment ran, evaluated: the HSR detector judges
        # the positions as of that segment's last step
        if self.args.reset_unsuitable:
            pairs = [TaskScheduler._extract_obj_recep(t) for t in ran_task]
            if any(o is None for o, _ in pairs):
                raise ValueError(f"--resume-scene: unparsable task in {src}: {ran_task[:4]}")
            self.env.set_task([o for o, _ in pairs], [rc for _, rc in pairs])
            uw.get_info()

        # 3. next task: the loop switches task before that boundary's resets
        objs, receps = self.scheduler.get_next_tasks()
        self.env.set_task(objs, receps)

        # 4. that boundary's HSR
        n_hsr = 0
        if self.args.reset_unsuitable:
            before = self.env.reset_strategy.reset_unsuitable_count
            self.env.reset_unsuitable_envs(respawn_ids=self._scene_ids(
                None, "respawn", episode=prior_episode, segment=last_seg))
            n_hsr = self.env.reset_strategy.reset_unsuitable_count - before
            self.env.reset_strategy.reset_unsuitable_count = before

        # 5. EER
        obs = self.env.reset_robot() if self.args.reset_robot else self.env.get_obs_image()
        print(f"[RESUME-SCENE] restored {len(per_actor)} actors x envs from {src} "
              f"(episode {prior_episode}, segment {last_seg}, total_steps {rec_steps}); "
              f"replayed HSR respawned {n_hsr} envs (not counted)")
        return obs

    @staticmethod
    def _cli_provided(field_name):
        """Check if a CLI flag was explicitly passed (heuristic: present in sys.argv).

        Handles both --field_name and --field-name variants (tyro uses dashes).
        """
        import sys
        dash_name = field_name.replace("_", "-")
        return any(f"--{field_name}" in arg or f"--{dash_name}" in arg for arg in sys.argv)

    def _validate_args(self):
        args = self.args
        assert args.segment_len > 0, "segment_len must be positive"
        assert args.num_envs > 0, "num_envs must be positive"
        assert args.max_episodes > 0, "max_episodes must be positive"
        assert args.episode_len % args.segment_len == 0, \
            f"episode_len ({args.episode_len}) must be divisible by segment_len ({args.segment_len})"
        assert args.task_len % args.segment_len == 0, \
            f"task_len ({args.task_len}) must be divisible by segment_len ({args.segment_len})"
        assert args.episode_len % args.task_len == 0, \
            f"episode_len ({args.episode_len}) must be divisible by task_len ({args.task_len})"
        assert args.ppo_update_len % args.task_len == 0, \
            f"ppo_update_len ({args.ppo_update_len}) must be divisible by task_len ({args.task_len})"
        assert args.reset_mode in ("per_episode", "none"), \
            f"reset_mode must be 'per_episode' or 'none', got '{args.reset_mode}'"
        assert args.alg_name in ("ppo", "grpo"), \
            f"alg_name must be 'ppo' or 'grpo', got '{args.alg_name}'"
        assert args.grpo_group_scope in ("batch", "scene", "task"), \
            f"grpo_group_scope must be 'batch', 'scene' or 'task', got '{args.grpo_group_scope}'"
        assert args.grpo_std_scope in ("group", "global", "none"), \
            f"grpo_std_scope must be 'group', 'global' or 'none', got '{args.grpo_std_scope}'"
        assert args.segment_pose_phase in ("start", "end", "both"), \
            f"segment_pose_phase must be 'start', 'end' or 'both', got '{args.segment_pose_phase}'"
        assert args.backward_goal in ("table", "recep", "mixed"), \
            f"backward_goal must be 'table', 'recep' or 'mixed', got '{args.backward_goal}'"
        assert 0.0 <= args.backward_recep_prob <= 1.0, \
            f"backward_recep_prob must be in [0, 1], got {args.backward_recep_prob}"
        if args.backward_goal != "table" and not args.enable_backward:
            raise ValueError(
                f"--backward-goal {args.backward_goal} perturbs the LSR reset goal, "
                f"but --enable-backward is off so no reset segment ever runs. "
                f"Add --enable-backward (or use a reset mode that includes LSR: "
                f"LSR, HSR+LSR, noep+LSR — plain `noep` has no LSR segment)."
            )
        if (args.reset_mode == "none" and args.reset_unsuitable
                and not args.enable_backward):
            # `noep` without LSR: HSR respawns only what its detector flags, so an
            # object resting on its target receptacle is never moved back and start
            # states drift toward tasks that are already satisfied when a segment
            # opens. Such a segment scores success=1.0 without the policy acting.
            print("[WARN] reset_mode=none + reset_unsuitable + no LSR (`noep`) — "
                  "HSR never respawns a successfully PLACED object, so start "
                  "states drift toward already-satisfied tasks and both reward "
                  "and rollout success rate become optimistic over training. "
                  "Compare against noep+LSR (--enable-backward), whose reset "
                  "segment is the only mechanism that restores the initial "
                  "condition; see README 'Reset-mode legend'.")
        if args.reset_mode == "none" and not args.reset_unsuitable:
            # Non-episodic without HSR: nothing recovers an env whose objects fell off
            # the table.
            print("[WARN] reset_mode=none + reset_unsuitable=False — stuck "
                  "envs will not recover via HSR; training may degrade if "
                  "objects accumulate in impossible states.")

    def _write_eval_report(self, header, results):
        """Appends eval results to the eval report file."""
        report_path = str(self.glob_dir / self.args.eval_report)
        with open(report_path, "a") as f:
            f.write(header)
            for task_name, stats in results:
                success = stats.get("success", 0.0)
                grasp = stats.get("consecutive_grasp", 0.0)
                obj_grasped = stats.get("is_src_obj_grasped", 0.0)
                f.write(f"  {task_name:<45s} success: {success:.4f}  grasp: {grasp:.4f}  obj_grasped: {obj_grasped:.4f}\n")
            f.write("\n")

    @torch.no_grad()
    def _get_action(self, obs, instruct, deterministic=False):
        """Processes observations in micro-batches to save activation VRAM."""
        total_batch = obs.shape[0]
        values, actions, logprobs = [], [], []

        for i in range(0, total_batch, self.args.buffer_inferbatch):
            obs_batch = obs[i:i + self.args.buffer_inferbatch]
            instruct_batch = instruct[i:i + self.args.buffer_inferbatch]
            
            val, act, logp = self.policy.get_action(
                {"image": obs_batch, "task_description": instruct_batch}, 
                deterministic=deterministic
            )
            values.append(val)
            actions.append(act)
            logprobs.append(logp)

        return torch.cat(values, dim=0), torch.cat(actions, dim=0), torch.cat(logprobs, dim=0)

    def run_standalone_eval(self, single=False):
        self.oom_context = {"phase": "standalone_eval"}
        return self._run_standalone_eval(single)

    def _run_standalone_eval(self, single=False):
        """`--eval-single` / `--eval-sequential`: the same evaluator as eval_only.py.
        `--eval-single` forces mode=single over whatever `eval.mode` says."""
        import sys as _sys
        from evaluation.plan import build_plan, build_scenes, checkpoint_progress, resolve_eval_settings
        from evaluation.sequential import SequentialEvaluator

        a = self.args
        groups = self.yaml_config.groups if (self.yaml_config and self.yaml_config.groups) else None
        settings = resolve_eval_settings(a, self.yaml_config.eval if self.yaml_config else None,
                                         _sys.argv[1:])
        if single:
            settings.mode, settings.sources["mode"] = "single", "cli(--eval-single)"
        from evaluation.provenance import check_against_training, find_training_config
        from envs.config import load_cronos_config
        provenance = dict(config_path=a.config_path, config_source="cli", checkpoint=a.vla_load_path,
                          **find_training_config(a.vla_load_path, Path(__file__).resolve().parent))
        if getattr(self, "_eval_policy_args", None):
            provenance["policy_args"] = self._eval_policy_args
        if self.yaml_config is not None:
            check_against_training(self.yaml_config, provenance, load_cronos_config, a.allow_config_mismatch)
        scenes = build_scenes(self.scheduler.group_states, a.num_envs,
                              env_n=a.env_n, env_m=a.env_m, group_specs=groups,
                              fan_out=self.scheduler.fan_out)
        plan = build_plan(scenes, settings, num_envs=a.num_envs, segment_len=a.segment_len, seed=a.seed)
        plan.provenance = provenance
        from evaluation.plan import plan_fingerprint
        from evaluation.provenance import scene_definition
        plan.fingerprint = plan_fingerprint(plan, dict(
            checkpoint=str(Path(a.vla_load_path).resolve()) if a.vla_load_path else "",
            policy=a.policy, vla_path=a.vla_path, vla_unnorm_key=a.vla_unnorm_key, vla_lora_rank=a.vla_lora_rank,
            vla_temperature_eval=a.vla_temperature_eval, action_chunk=1,
            buffer_inferbatch=a.buffer_inferbatch, env_id=a.env_id, obj_set=a.obj_set,
            scene_definition=scene_definition(self.yaml_config) if self.yaml_config else None,
        ))
        episode, total_steps, src = checkpoint_progress(a.vla_load_path)
        print(f"[eval] checkpoint progress: episode={episode} total_steps={total_steps} ({src})")
        result = SequentialEvaluator(
            plan=plan, env=self.env, glob_dir=self.glob_dir,
            act_fn=lambda obs, instr: self._get_action(obs, instr, deterministic=True)[1],
            prep_rollout=self.policy.prep_rollout, obj_set=a.obj_set,
            episode=episode, total_steps=total_steps, report_name=a.eval_report,
            oom_context=self.oom_context,
        ).run()
        if result["wandb"]:
            wandb.log(result["wandb"], step=total_steps)
        return result

    def _scene_ids(self, obj_set, kind, **fields):
        """Per-env scene ids for one reset / respawn, or None under --legacy-rng.

        Keyed by (seed, kind, fields) only — see `envs/rng_streams.scene_ids`.
        `rand_8` shares one layout across each block of 8 envs, as the env's own
        draw does (`rand_id.repeat(8)`).
        """
        if self.args.legacy_rng:
            return None
        n = self.args.num_envs
        if obj_set == "rand_8":
            return rng_streams.scene_ids(self.args.seed, n // 8, kind, **fields) * 8
        return rng_streams.scene_ids(self.args.seed, n, kind, **fields)

    def eval_all_groups(self, iteration, obj_set, prefix="eval", eval_point=None):
        """Evaluate all groups using per-env rotation.

        Assignment formula:
            task_for_env_i_at_episode_e = eval_tasks[(i % n_eval_tasks + e) % n_eval_tasks]
        where i is the env index within its group.

        Each env resets between episodes. Results are accumulated per (group, task)
        and averaged at the end.

        `eval_point` is the number of training episodes completed when this eval
        runs; it keys the eval layouts. Defaults to `iteration + 1`; the
        eval-at-start pass passes its own start episode.

        Returns: list of (g_idx, group_name, task, n_samples, stats_dict) tuples.
        """
        if eval_point is None:
            eval_point = iteration + 1
        outer_context = dict(self.oom_context)
        self.oom_context = {"phase": "train_eval", "iteration": iteration, "domain": obj_set}
        result = self._eval_all_groups(iteration, obj_set, prefix, eval_point)
        # Restored on the success path only: on a CUDA OOM the context must
        # still read `train_eval` when `main()` writes the report.
        self.oom_context = outer_context
        return result

    def _eval_all_groups(self, iteration, obj_set, prefix, eval_point):
        self.policy.prep_rollout()

        per_group_evals = self.scheduler.get_eval_tasks_per_group()
        n_groups = len(per_group_evals)
        num_eps = self.args.num_eval_episode

        # Pre-extract (obj, recep) for each group's eval tasks + per-group sizes
        group_eval_info = []  # [(g_name, g_size, [(task_str, obj, recep), ...]), ...]
        group_starts = []     # cumulative env start indices
        offset = 0
        for g_name, g_size, g_tasks in per_group_evals:
            tasks_info = []
            for task in g_tasks:
                obj, recep = TaskScheduler._extract_obj_recep(task)
                tasks_info.append((task, obj, recep))
            group_eval_info.append((g_name, g_size, tasks_info))
            group_starts.append(offset)
            offset += g_size

        # Accumulate results: (g_name, task_str) -> {"success": [0,1,1,...], ...}
        accum = {}
        for g_name, g_size, tasks_info in group_eval_info:
            for task_str, _, _ in tasks_info:
                accum[(g_name, task_str)] = defaultdict(list)

        # Log rotation table on first call
        print(f"  Eval rotation: {num_eps} episodes, {n_groups} groups")
        for g_idx, (g_name, g_size, tasks_info) in enumerate(group_eval_info):
            n_tasks = len(tasks_info)
            print(f"  [{g_name}] {n_tasks} eval tasks, {g_size} envs "
                  f"({g_size // n_tasks} envs/task/ep, "
                  f"{num_eps * g_size // n_tasks} samples/task total)")
            for t_idx, (task_str, _, _) in enumerate(tasks_info):
                print(f"    T{t_idx}: {task_str}")

        for ep in range(num_eps):
            # Build per-env task assignment for this episode using rotation formula
            envs_obj = []
            envs_recep = []
            env_task_map = [None] * self.args.num_envs  # env_idx -> (g_idx, task_str)

            for g_idx, (g_name, g_size, tasks_info) in enumerate(group_eval_info):
                n_tasks = len(tasks_info)
                g_start = group_starts[g_idx]
                for local_i in range(g_size):
                    t_idx = (local_i % n_tasks + ep) % n_tasks
                    task_str, obj, recep = tasks_info[t_idx]
                    envs_obj.append(obj)
                    envs_recep.append(recep)
                    env_task_map[g_start + local_i] = (g_idx, g_name, task_str)

            # Pad remainder envs (if total per-group sizes < num_envs). Padded envs
            # are stepped but excluded from the per-(group, task) accumulators
            # below, so they cost compute without skewing results.
            if len(envs_obj) < self.args.num_envs and ep == 0:
                print(f"[WARN] eval_all_groups: {self.args.num_envs - len(envs_obj)} padding env(s) "
                      f"(per-group num_envs sum to {len(envs_obj)}, num_envs={self.args.num_envs}); "
                      f"they are excluded from the results")
            while len(envs_obj) < self.args.num_envs:
                envs_obj.append(envs_obj[-1])
                envs_recep.append(envs_recep[-1])

            obs, _, _ = self.env.reset(
                obj_set_override=obj_set, skip_scheduler=True,
                layout_ids=self._scene_ids(obj_set, "eval", point=eval_point,
                                           domain=obj_set, round=ep))
            self.env.set_task(envs_obj, envs_recep)
            instruct = self.env.get_language_instructions()

            # Record video for all envs across ALL eval episodes
            record_this_ep = self.args.record_video
            total_group_envs_count = sum(gs for _, gs, _ in group_eval_info)
            if record_this_ep:
                video_frames = {i: [] for i in range(total_group_envs_count)}

            env_infos = defaultdict(list)
            for _ in tqdm(range(self.args.segment_len),
                          desc=f"eval {prefix} ep{ep+1}/{num_eps}", leave=False):
                with torch.no_grad():
                    val, action, logp = self._get_action(obs, instruct, deterministic=True)
                if record_this_ep:
                    for env_i in range(total_group_envs_count):
                        video_frames[env_i].append(obs[env_i].cpu().numpy().copy())
                obs, reward, truncated, env_info = self.env.step(action)
                if "episode" in env_info:
                    for k, v in env_info["episode"].items():
                        env_infos[k] += v

            # Save eval videos: eval_videos/ep{outer_ep}/{prefix}/eval_ep{ep+1}/env{i}.mp4
            if record_this_ep:
                # Append the final post-step obs, so each eval video has T+1 frames and
                # shows the end state.
                for env_i in range(total_group_envs_count):
                    video_frames[env_i].append(obs[env_i].cpu().numpy().copy())
                eval_video_dir = (self.glob_dir / "eval_videos"
                                  / f"ep{iteration + 1}" / prefix / f"eval_ep{ep + 1}")
                eval_video_dir.mkdir(parents=True, exist_ok=True)
                for env_i, frames in video_frames.items():
                    if frames:
                        images_to_video(frames, str(eval_video_dir),
                                        f"env{env_i}", fps=10, verbose=False)

            # Distribute per-env results to per-(group, task) accumulators
            total_group_envs = sum(gs for _, gs, _ in group_eval_info)
            for env_idx in range(min(len(env_task_map), total_group_envs)):
                entry = env_task_map[env_idx]
                if entry is None:
                    continue
                _, g_name_r, task_str = entry
                for k, vals in env_infos.items():
                    if env_idx < len(vals):
                        accum[(g_name_r, task_str)][k].append(vals[env_idx])

        # Compute mean stats per (group, task) and build results
        results = []
        for g_idx, (g_name, g_size, tasks_info) in enumerate(group_eval_info):
            n_tasks = len(tasks_info)
            n_samples = num_eps * g_size // n_tasks
            for task_str, _, _ in tasks_info:
                key = (g_name, task_str)
                stats = {k: float(np.mean(v)) for k, v in accum[key].items()}
                actual_samples = len(accum[key].get("success", []))
                print(f"  [{g_name}] {task_str} "
                      f"({actual_samples} samples): "
                      f"success={stats.get('success', 0.0):.4f} "
                      f"grasp={stats.get('consecutive_grasp', 0.0):.4f}")
                results.append((g_idx, g_name, task_str, n_samples, stats))

        return results

    def _flush_rollout_rows(self):
        """Backfill GAE-derived columns onto pending rows, then write them out.

        Must run after `buffer.compute_gae()` and before `buffer.reset()` — the
        arrays are only valid in that window.

        The buffer lays segments out along its env axis: `end_segment()` advances
        `curr_env` by `num_envs` per segment, so buffer slot `k` is segment
        `k // num_envs`, env `k % num_envs`. `_pending_rollout_rows` is appended
        in exactly that order (segment-major, env-minor), so row index == slot
        index and no key matching is needed. Rows beyond the buffer's filled
        width keep empty GAE columns rather than borrowing another segment's.
        """
        rows = getattr(self, "_pending_rollout_rows", None)
        if not rows:
            return
        n_slots = self.buffer.num_env
        if n_slots > 0:
            # Mean over the segment's timesteps, per buffer slot.
            returns = self.buffer.returns[:, :n_slots, 0].mean(axis=0)
            values = self.buffer.value_preds[:-1, :n_slots, 0].mean(axis=0)
            advs = self.buffer.advantages[:, :n_slots, 0].mean(axis=0)
            for k, row in enumerate(rows):
                if k >= n_slots:
                    break
                row["return_gae"] = float(returns[k])
                row["value_mean"] = float(values[k])
                row["advantage_mean"] = float(advs[k])
        self.recorder.log_rollout_segments(rows)
        self._pending_rollout_rows = []

    def _run_ppo_update(self, ppo_log_path):
        """Runs one policy update on the current buffer, then resets it.

        Name kept as `_run_ppo_update` under GRPO too: `tools/bench_rollout.py`
        monkey-patches this method by name to time the update phase.
        """
        outer_phase = self.oom_context.get("phase")
        self.oom_context["phase"] = f"{self.args.alg_name}_update"
        # The only algorithm-dependent step: how `returns` / `advantages` are
        # filled. Everything downstream (row flush, minibatch generator,
        # train_epoch contract, result aggregation) is shared.
        if self.args.alg_name == "grpo":
            self.buffer.compute_grpo_returns(
                group_ids=self._grpo_group_ids(self.buffer.num_env),
                fix=self.args.alg_grpo_fix,
                std_scope=self.args.grpo_std_scope,
            )
        else:
            self.buffer.compute_gae()
        # Drain the rollout rows for the segments this update covers while the
        # returns/advantages arrays are still live (buffer.reset() invalidates
        # them below).
        self._flush_rollout_rows()
        self.policy.prep_training()
        train_results = []
        for _ in range(self.args.alg_ppo_epoch):
            train_results.extend(self.trainer.train_epoch(self.buffer, log_path=ppo_log_path))
        self.buffer.reset()
        self.policy.prep_rollout()
        self.oom_context["phase"] = outer_phase
        return train_results

    def run_rollout(self, ppo_log_path=None, episode=0, episode_base_steps=0, episode_base_resets=0):
        """Run one episode: rollout with task switching and resets at segment
        boundaries, and a policy update every ppo_update_len steps."""
        self.oom_context = {"phase": "rollout", "episode": episode, "segment": 1}
        self.policy.prep_rollout()

        # reset_mode=none skips env.reset() after the first episode.
        # The sim continues from the live state; only reset_unsuitable + task
        # switching drive state changes.
        if self.args.reset_mode == "none" and hasattr(self, '_no_reset_obs'):
            obs = self._no_reset_obs
            instruct = self.env.get_language_instructions()
        else:
            obs, instruct, _ = self.env.reset(
                layout_ids=self._scene_ids(self.args.obj_set, "episode", episode=episode))
            if getattr(self, "_resume_scene_pending", False):
                self._resume_scene_pending = False
                obs = self._restore_scene_from_pose(episode - 1)
                instruct = self.env.get_language_instructions()
                self._resume_scene_done = True
        self.buffer.warmup(obs, instruct)

        # Start of segment 1, after the episode's `env.reset()` (or, under
        # reset_mode=none, the state inherited from the previous episode).
        if self._pose_recording_enabled():
            self._record_segment_pose(episode, 0, episode_base_steps, phase="start")

        self._video_envs = list(range(self.args.num_envs))
        self.video_frames = {i: [] for i in self._video_envs}

        # with fan_out, each YAML group is internally split by the scheduler.
        # num_groups here = total sub-groups across all YAML groups (for logging only).
        if self.scheduler.fan_out:
            self.num_groups = sum(
                len(gs.task_pool) for gs in self.scheduler.group_states)
        else:
            self.num_groups = self.args.num_groups if self.args.num_groups > 0 else len(self.scheduler.task_pool)

        forward_count = 1
        segment_id = 0
        steps_since_ppo = 0
        all_train_results = []

        objs, receps = self.scheduler.get_next_tasks()
        self.last_info = {}
        info = {}

        # Per-task rollout metrics, keyed by the (obj, recep) pair that was active
        # during the segment; logged as `rollout/<task>/...` by `train()`.
        self._rollout_per_task = {}        # {(prefix, obj, recep): {metric: [floats]}}

        # Per-env, per-segment record for rollout_success.csv. `reward_sum` is the sum
        # of the shaped reward (a potential difference), i.e. the training signal; the
        # discounted sum is tracked separately.
        seg_reward_sum = torch.zeros(self.args.num_envs, device=self.device)
        seg_disc_return = torch.zeros(self.args.num_envs, device=self.device)
        seg_step = 0                        # steps elapsed inside current segment
        # Rows wait here until the PPO update computes GAE for their segment;
        # `_run_ppo_update` fills in return_gae/value/advantage and flushes.
        self._pending_rollout_rows = []

        # env index -> YAML group name, so each row can be attributed to the
        # group whose objects/background that env is running.
        if self.yaml_config and self.yaml_config.groups:
            from envs.config import get_group_starts
            _starts = get_group_starts(self.yaml_config.groups)
            env_group = []
            for gi, g in enumerate(self.yaml_config.groups):
                env_group.extend([g.name] * (_starts[gi + 1] - _starts[gi]))
            env_group += ["default"] * max(0, self.args.num_envs - len(env_group))
        else:
            env_group = ["default"] * self.args.num_envs

        for step_idx in tqdm(range(self.args.episode_len), desc="Rollout", leave=False):
            # 1. Action
            with torch.no_grad():
                value, action, logprob = self._get_action(obs, instruct, deterministic=False)

            # 2. Environment step
            next_obs, reward, truncated, info = self.env.step(action)

            # 3. Buffer
            self.buffer.insert(next_obs, action, logprob, value, reward, 1.0 - truncated.float())

            # 3b. Per-env reward sums for rollout_success.csv
            r_flat = reward.reshape(-1).to(seg_reward_sum.dtype)
            seg_reward_sum += r_flat
            seg_disc_return += (self.args.buffer_gamma ** seg_step) * r_flat
            seg_step += 1

            # 4. Video: the post-step obs, so every frame is at least one physics
            # step past any reset (the camera buffer is stale right after one).
            if self.args.record_video:
                for i in self._video_envs:
                    self.video_frames[i].append(next_obs[i].cpu().numpy().copy())

            # 5. Segment boundary
            if (step_idx + 1) % self.args.task_len == 0:
                self.oom_context["segment"] = (step_idx + 1) // self.args.task_len + 1
                # Per-task outcomes, read before the scheduler advances:
                # `info["episode"]` is filled at this boundary and belongs to the
                # pair that just ran.
                ep_info = info.get("episode", {}) if isinstance(info, dict) else {}
                # Goal mode of the segment that just ended, per env.
                seg_modes = self.env.reward_shaper.mode.reshape(-1).tolist()
                if ep_info:
                    for env_i in range(self.args.num_envs):
                        if env_i >= len(objs) or env_i >= len(receps):
                            continue
                        # Reset segments are bucketed separately: the env scores
                        # `success` against the pair it currently targets, which is
                        # not the forward task.
                        prefix = "rollout" if seg_modes[env_i] == 0 else "rollout_reset"
                        key = (prefix, objs[env_i], receps[env_i])
                        slot = self._rollout_per_task.setdefault(
                            key, {"success": [], "consecutive_grasp": [], "is_src_obj_grasped": []}
                        )
                        for metric in ("success", "consecutive_grasp", "is_src_obj_grasped"):
                            vals = ep_info.get(metric)
                            if vals is not None and env_i < len(vals):
                                slot[metric].append(float(vals[env_i]))

                # Per-env row for rollout_success.csv: `success` is the segment-final
                # value, as in eval. `return_gae` is backfilled by `_run_ppo_update`.
                seg_total_steps = episode_base_steps + (step_idx + 1) * self.args.num_envs
                r_sum = seg_reward_sum.tolist()
                d_ret = seg_disc_return.tolist()

                def _metric(name, env_i):
                    """Per-env terminal value, or '' when the env didn't report."""
                    vals = ep_info.get(name)
                    return float(vals[env_i]) if vals and env_i < len(vals) else ""

                for env_i in range(self.args.num_envs):
                    obj_i = objs[env_i] if env_i < len(objs) else ""
                    rec_i = receps[env_i] if env_i < len(receps) else ""
                    self._pending_rollout_rows.append({
                        "episode": episode,
                        "segment": segment_id + 1,
                        "total_steps": seg_total_steps,
                        # `soft_reset_count` is already cumulative across the run.
                        "total_resets": self.hard_reset_count + self.soft_reset_count,
                        "env_idx": env_i,
                        "group": env_group[env_i] if env_i < len(env_group) else "default",
                        "task": f"put {obj_i} on {rec_i}",
                        "obj": obj_i,
                        "recep": rec_i,
                        # `success` is scored against the pair the env currently targets:
                        #   forward         the scheduled task
                        #   backward        "put X on table": scored on the forward pair, so 0
                        #   backward_recep  the object reached the other receptacle
                        # Filter `direction == 'forward'` for a curve comparable to eval.
                        "direction": _DIRECTION_LABEL.get(
                            seg_modes[env_i] if env_i < len(seg_modes) else 0, "forward"),
                        "success": _metric("success", env_i),
                        "consecutive_grasp": _metric("consecutive_grasp", env_i),
                        "is_src_obj_grasped": _metric("is_src_obj_grasped", env_i),
                        "reward_sum": r_sum[env_i],
                        "return_discounted": d_ret[env_i],
                        "return_gae": "",
                        "value_mean": "",
                        "advantage_mean": "",
                    })
                seg_reward_sum.zero_()
                seg_disc_return.zero_()
                seg_step = 0

                # Save the segment's frames before any reset runs.
                if self.args.record_video:
                    self.save_video_segment(iteration=self.iteration, segment_id=segment_id)

                # phase="end": the state the policy produced, before this boundary's resets.
                if self._pose_recording_enabled():
                    self._record_segment_pose(episode, segment_id, seg_total_steps,
                                              phase="end")

                segment_id += 1

                instruct_next = self.env.get_language_instructions()  # still old task
                with torch.no_grad():
                    next_value, _, _ = self._get_action(next_obs, instruct_next, deterministic=False)
                self.buffer.end_segment(next_value)
                steps_since_ppo += self.args.task_len

                # 6. Policy update every ppo_update_len steps
                if steps_since_ppo >= self.args.ppo_update_len and step_idx > 0:
                    results = self._run_ppo_update(ppo_log_path)
                    all_train_results.extend(results)
                    steps_since_ppo = 0

                # Task switching
                if self.args.enable_backward and forward_count >= self.args.backward_interval:
                    # Perturbation: the reset goal is chosen per env; `receps` is
                    # rebound to what actually runs.
                    objs, receps = self.env.set_backward_goals(
                        objs, receps,
                        goal=self.args.backward_goal,
                        recep_prob=self.args.backward_recep_prob,
                        rng=self._backward_rng,
                    )
                    forward_count = 0
                else:
                    self.scheduler.update_index()
                    self.env.set_forward()
                    objs, receps = self.scheduler.get_next_tasks()
                    self.env.set_task(objs, receps)
                    forward_count += 1

                # Resets at the boundary. HSR (object respawn) and EER (robot reset)
                # are independent.
                if self.args.reset_unsuitable:
                    next_obs = self.env.reset_unsuitable_envs(respawn_ids=self._scene_ids(
                        None, "respawn", episode=episode,
                        segment=(step_idx + 1) // self.args.task_len))
                    self.soft_reset_count = self.env.reset_strategy.reset_unsuitable_count
                    print(f"Total unsuitable resets: {self.soft_reset_count}")
                if self.args.reset_robot:
                    next_obs = self.env.reset_robot()
                else:
                    # EER off: `reset_robot()` is what restarts the env's step counter,
                    # and `truncated` feeds the buffer's masks. `begin_segment()`
                    # restarts the counter without moving the robot.
                    self.env.begin_segment()

                # phase="start": the state the next segment begins from, after the resets.
                if self._pose_recording_enabled() and step_idx + 1 < self.args.episode_len:
                    self._record_segment_pose(episode, segment_id, seg_total_steps,
                                              phase="start")

                instruct = self.env.get_language_instructions()
                if self.yaml_config and self.yaml_config.groups:
                    from envs.config import get_group_starts
                    g_starts = get_group_starts(self.yaml_config.groups)
                    n_yaml_groups = len(self.yaml_config.groups)
                else:
                    n_yaml_groups = 1
                    g_starts = [0]
                group_instrs = [instruct[g_starts[g]] for g in range(n_yaml_groups)]
                print(f"Step {step_idx + 1}: switch instruction to  {' '.join(group_instrs)}")

                gc.collect()
                torch.cuda.empty_cache()

                if step_idx + 1 < self.args.episode_len:
                    self.buffer.warmup(next_obs, instruct)

            obs = next_obs

        # Final PPO update on remaining buffer (if any data left)
        if self.buffer.num_env > 0:
            results = self._run_ppo_update(ppo_log_path)
            all_train_results.extend(results)

        # stash live obs for reset_mode=none so next episode skips env.reset
        self._no_reset_obs = obs

        return all_train_results

    def train(self):
        """Main training loop coordinating rollouts and PPO updates."""
        start_episode = self.args.resume_episode
        end_episode = start_episode + self.args.max_episodes

        # Stopping conditions are per-run budgets; adding the checkpoint's totals
        # gives absolute ceilings.
        prior_steps = getattr(self, 'prior_total_steps',
                              start_episode * self.args.episode_len * self.args.num_envs)
        prior_resets = self.hard_reset_count + self.soft_reset_count

        # max_steps: 0 = derive from max_episodes (default). Counted from the
        # checkpoint's total, which may come from runs with another episode_len.
        if self.args.max_steps <= 0:
            abs_max_steps = prior_steps + (self.args.max_episodes * self.args.episode_len
                                           * self.args.num_envs)
        else:
            abs_max_steps = prior_steps + self.args.max_steps

        # max_reset: relative budget for THIS run
        abs_max_reset = prior_resets + self.args.max_reset

        print(f"Training {self.args.max_episodes} episodes ({start_episode + 1} → {end_episode}), "
              f"max_steps={abs_max_steps} (prior={prior_steps} + budget={self.args.max_steps}), "
              f"max_reset={abs_max_reset} (prior={prior_resets} + budget={self.args.max_reset})")

        # eval before first training episode (e.g. to measure pretrained checkpoint)
        if self.args.eval_at_start:
            total_steps_0 = prior_steps
            total_resets_0 = prior_resets
            eval_log = {"episode": start_episode, "total_steps": total_steps_0, "total_resets": total_resets_0}
            report_header = (
                f"{'=' * 50}\n"
                f"Eval-at-start | Steps {total_steps_0} | Resets {total_resets_0}\n"
                f"{'=' * 50}\n"
            )

            def _run_eval_start(obj_set, kind_prefix, kind_label):
                print(f"Evaluating {kind_label} at start (steps={total_steps_0}, "
                      f"{self.args.num_eval_episode} episodes)")
                results_raw = self.eval_all_groups(start_episode, obj_set, prefix=kind_prefix,
                                                   eval_point=start_episode)
                results = []
                for g_idx, g_name, task, n_samples, stats in results_raw:
                    scalars = self.recorder.log_eval(
                        episode=start_episode,
                        total_steps=total_steps_0,
                        total_resets=total_resets_0,
                        eval_kind=kind_label,
                        group=g_name,
                        task=task,
                        scene="default",
                        n_envs=n_samples,
                        success=stats.get("success", 0.0),
                        grasp=stats.get("consecutive_grasp", 0.0),
                        obj_grasped=stats.get("is_src_obj_grasped", 0.0),
                    )
                    eval_log.update(scalars)
                    results.append((task, stats))
                return results

            in_domain_results = _run_eval_start(self.args.obj_set, "in_domain", "in_domain")
            eval_log.update(self.recorder.build_wandb_eval_panel("in_domain"))
            ood_results = _run_eval_start("rand_ood", "out_of_domain", "out_of_domain")
            eval_log.update(self.recorder.build_wandb_eval_panel("out_of_domain"))
            wandb.log(eval_log, step=total_steps_0)
            self._write_eval_report(report_header + "\nIn-Domain Evaluation:\n", in_domain_results)
            self._write_eval_report("Out-of-Domain Evaluation:\n", ood_results)
            print("Eval-at-start complete.\n")

        for iteration in range(start_episode, end_episode):
            self.iteration = iteration
            episode = iteration + 1  # 1-based absolute

            # 1. Collect Experience + Mid-rollout PPO
            ppo_log_path = str(self.glob_dir / self.args.ppo_log)
            # total_steps = the checkpoint's total + the steps of this run.
            episodes_this_run = iteration - start_episode
            total_steps = prior_steps + (episodes_this_run + 1) * self.args.episode_len * self.args.num_envs
            episode_base_steps = prior_steps + episodes_this_run * self.args.episode_len * self.args.num_envs
            episode_base_resets = self.hard_reset_count + self.soft_reset_count
            with open(ppo_log_path, "a") as f:
                f.write(f"step : {total_steps}\n")

            train_results = self.run_rollout(
                ppo_log_path=ppo_log_path,
                episode=episode,
                episode_base_steps=episode_base_steps,
                episode_base_resets=episode_base_resets,
            )
            # Only count hard resets when env.reset() actually fires — and not
            # when --resume-scene put the prior run's scene back right after it.
            restored = iteration == start_episode and self._resume_scene_done
            if self.args.reset_mode != "none" or (iteration == start_episode and not restored):
                self.hard_reset_count += self.args.num_envs
            total_resets = self.hard_reset_count + self.soft_reset_count
            print(f"Episode {episode}: total_steps={total_steps}, total_resets={total_resets}")

            # durable counters sidecar for resume continuity
            self.recorder.write_counters(
                episode=episode,
                total_steps=total_steps,
                total_resets=total_resets,
            )

            # 3. Logging: the update's minibatches, aggregated.
            if train_results:
                agg = aggregate_train_results(train_results)
                log_payload = {
                    **agg,
                    "episode": episode,
                    "total_steps": total_steps,
                    "total_resets": total_resets,
                }
                # Per-task rollout metrics: one scalar per (obj, recep) pair and metric,
                # averaged over the envs that ran the pair this episode. Forward
                # segments log under `rollout/`, LSR reset segments under `rollout_reset/`.
                for (prefix, obj, recep), metrics in (self._rollout_per_task or {}).items():
                    task_slug = f"{obj}_{recep}".replace(" ", "_").replace("/", "_")
                    for metric_name, vals in metrics.items():
                        if vals:
                            log_payload[f"{prefix}/{task_slug}/{metric_name}"] = (
                                float(sum(vals) / len(vals))
                            )
                wandb.log(log_payload, step=total_steps)

            # 4. Stopping conditions (checked against absolute ceilings)
            exceed_step_limit = total_steps >= abs_max_steps
            exceed_reset_limit = total_resets > abs_max_reset
            should_stop = exceed_step_limit or exceed_reset_limit

            # 5. In-Training Evaluation
            should_eval = (iteration % self.args.eval_interval == self.args.eval_interval - 1
                           or iteration == end_episode - 1
                           or should_stop)

            if should_eval:
                # Per-env rotation eval: each env rotates through the eval tasks,
                # eval_tasks[(i % n_eval_tasks + ep) % n_eval_tasks].
                eval_log = {"episode": episode, "total_steps": total_steps, "total_resets": total_resets}
                report_header = (
                    f"{'=' * 50}\n"
                    f"Episode {episode} | Steps {total_steps} | Resets {total_resets}\n"
                    f"{'=' * 50}\n"
                )

                # Non-episodic: eval's env.reset would re-randomise the scene, so
                # snapshot the live state and restore it after eval.
                saved_env_state = None
                if (self.args.reset_mode == "none"
                        and hasattr(self, '_no_reset_obs')):
                    saved_env_state = self.env.get_env_state()

                def _run_eval_pass(obj_set, kind_prefix, kind_label):
                    """All groups × all tasks simultaneously, num_eval_episode episodes."""
                    print(f"Evaluating {kind_label} at {total_steps} "
                          f"({self.args.num_eval_episode} episodes)")
                    results_raw = self.eval_all_groups(iteration, obj_set, prefix=kind_prefix)
                    results = []
                    for g_idx, g_name, task, n_samples, stats in results_raw:
                        scalars = self.recorder.log_eval(
                            episode=episode,
                            total_steps=total_steps,
                            total_resets=total_resets,
                            eval_kind=kind_label,
                            group=g_name,
                            task=task,
                            scene="default",
                            n_envs=n_samples,
                            success=stats.get("success", 0.0),
                            grasp=stats.get("consecutive_grasp", 0.0),
                            obj_grasped=stats.get("is_src_obj_grasped", 0.0),
                        )
                        eval_log.update(scalars)
                        results.append((task, stats))
                    return results

                in_domain_results = _run_eval_pass(self.args.obj_set, "in_domain", "in_domain")
                eval_log.update(self.recorder.build_wandb_eval_panel("in_domain"))

                ood_results = _run_eval_pass("rand_ood", "out_of_domain", "out_of_domain")
                eval_log.update(self.recorder.build_wandb_eval_panel("out_of_domain"))

                wandb.log(eval_log, step=total_steps)
                self._write_eval_report(report_header + "\nIn-Domain Evaluation:\n", in_domain_results)
                self._write_eval_report("Out-of-Domain Evaluation:\n", ood_results)

                # Refresh the trends dashboard (tools/plot_run_trends.py); a failure is not fatal.
                try:
                    self._refresh_trends_image()
                except Exception as e:
                    print(f"[trends] refresh failed (non-fatal): {type(e).__name__}: {e}")

                # Restore the training scene. set_env_state restores poses but not the
                # per-env task tensors, so re-apply the current task and refresh the obs.
                if saved_env_state is not None:
                    self.env.set_env_state(saved_env_state)
                    objs, receps = self.scheduler.get_next_tasks()
                    self.env.set_task(objs, receps)
                    self._no_reset_obs = self.env.get_obs_image()

            # 6. Checkpoint (includes training progress for resume)
            if ((iteration + 1) % self.args.vla_checkpoint_interval == 0 or should_stop
                    or iteration == end_episode - 1):
                ckpt_path = self.glob_dir / f"episode_{episode:04d}"
                self.policy.save(ckpt_path, extra_state={
                    "resume_episode": episode,
                    "total_steps": total_steps,
                    "hard_reset_count": self.hard_reset_count,
                    "soft_reset_count": self.soft_reset_count,
                })
                # per-checkpoint config + scheduler state
                import shutil, json as _json
                for name in ("run_config.yaml", "experiment_config.yaml"):
                    src_cfg = self.glob_dir / name
                    if src_cfg.exists():
                        shutil.copy2(src_cfg, ckpt_path / name)
                sched_state = self.scheduler.get_state()
                sched_state["task_pool"] = self.scheduler.task_pool  # for human inspection
                (ckpt_path / "scheduler_state.json").write_text(
                    _json.dumps(sched_state, indent=2) + "\n"
                )
                print(f"Checkpoint saved at episode {episode} (steps={total_steps}): {ckpt_path}")

            self.buffer.reset()

            # 7. Break if limit hit (after completing this episode fully)
            if should_stop:
                reason = "step limit" if exceed_step_limit else "reset limit"
                print(f"Stopping ({reason}): steps={total_steps}/{abs_max_steps}, resets={total_resets}/{abs_max_reset}")
                break

        # Final summary
        final_episode = self.iteration + 1
        episodes_done = final_episode - start_episode
        final_steps = prior_steps + episodes_done * self.args.episode_len * self.args.num_envs
        final_resets = self.hard_reset_count + self.soft_reset_count
        print(f"Training complete: episode={final_episode}, total_steps={final_steps}, total_resets={final_resets}")

    def _pose_recording_enabled(self):
        """Whether `segment_pose.csv` is being written at all."""
        return bool(self.args.record_segment_pose or self.args.record_end_of_segment_xyz)

    def _record_segment_pose(self, episode, segment_id, total_steps, phase="end"):
        """Append the scene pose state to glob/segment_pose.csv.

        One row per (env, actor): every object slot, every receptacle slot and the
        gripper, with position xyz + quaternion wxyz.

        `phase` is the side of the boundary the row describes:

            phase="end"    before this boundary's resets: the state the policy
                           produced.
            phase="start"  after them (HSR respawn, EER, and at an episode boundary
                           the full `env.reset()`): the state the next segment
                           begins from.

        `--segment-pose-phase` selects which are written; the default writes both.
        `episode` arrives 1-based; `segment_id` arrives 0-based and is written
        1-based. Hidden slots (a group declaring fewer objects than the batch-wide
        N) write NaN, so every segment contributes the same number of rows.
        """
        want = self.args.segment_pose_phase
        if want != "both" and phase != want:
            return

        unwrapped = self.env.env.unwrapped
        if not hasattr(unwrapped, "get_all_slot_poses"):
            # Per-slot coverage needs `_all_carrot_ids` / `_all_plate_ids`; fail at the
            # first boundary rather than record nothing.
            raise AttributeError(
                f"--record-segment-pose requires an env exposing "
                f"get_all_slot_poses() (GenericNxMPickPlace and subclasses, "
                f"e.g. PickPlaceNxM-v1); got {type(unwrapped).__name__}."
            )
        poses = unwrapped.get_all_slot_poses()
        try:
            instr = self.env.get_language_instructions()
        except Exception:
            instr = [""] * self.args.num_envs

        SegmentPoseWriter(self.glob_dir / "segment_pose.csv").write(
            poses, instr, self.args.num_envs,
            episode=episode, segment=segment_id + 1, phase=phase, total_steps=total_steps,
        )

    def _refresh_trends_image(self):
        """Re-render the trends dashboards after an eval point.

        Writes `trends.png` (task performance, policy drift, value-head explained
        variance) and `trends_per_task.png` (one panel per task) to the run's glob
        dir and to `<repo>/reports/figures/<date>_<ALG>-trends*.png`.
        """
        cronos_root = Path(__file__).resolve().parent           # <repo>/CRONOS
        sys.path.insert(0, str(cronos_root))
        from tools.plot_run_trends import render as _render_trends
        from tools.plot_run_trends import render_per_task as _render_trends_per_task

        # Total episodes launched, for the title's "live @ ep<N>/<total>".
        max_eps = self.args.resume_episode + self.args.max_episodes
        tag = self.args.alg_name.upper()
        date = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        report_figs = (cronos_root.parent / "reports" / "figures").resolve()
        out_path = report_figs / f"{date}_{tag}-trends.png"
        out_path_pt = report_figs / f"{date}_{tag}-trends-per_task.png"

        wandb_entity = os.environ.get("WANDB_ENTITY", wandb.run.entity if wandb.run else None)
        wandb_project = os.environ.get("WANDB_PROJECT", wandb.run.project if wandb.run else None)
        run_id = wandb.run.id if wandb.run else None

        # Resumed run: chain the prior wandb run and its eval_success.csv, so the
        # dashboard covers the whole training.
        extra_run_ids = []
        extra_eval_csvs = []
        resume_from = getattr(self.args, "resume_from", "")
        if resume_from:
            prior_glob = Path(resume_from).parent       # `.../<glob>/`
            prior_eval_csv = prior_glob / "eval_success.csv"
            if prior_eval_csv.exists():
                extra_eval_csvs.append(str(prior_eval_csv))
            prior_run_dir = prior_glob.parent           # `.../wandb/run-<ts>-<id>`
            try:
                prior_run_id = prior_run_dir.name.split("-")[-1]
                if prior_run_id and prior_run_id != run_id:
                    extra_run_ids.append(prior_run_id)
            except Exception:
                pass

        _render_trends(self.glob_dir, max_eps, out_path,
                       entity=wandb_entity, project=wandb_project, run_id=run_id,
                       extra_run_ids=extra_run_ids, extra_eval_csvs=extra_eval_csvs)
        _render_trends_per_task(self.glob_dir, max_eps, out_path_pt,
                                entity=wandb_entity, project=wandb_project, run_id=run_id,
                                extra_run_ids=extra_run_ids, extra_eval_csvs=extra_eval_csvs)

    def save_video_segment(self, iteration, segment_id):
        """Saves current video buffer to glob/train_videos/ (first env per group)."""
        render_dir = self.glob_dir / "train_videos" / f"rollout_ep{iteration + 1}_seg{segment_id + 1}"
        render_dir.mkdir(parents=True, exist_ok=True)

        for i in self._video_envs:
            frames = self.video_frames[i]
            if len(frames) > 0:
                images_to_video(frames, str(render_dir), f"env{i}", fps=10, verbose=False)
                self.video_frames[i] = []

def main():
    args = tyro.cli(Args)
    runner = None
    try:
        runner = CronosRunner(args)
        if args.eval_single or args.eval_sequential:
            runner.run_standalone_eval(single=args.eval_single)
        else:
            runner.train()
    except BaseException as e:
        if is_oom(e):
            out_dir = getattr(runner, "glob_dir", None) or (Path(args.wandb_dir) if args.wandb_dir else None)
            context = getattr(runner, "oom_context", {"phase": "init"})
            write_oom_report(e, out_dir, context, args=args)
        raise

if __name__ == "__main__":
    main()
