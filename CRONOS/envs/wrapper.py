import gymnasium as gym
import numpy as np
import torch
from .reset import ResetStrategy
from .reward import RewardShaper
from .unsuitable import build_workspace_aabb
from . import stack_cube

class CronosWrapper:
    """Unified environment wrapper for CRONOS, integrating decoupled modules."""

    def __init__(self, args, unnorm_state, task_suite, device=None, task_scheduler=None,
                 group_specs=None, unsuitable_detector_cfg=None, action_tokenizer=None):
        self.args = args
        self.unnorm_state = unnorm_state
        self.num_envs = args.num_envs
        self.device = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        env_config = dict(
            id=args.env_id,
            num_envs=args.num_envs,
            obs_mode="rgb+segmentation",
            control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
            sim_backend="gpu",
            sim_config={"sim_freq": 500, "control_freq": 5},
            max_episode_steps=args.segment_len,
            sensor_configs={"shader_pack": "default"},
        )
        # (N, M) shape of PickPlaceNxM-v1
        if args.env_id == "PickPlaceNxM-v1":
            env_config["N"] = getattr(args, "env_n", 2)
            env_config["M"] = getattr(args, "env_m", 1)
        elif args.env_id == stack_cube.ENV_ID:
            env_config.update(stack_cube.gym_kwargs(args))
        # Named scene (lighting / overlay)
        scene_name = getattr(args, "scene", "")
        if scene_name:
            from .scenes import get_scene
            env_config["scene_spec"] = get_scene(scene_name)
        self.env = gym.make(**env_config)

        import random
        random.seed(self.args.seed)
        self.rand_episode_id = random.randint(0, 1000)

        # Per-group object / receptacle indices -> per-env tensors
        self.group_specs = group_specs  # List[GroupSpec] or None
        self._build_per_env_indices()

        # Seeding reset, with obj_set and the object / receptacle indices so the
        # task pool matches training.
        options = self._build_options()
        options["episode_id"] = torch.full((self.num_envs,), self.rand_episode_id, dtype=torch.long, device=self.device)
        self.env.reset(seed=[self.args.seed * 1000 + i for i in range(self.args.num_envs)], options=options)
        
        self.suite = task_suite
        self.scheduler = task_scheduler
        # A YAML `unsuitable_detector` block (workspace bounds) wins over the
        # detector named on the command line.
        if unsuitable_detector_cfg is not None:
            name = unsuitable_detector_cfg.get("name", "workspace_aabb")
            if name == "workspace_aabb":
                detector = build_workspace_aabb(unsuitable_detector_cfg)
            else:
                detector = name
        else:
            detector = getattr(args, "unsuitable_detector", "low_z")
        # HSR respawn scope: the YAML value wins over the CLI default.
        scope = getattr(args, "hsr_reset_scope", "per_env")
        if unsuitable_detector_cfg is not None and "reset_scope" in unsuitable_detector_cfg:
            scope = unsuitable_detector_cfg["reset_scope"]
        self.reset_strategy = ResetStrategy(
            self.env,
            self.num_envs,
            self.device,
            detector=detector,
            reset_scope=scope,
        )
        self.reward_shaper = RewardShaper(self.num_envs, self.device)
        
        # Binning for action processing
        bins = np.linspace(-1, 1, 256)
        self.bin_centers = (bins[:-1] + bins[1:]) / 2.0

        # OpenVLA: None, tokens are decoded with `bin_centers`. SpatialVLA: its
        # action tokenizer, which decodes 3 token ids into a [B, 7] action.
        self.action_tokenizer = action_tokenizer

    def _build_per_env_indices(self):
        """Build per-env object/plate index tensors from group_specs.

        When group_specs is provided and groups have per-group obj/recep,
        creates per-env tensors. Otherwise falls back to global args scalars.
        """
        if not self.group_specs:
            # No group specs — use global scalar args (default path)
            self._per_env_obj = None
            self._per_env_plate = None
            return

        from envs.config import get_group_starts
        group_starts = get_group_starts(self.group_specs)
        env_n = getattr(self.args, "env_n", 2)
        env_m = getattr(self.args, "env_m", 1)

        # Per-env obj indices (1-based, 0 = hidden), shape (num_slots, num_envs)
        self._per_env_obj = []
        for slot in range(env_n):
            t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            for gi, g in enumerate(self.group_specs):
                start, end = group_starts[gi], group_starts[gi + 1]
                if slot < len(g.obj):
                    t[start:end] = g.obj[slot]
                else:
                    t[start:end] = 0  # hidden slot marker (0 → -1 after -1 in env)
            self._per_env_obj.append(t)

        # Per-env plate indices (1-based, 0 = hidden), shape (num_slots, num_envs)
        self._per_env_plate = []
        for slot in range(env_m):
            t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            for gi, g in enumerate(self.group_specs):
                start, end = group_starts[gi], group_starts[gi + 1]
                if slot < len(g.recep):
                    t[start:end] = g.recep[slot]
                else:
                    t[start:end] = 0  # hidden slot marker
            self._per_env_plate.append(t)

        # Per-env overlay indices (0-based) — only when ALL groups specify int background
        all_custom_bg = all(isinstance(g.background, int) for g in self.group_specs)
        if all_custom_bg:
            self._per_env_overlay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            for gi, g in enumerate(self.group_specs):
                start, end = group_starts[gi], group_starts[gi + 1]
                self._per_env_overlay[start:end] = g.background
        else:
            self._per_env_overlay = None

    def _build_options(self, obj_set_override=None, group_idx_override=None):
        """Build the env reset options dict with per-env or scalar indices.

        Args:
            obj_set_override: Override obj_set (e.g. "rand_ood" for OOD eval).
            group_idx_override: If set, use this group's obj/recep for ALL envs
                (scalar broadcast). Used during eval to ensure all envs have
                the correct physical objects for the group being evaluated.
        """
        options = {
            "obj_set": obj_set_override if obj_set_override else self.args.obj_set,
        }
        if group_idx_override is not None and self.group_specs:
            # eval path: broadcast one group's indices to all envs
            g = self.group_specs[group_idx_override]
            env_n = getattr(self.args, "env_n", 2)
            env_m = getattr(self.args, "env_m", 1)
            for i in range(env_n):
                options[f"obj{i+1}_index"] = g.obj[i] if i < len(g.obj) else 0  # 0 = hidden
            for i in range(env_m):
                options[f"plate{i+1}_index"] = g.recep[i] if i < len(g.recep) else 0
            if isinstance(g.background, int):
                options["select_overlay_ids"] = torch.full(
                    (self.num_envs,), g.background, dtype=torch.long, device=self.device)
        elif self._per_env_obj is not None:
            # training path: per-env tensors
            for i, t in enumerate(self._per_env_obj):
                options[f"obj{i+1}_index"] = t
            for i, t in enumerate(self._per_env_plate):
                options[f"plate{i+1}_index"] = t
            if self._per_env_overlay is not None:
                options["select_overlay_ids"] = self._per_env_overlay
        elif self.args.env_id == stack_cube.ENV_ID:
            # seeding reset in __init__, before set_group_specs
            options.update(stack_cube.seed_reset_options(self.args))
        else:
            # global scalars
            options["obj1_index"] = self.args.obj1_index
            options["obj2_index"] = self.args.obj2_index
            options["obj3_index"] = self.args.obj3_index
            options["plate1_index"] = self.args.plate1_index
            options["plate2_index"] = self.args.plate2_index
            options["plate3_index"] = self.args.plate3_index
        return options

    def _process_action(self, raw_actions: torch.Tensor) -> torch.Tensor:
        """Processes raw action tokens into executable continuous actions.

        Two token layouts, picked by the constructor's `action_tokenizer`:

          - OpenVLA  (`action_tokenizer is None`): `raw_actions` is `[B, 7]`
            action token ids in [31744, 32000), decoded with `self.bin_centers`.
          - SpatialVLA (`action_tokenizer is not None`): `raw_actions` is
            `[B, 3]` ids (translation, rotation, gripper), decoded by the
            policy's `SpatialActionTokenizer` into a `[B, 7]` normalized action.

        Both feed the same q01/q99 unnormalisation and gripper thresholding.
        """
        pact_token = raw_actions.cpu().numpy()
        if self.action_tokenizer is None:
            # OpenVLA path: 7 ids -> 7 bin-center values in [-1, 1].
            dact = np.clip(32000 - pact_token - 1, a_min=0, a_max=254)
            normalized_actions = np.asarray([self.bin_centers[da] for da in dact])
        else:
            # SpatialVLA path: 3 ids -> [B, 7].
            normalized_actions = self.action_tokenizer.decode_token_ids_to_actions(pact_token)

        action_norm_stats = self.unnorm_state
        mask = np.asarray(action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))).reshape(1, -1)
        action_high = np.array(action_norm_stats["q99"]).reshape(1, -1)
        action_low = np.array(action_norm_stats["q01"]).reshape(1, -1)

        raw_action_np = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

        action = torch.cat([
            torch.tensor(raw_action_np[:, :3]), # world_vector
            torch.tensor(raw_action_np[:, 3:6]), # rotation_delta
            2.0 * (torch.tensor(raw_action_np[:, 6:7]) > 0.5) - 1.0 # gripper
        ], dim=1).to(self.device)
        
        return action

    def step(self, raw_action):
        """Step the env; reward and episode info come from the env's own info."""
        action = self._process_action(raw_action)
        obs, _reward, _terminated, truncated, info = self.env.step(action)

        obs_image = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        truncated = truncated.reshape(-1, 1)

        reward = self.reward_shaper.compute_reward(info)

        # Episode info at truncation: instantaneous values
        if truncated.any():
            info["episode"] = {}
            for k in ["is_src_obj_grasped", "consecutive_grasp", "success"]:
                v = [info[k][idx].item() for idx in range(self.num_envs)]
                info["episode"][k] = v

        return obs_image, reward, truncated, info

    def reset(self, same_init=True, obj_set_override=None, group_idx_override=None,
              skip_scheduler=False, layout_ids=None, **kwargs):
        """Reset: env.reset -> set_task -> zero reward_old.

        layout_ids: optional per-env integers (`envs/rng_streams.py`) fixing each
            env's initial object/receptacle placement. `None` keeps the env's own
            draw on the global generator (`--legacy-rng`).
        """
        options = self._build_options(obj_set_override=obj_set_override,
                                      group_idx_override=group_idx_override)
        if layout_ids is not None:
            if len(layout_ids) != self.num_envs:
                raise ValueError(f"layout_ids has {len(layout_ids)} entries for {self.num_envs} envs")
            options["layout_ids"] = torch.tensor(list(layout_ids), dtype=torch.long, device=self.device)
        if same_init:
            options["episode_id"] = torch.full((self.num_envs,), getattr(self, 'rand_episode_id', self.args.seed), dtype=torch.long, device=self.device)

        obs, info = self.env.reset(options=options)

        # Set tasks from scheduler if available.
        # Skip when: eval with group_idx_override, or caller will set tasks explicitly.
        if self.scheduler and group_idx_override is None and not skip_scheduler:
            objs, receps = self.scheduler.get_next_tasks()
            self.env.unwrapped.set_current_task(objs, receps)

        # Only reward_old is zeroed on reset
        self.reward_shaper.reward_old.zero_()
        obs_image = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        instruction = self.get_language_instructions()

        return obs_image, instruction, info

    def get_language_instructions(self):
        """Generates instructions based on current objects and receptacles."""
        default_instructions = self.env.unwrapped.get_language_instruction()
        instructions = []
        for i, instr in enumerate(default_instructions):
            if self.reward_shaper.backward[i]:
                # Backward task: "put [object] on table"
                if " on " in instr:
                    obj_name = instr.split("put ")[1].split(" on ")[0]
                else:
                    obj_name = "object"
                instructions.append(f"put {obj_name} on table")
            else:
                instructions.append(instr)
        return instructions

    def set_forward(self):
        """Set all environments to forward mode (zeroes reward_old only)."""
        self.reward_shaper.set_backward_mask(torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
        self.reward_shaper.reward_old.zero_()

    def set_backward(self):
        """Set all environments to backward mode (zeroes reward_old only)."""
        self.reward_shaper.set_backward_mask(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        self.reward_shaper.reward_old.zero_()

    def get_available_receptacles(self):
        """Per-env list of receptacle display names this env actually has.

        Reads the env's own `_all_plate_ids` (one entry per receptacle slot,
        `-1` for a slot hidden because this env's YAML group declares fewer
        receptacles than the batch-wide M), so groups with different receptacle
        sets each get their own list. Names are the display names
        `set_current_task` matches on, not the model_db keys.
        """
        unwrapped = self.env.unwrapped
        n_slots = getattr(unwrapped, "NUM_RECEPTACLES", 0)
        out = [[] for _ in range(self.num_envs)]
        for slot in range(n_slots):
            ids = unwrapped._all_plate_ids[slot]
            for env_i in range(self.num_envs):
                pid = int(ids[env_i].item())
                if pid < 0:
                    continue  # hidden slot
                name = unwrapped.model_db_plate[unwrapped.plate_names[pid]]["name"]
                if name not in out[env_i]:
                    out[env_i].append(name)
        return out

    def set_backward_goals(self, objs, receps, goal="table", recep_prob=0.5, rng=None):
        """Open a backward (LSR reset) segment, choosing a goal per env.

        Perturbation: instead of always driving the object back to the table, some
        envs are asked to place it on a receptacle other than the forward task's.
        That variant is an existing `put <obj> on <recep>` pair: swapping the env's
        target via `set_current_task` makes its `success` predicate and its
        instruction follow, so `RewardShaper` scores it with the forward branch.

        Args:
            objs / receps: the currently active per-env task pair.
            goal: "table", "recep" (always the other receptacle), or "mixed"
                (per-env draw with `recep_prob`).
            recep_prob: probability of the receptacle variant under "mixed".
            rng: `random.Random` used for the draw.

        Returns:
            (objs, receps) with the swapped receptacles substituted, so the
            caller records the task that actually ran.
        """
        from .reward import MODE_BACK_TABLE, MODE_BACK_RECEP

        modes = torch.full((self.num_envs,), MODE_BACK_TABLE,
                           dtype=torch.long, device=self.device)

        if goal == "table":
            # No draw is made for the table goal.
            self.reward_shaper.set_mode(modes)
            self.reward_shaper.reward_old.zero_()
            return objs, receps

        if rng is None:
            import random as _random
            rng = _random
        available = self.get_available_receptacles()
        new_receps = list(receps)

        for env_i in range(self.num_envs):
            if goal == "mixed" and rng.random() >= recep_prob:
                continue                      # keep the table goal for this env
            current = receps[env_i] if env_i < len(receps) else None
            # An env with one receptacle has no alternative: it keeps the table goal.
            candidates = [r for r in available[env_i] if r != current]
            if not candidates:
                continue
            new_receps[env_i] = rng.choice(candidates)
            modes[env_i] = MODE_BACK_RECEP

        self.reward_shaper.set_mode(modes)
        if bool((modes == MODE_BACK_RECEP).any().item()):
            # Re-target the swapped envs. set_task also zeroes reward_old, which every
            # goal switch needs: the reward is a potential difference.
            self.set_task(objs, new_receps)
        else:
            self.reward_shaper.reward_old.zero_()
        return objs, new_receps

    def reset_robot(self):
        """Performs a partial reset (robot only) for non-episodic transitions."""
        self.reset_strategy.reset_robot()
        return self.get_obs_image()

    def begin_segment(self):
        """Open a new measurement segment without touching the scene.

        Clears the two pieces of per-segment bookkeeping that decide how `success`
        and grasp are reported:

        1. ``_elapsed_steps``: `truncated = elapsed_steps >= max_episode_steps` is
           recomputed on every step and never resets by itself, so a continued
           segment would be truncated from its first step.
        2. The latched grasp flags (``is_src_obj_grasped`` / ``consecutive_grasp``),
           which otherwise carry over from the previous segment.

        `reset_robot()` does both at every segment boundary; this is for callers
        that do not reset the robot (EER off, sequential eval). Poses, velocities
        and contacts are untouched. A gripper still holding the object re-latches
        `is_src_obj_grasped` on the first `evaluate()` of the new segment.
        """
        unwrapped = self.env.unwrapped
        env_idx = torch.arange(0, self.num_envs, device=self.device)
        unwrapped._elapsed_steps[env_idx] = 0
        unwrapped.reset_grasp_stats()

    def get_obs_image(self):
        """Directly retrieves the current observation image."""
        info = self.env.unwrapped.get_info()
        obs = self.env.unwrapped.get_obs(info)
        return obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)

    def reset_unsuitable_envs(self, respawn_ids=None):
        """Resets only the unsuitable environments (`respawn_ids`: see ResetStrategy)."""
        self.reset_strategy.reset_unsuitable_envs(respawn_ids=respawn_ids)
        return self.get_obs_image()

    def set_task(self, objects, receptacles):
        """Set the current task for all environments. Zeroes reward_old;
        consecutive_grasp persists across task boundaries."""
        self.env.unwrapped.set_current_task(objects, receptacles)
        self.reward_shaper.reward_old.zero_()

    def get_env_state(self):
        """Snapshot the scene state (object / receptacle poses, robot qpos / qvel)
        as a per-env tensor, to restore with `set_env_state` after a training-time
        eval in non-episodic mode."""
        return self.env.unwrapped.get_state()

    def set_env_state(self, state):
        """Restore a state from `get_env_state`. The caller must re-apply the
        current task with `set_task`: poses are restored, the per-env task tensors
        are not."""
        self.env.unwrapped.set_state(state)

    def get_task_pool(self):
        """Exposes the internal environment's task pool."""
        return self.env.unwrapped.task_pool()[0]

    def set_scheduler(self, scheduler):
        """Assigns a TaskScheduler to the wrapper."""
        self.scheduler = scheduler

    def set_group_specs(self, group_specs):
        """Set per-group specs and rebuild per-env index tensors."""
        self.group_specs = group_specs
        self._build_per_env_indices()

    def get_obs_instruct_info(self):
        """Returns current obs, instructions, and info without resetting the env."""
        obs = self.get_obs_image()
        instruct = self.get_language_instructions()
        info = self.env.unwrapped.get_info()
        return obs, instruct, info
