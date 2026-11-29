import torch

from .unsuitable import UnsuitableDetector, get_detector


VALID_RESET_SCOPES = ("per_actor", "per_env", "all")


class ResetStrategy:
    """Manages environment reset logic (robot, objects, unsuitable states)."""

    def __init__(self, env, num_envs=64, device="cuda", detector="low_z",
                 reset_scope: str = "per_env"):
        self.env = env
        self.num_envs = num_envs
        self.device = device
        self.reset_unsuitable_count = 0
        # The detector decides which envs / actors are unsuitable (default `low_z`).
        self.detector: UnsuitableDetector = get_detector(detector)
        # HSR respawn scope:
        #   per_actor  only the flagged actor
        #   per_env    the object and the receptacle of every flagged env (default)
        #   all        every env whenever any env is flagged
        if reset_scope not in VALID_RESET_SCOPES:
            raise ValueError(
                f"reset_scope must be one of {VALID_RESET_SCOPES}, got {reset_scope!r}"
            )
        self.reset_scope = reset_scope

    def get_unsuitable_envs(self):
        """Env indices whose task object or receptacle is in an unsuitable position."""
        mask = self.detector(self.env.unwrapped)
        env_indices = torch.nonzero(mask, as_tuple=False).squeeze()
        if env_indices.ndim == 0:
            return [env_indices.item()] if env_indices.numel() > 0 else []
        return env_indices.tolist()

    def reset_robot(self):
        """Resets the robot to its initial pose without resetting the entire scene."""
        env_idx = torch.arange(0, self.num_envs, device=self.device)
        self.env.unwrapped._elapsed_steps[env_idx] = 0
        self.env.unwrapped._clear_sim_state()
        self.env.unwrapped.agent.reset()
        self.env.unwrapped.agent.robot.set_pose(self.env.unwrapped.initial_robot_pos)
        self.env.unwrapped._settle(0.5)
        self.env.unwrapped.agent.reset(init_qpos=self.env.unwrapped.initial_qpos)
        
        self.env.unwrapped.scene._gpu_apply_all()
        self.env.unwrapped.scene.px.gpu_update_articulation_kinematics()
        self.env.unwrapped.scene._gpu_fetch_all()
        
        if isinstance(self.env.unwrapped.agent.controller, dict):
            for controller in self.env.unwrapped.agent.controller.values():
                controller.reset()
        else:
            self.env.unwrapped.agent.controller.reset()
        
        self.env.unwrapped.reset_grasp_stats()

    def reset_unsuitable_envs(self, respawn_ids=None):
        """Respawn objects / receptacles in the envs the detector flagged (fallen,
        out of the workspace). Object side only: the robot is reset separately.

        respawn_ids: optional per-env scene ids (`envs/rng_streams.scene_ids`)
        for the new poses; `None` keeps the global numpy draw.
        """
        unwrapped = self.env.unwrapped
        reasons = None
        if hasattr(self.detector, "per_actor_class"):
            masks = self.detector.per_actor_class(unwrapped)
            obj_mask = masks["obj"]
            recep_mask = masks["recep"]
            reasons = masks.get("reasons")  # optional per-env diagnostics
        else:
            any_mask = self.detector(unwrapped)
            obj_mask = any_mask
            recep_mask = any_mask

        # per_env / all: every actor of a flagged env is respawned, not only the
        # task's pair. per_actor passes the detector's masks through.
        fully_reset_envs = None
        if self.reset_scope == "per_env":
            env_bad = obj_mask | recep_mask
            fully_reset_envs = env_bad
            # These envs are fully respawned; clear their per-actor masks.
            obj_mask = obj_mask & ~env_bad
            recep_mask = recep_mask & ~env_bad
        elif self.reset_scope == "all" and bool((obj_mask | recep_mask).any().item()):
            fully_reset_envs = torch.ones_like(obj_mask, dtype=torch.bool)
            obj_mask = torch.zeros_like(obj_mask)
            recep_mask = torch.zeros_like(recep_mask)
        # else scope=="per_actor": pass masks through as the detector emitted.

        count = unwrapped.reset_unsuitable_envs(
            obj_mask=obj_mask, recep_mask=recep_mask,
            reasons=reasons, fully_reset_envs=fully_reset_envs,
            respawn_ids=respawn_ids,
        )
        self.reset_unsuitable_count += count
        return count
