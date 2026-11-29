import torch


# Per-env goal mode: the forward goal and the two backward (LSR reset) goals.
# MODE_BACK_TABLE is "put X on table", scored by `src_on_table`.
# MODE_BACK_RECEP is the perturbation variant, "put X on <another receptacle>":
# the env's target receptacle is swapped, so it shares the forward reward branch.
MODE_FORWARD = 0
MODE_BACK_TABLE = 1
MODE_BACK_RECEP = 2

VALID_MODES = (MODE_FORWARD, MODE_BACK_TABLE, MODE_BACK_RECEP)


class RewardShaper:
    """Potential-based reward difference.

    Reads the info fields of the env's own evaluate(), so the success threshold,
    grasp detection and consecutive-grasp counter are the env's.
    """

    def __init__(self, num_envs=64, device="cuda"):
        self.num_envs = num_envs
        self.device = device
        self.reward_old = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
        # Per-env goal mode (see the constants above).
        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def backward(self):
        """Envs whose goal is "put X on table". Excludes MODE_BACK_RECEP, whose
        reward and instruction are the forward ones."""
        return self.mode == MODE_BACK_TABLE

    @property
    def is_reset_segment(self):
        """Envs running either backward goal — for logging and bookkeeping only."""
        return self.mode != MODE_FORWARD

    def set_backward_mask(self, mask):
        """Set which environments are in 'backward to table' mode."""
        mask = mask.to(torch.bool)
        self.mode = torch.where(
            mask,
            torch.full_like(self.mode, MODE_BACK_TABLE),
            torch.zeros_like(self.mode),
        )

    def set_mode(self, mode):
        """Sets the per-env goal mode directly (long tensor of VALID_MODES)."""
        mode = mode.to(dtype=torch.long, device=self.device).reshape(-1)
        assert mode.shape[0] == self.num_envs, \
            f"mode must have {self.num_envs} entries, got {mode.shape[0]}"
        self.mode = mode

    def compute_reward(self, info):
        """Potential-based reward difference from the env's info dict.

        Two branches: MODE_BACK_RECEP takes the ``success`` branch, because its
        target receptacle has already been swapped in the env.
        """
        backward_mask = self.backward.reshape(-1, 1)

        reward = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)

        reward += info["is_src_obj_grasped"].reshape(-1, 1) * 0.1
        reward += info["consecutive_grasp"].reshape(-1, 1) * 0.1

        reward += torch.where(
            backward_mask,
            (info["src_on_table"].reshape(-1, 1) & info["is_src_obj_grasped"].reshape(-1, 1)) * 1.0,
            (info["success"].reshape(-1, 1) & info["is_src_obj_grasped"].reshape(-1, 1)) * 1.0,
        )

        reward_diff = reward - self.reward_old
        self.reward_old = reward

        return reward_diff
