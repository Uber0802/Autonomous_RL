"""SpatialVLA policy adapter for CRONOS — eval + PPO surface.

Mirrors `simpler_env.policies.openvla.openvla_train.OpenVLAPolicy`, so CRONOS
can swap policies via `--policy` without touching the eval or PPO loops: LoRA
r32, two AdamW optimizers (`params_vla` lr 1e-4 / `params_vh` lr 3e-3), full
save / load round trip.

Eval surface (`eval_only.py`, `wrapper.CronosWrapper`):
    - `__init__`         : load processor + model on GPU, set action stats,
                            wrap in LoRA (zero-init B, so the forward pass is
                            unchanged at init), set up two optimizers
    - `_preprocess_obs`  : (image tensor, instruction list[, action_ids])
                            -> tokenized BatchFeature
    - `get_action`       : (obs, deterministic) -> (values, action_ids, logprobs)
    - `get_action_chunk` : K-step open-loop chunk
    - `prep_rollout`     : `.eval()`
    - `get_action_stats` : delegates to the model

PPO surface (`CronosPPO.train_epoch` and the runner):
    - `evaluate_actions` : (obs, action_ids, return_diagnostics=False)
                            -> (logprobs, entropy, values[, diag])
    - `get_value`        : prompt-only value
    - `prep_training`    : `.train()`
    - `save` / `load`    : PEFT adapter + value head + both optimizers + norm_stats

Fixed choices:
    prompt   = f"What action should the robot take to {instruction}?"
    unnorm   = "bridge_orig/1.0.0"
    decoding = greedy when deterministic (top_k=0, top_p=1.0, temperature=0)

LoRA target_modules:
    Gemma2 (language_model): q_proj, k_proj, v_proj, o_proj,
                             gate_proj, up_proj, down_proj, lm_head
    SigLIP (vision_tower)  : out_proj, fc1, fc2
                             (q/k/v_proj overlap with Gemma2's names; peft
                              matches the suffix, so both backbones are hit)
    Projector              : linear  (only `multi_modal_projector.linear` ends
                              with `.linear`)
    Ego3D                  : position_embedding_head.0, position_embedding_head.3
    `modules_to_save=[]`     -> `spatial_embed_tokens` stays frozen (those
                              embeddings are specific to the checkpoint's bin
                              geometry and must not drift during PPO).
"""
import copy
import json
from pathlib import Path
from typing import List, Tuple

import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import AutoProcessor, BatchFeature

from model.modeling_spatialvla_valuehead import SpatialVLAForActionPredictionWithValueHead
from simpler_env.policies.peft_compat import load_peft_adapter


# Prompt template. Lowercasing the instruction makes case differences
# ("Carrot" vs "carrot") inert.
_PROMPT_TEMPLATE = "What action should the robot take to {instruction}?"

# LoRA target modules (see the module docstring).
_LORA_TARGET_MODULES = [
    # Gemma2 language model.
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "lm_head",
    # SigLIP vision tower (q/k/v_proj also match Gemma2's; intentional).
    "out_proj", "fc1", "fc2",
    # Multi-modal projector (only `multi_modal_projector.linear` ends in `.linear`).
    "linear",
    # Ego3D position embedding head (Sequential's named children).
    "position_embedding_head.0", "position_embedding_head.3",
]


class SpatialVLAPolicy:
    """SpatialVLA-as-policy for CRONOS eval AND PPO.

    Argument shape mirrors `OpenVLAPolicy`: a single namespace `all_args`
    (an `Args` for training, an `EvalArgs` for eval) plus a device id.
    Reads `vla_path`, `vla_load_path`, `vla_unnorm_key`, `seed`,
    `vla_temperature(_eval)`, plus the PPO fields `vla_lora_rank`,
    `vla_lr`, `vla_vhlr`, `vla_optim_beta1`, `vla_optim_beta2`.
    """

    # Action tokens per action = replay-buffer width. Not the continuous DoF (7,
    # returned by `get_action_dim` and used by the wrapper's decoder).
    act_token_len: int = 3

    def __init__(self, all_args, device_id: int):
        self.args = all_args
        self.device_id = device_id
        self.tpdv = dict(device=torch.device(f"cuda:{device_id}"), dtype=torch.bfloat16)
        self.action_scale = 1.0

        # AutoProcessor dispatches to SpatialVLAProcessor via processor_config.json.
        #
        # `padding_side="left"` is required: with mixed-length instructions in a
        # batch, left-padding right-aligns every sequence, so the last-token hidden
        # state used by the value head is at index -1 for every sample and the first
        # generated token aligns across the batch.
        self.processor = AutoProcessor.from_pretrained(
            self.args.vla_path, trust_remote_code=True,
        )
        self.processor.tokenizer.padding_side = "left"

        # Base model from `vla_path`; PEFT is layered on top below. Without
        # `vla_load_path` the LoRA B matrix is zero-initialized, so the forward pass
        # at init equals the raw model's.
        self.vla = SpatialVLAForActionPredictionWithValueHead.from_pretrained(
            self.args.vla_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=f"cuda:{device_id}",
            vh_mode="a0",
        )

        # Deterministic value-head init (from_pretrained's internal init is not seeded).
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)
        self.vla.value_head._init_weights()

        # Bridge the processor's action statistics onto the model, so
        # `policy.vla.get_action_stats(unnorm_key)` returns them (shared dict).
        self.vla.set_action_stats(self.processor.statistics)
        # Per-range token bounds from the action tokenizer; set before PEFT wraps the model.
        self.vla.set_action_tokenizer(self.processor.action_tokenizer)

        # LoRA wrap. The no-`vla_load_path` branch is the fresh
        # PPO start; the load branch resumes a saved adapter. Either way the
        # value head is fully trainable (not LoRA-wrapped) and lives in a
        # separate optimizer (`vh_optimizer`).
        lora_rank = int(getattr(self.args, "vla_lora_rank", 32))
        if not getattr(self.args, "vla_load_path", ""):
            # Deterministic LoRA init: seed before get_peft_model so lora_A is
            # identical across reruns / parallel sessions.
            torch.manual_seed(self.args.seed)
            torch.cuda.manual_seed_all(self.args.seed)
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=min(lora_rank, 16),
                lora_dropout=0.0,
                target_modules=_LORA_TARGET_MODULES,
                # `spatial_embed_tokens` stays frozen: those embeddings are tied to
                # the checkpoint's bin geometry.
                modules_to_save=[],
                init_lora_weights="gaussian",
            )
            self.vla = get_peft_model(self.vla, lora_config)
        else:
            # load_peft_adapter is the identity transform here (peft 0.14 reads
            # everything it writes); it keeps both pillars on one loader so a
            # tf440-written adapter stays readable if this ever runs under tf440.
            self.vla = load_peft_adapter(
                self.vla, self.args.vla_load_path, is_trainable=True,
            )
            print(f"VLA load: {self.args.vla_load_path}")
            # Re-attach norm stats from sidecar if the loaded adapter's
            # processor stats disagree with the requested unnorm_key.
            stats_path = Path(self.args.vla_load_path) / "dataset_statistics.json"
            if stats_path.exists():
                ds = json.loads(stats_path.read_text())
                if self.args.vla_unnorm_key not in self.vla.base_model.model.statistics:
                    self.vla.base_model.model.statistics[self.args.vla_unnorm_key] = ds[self.args.vla_unnorm_key]

        # `get_peft_model` freezes everything except the LoRA params; the value
        # head stays trainable (it is stepped by `vh_optimizer`).
        for name, param in self.vla.named_parameters():
            if "value_head" in name:
                param.requires_grad = True

        # Trainable-parameter summary: a quick check that the LoRA targets matched.
        self.vla.print_trainable_parameters()

        # Optimizers — two AdamW per the lr split (1e-4 LoRA, 3e-3 value head).
        self.params_vh = None
        self.params_vla = None
        self.vh_optimizer = None
        self.vla_optimizer = None
        self._setup_optimizer()

        # Resume optimizer state if the adapter came from disk.
        if getattr(self.args, "vla_load_path", ""):
            training_state_path = Path(self.args.vla_load_path) / "training_state.pt"
            if training_state_path.exists():
                # weights_only=False is explicit, not incidental: torch 2.6 flipped the
                # default to True, and CRONOS spans torch 2.2 / 2.5 / 2.7 across its envs.
                # training_state.pt holds optimizer state (not just tensors) and is written
                # by this repo, so the unpickle is ours to trust. Matches main.py's
                # _restore_training_state, which already loads it this way.
                ts = torch.load(training_state_path, map_location=self.tpdv["device"],
                                weights_only=False)
                if "vh" in ts:
                    # `assign=True`: take the tensors' dtype / device as they are.
                    self.vla.value_head.load_state_dict(ts["vh"], assign=True)
                else:
                    print("Warning: value_head state not found in training_state")
                # Re-build optimizers AFTER weights are restored so Adam moments
                # snap to the right parameter tensors.
                self._setup_optimizer()
                self.vh_optimizer.load_state_dict(ts["vh_optimizer"])
                self.vla_optimizer.load_state_dict(ts["vla_optimizer"])
                print(f"Optimizer load: {self.args.vla_load_path}")
            else:
                print(f"Warning: training_state not found in {training_state_path}")

    # --- optimizer split  -----------------------------------------

    def _setup_optimizer(self):
        """Split trainable params into `params_vla` (LoRA) and `params_vh`
        (value head) and build the two AdamW optimizers."""
        self.params_vh = [
            p for n, p in self.vla.named_parameters()
            if "value_head" in n and p.requires_grad
        ]
        self.params_vla = [
            p for n, p in self.vla.named_parameters()
            if "value_head" not in n and p.requires_grad
        ]
        betas = (
            float(getattr(self.args, "vla_optim_beta1", 0.9)),
            float(getattr(self.args, "vla_optim_beta2", 0.999)),
        )
        self.vh_optimizer = AdamW(self.params_vh, lr=float(self.args.vla_vhlr), betas=betas)
        self.vla_optimizer = AdamW(self.params_vla, lr=float(self.args.vla_lr), betas=betas)

    # --- preprocessing ---------------------------------------------------------

    def _preprocess_obs(self, x: dict, action_ids: torch.Tensor = None) -> BatchFeature:
        """Tokenize (image, instruction[, action]) into the model's input layout.

        Inputs (same shape as OpenVLA's):
            x["image"]            : torch.Tensor uint8 [B, H, W, 3]
            x["task_description"] : list[str] of length B
            action_ids (optional) : torch.LongTensor [B, ACTION_LEN]  — token ids
                                    of the sampled action (used only by the
                                    evaluate path; processor builds suffix +
                                    `token_type_ids` + `labels`).

        Returns a `BatchFeature` with keys:
            input_ids, attention_mask, pixel_values, intrinsic
            (+ token_type_ids, labels  when action_ids is provided).
        """
        images = x["image"]
        task_description = x["task_description"]

        assert isinstance(images, torch.Tensor)
        assert images.ndim == 4 and images.shape[3] == 3 and images.dtype == torch.uint8
        assert isinstance(task_description, list) and isinstance(task_description[0], str)
        assert images.shape[0] == len(task_description)

        # Convert torch tensor → list[np.ndarray] for SiglipImageProcessor.
        # Going through CPU/numpy is intentional: the processor does the
        # resize/normalize/permute itself, so it expects HWC-uint8 sources
        # (passing the GPU bf16 tensor confuses image-shape detection).
        images_np: List = [images[i].cpu().numpy() for i in range(images.shape[0])]

        prompts = [_PROMPT_TEMPLATE.format(instruction=t.lower()) for t in task_description]

        kwargs = dict(
            images=images_np,
            text=prompts,
            unnorm_key=self.args.vla_unnorm_key,
            return_tensors="pt",
            padding=True,
        )

        if action_ids is not None:
            # Build the suffix from the exact sampled token ids. `processor(...,
            # suffix_actions=...)` would re-discretize through the action
            # tokenizer; passing the token strings via `suffix=` scores the sampled
            # tokens, and the processor still appends `eos` and emits
            # `token_type_ids` + `labels`.
            tok = self.processor.tokenizer
            suffix_strs = [
                "".join(tok.convert_ids_to_tokens(row.tolist()))
                for row in action_ids
            ]
            kwargs["suffix"] = suffix_strs

        inputs = self.processor(**kwargs)
        inputs = inputs.to(**self.tpdv)
        return inputs

    # --- inference (rollout) ---------------------------------------------------

    def get_action(self, x: dict, deterministic: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step action.

        Returns `(values, action_ids, logprobs)` — the opposite order from
        `evaluate_actions`'s `(logprobs, entropy, values)`, as in `OpenVLAPolicy`.
        """
        temperature = self.args.vla_temperature_eval if deterministic else self.args.vla_temperature
        do_sample = (temperature != 0.0)

        features = self._preprocess_obs(x)

        values, action_ids, logprobs = self.vla.predict_action_batch(
            **features,
            unnorm_key=self.args.vla_unnorm_key,
            do_sample=do_sample,
            temperature=temperature,
        )

        assert values.ndim == 2 and values.shape[1] == 1
        assert action_ids.ndim == 2 and action_ids.shape[0] == values.shape[0]
        assert logprobs.ndim == 2 and logprobs.shape[1] == 1

        return values, action_ids, logprobs

    def get_action_chunk(self, x: dict, chunk: int) -> torch.Tensor:
        """K-step open-loop action chunk. Returns `action_ids[B, 3*K]`."""
        features = self._preprocess_obs(x)
        action_ids = self.vla.predict_action_chunk(
            **features,
            chunk=chunk,
            do_sample=False,
        )
        assert action_ids.ndim == 2 and action_ids.shape[1] == 3 * chunk
        return action_ids

    # --- PPO surface (training) ------------------------------------------------

    def get_value(self, x: dict) -> torch.Tensor:
        """Prompt-only value query — used by gates (G3b) and any prompt-only
        PPO value lookup. Mirrors `OpenVLAPolicy.get_value`."""
        features = self._preprocess_obs(x)
        value = self.vla.get_value(
            input_ids=features["input_ids"],
            attention_mask=features["attention_mask"],
            pixel_values=features["pixel_values"],
            intrinsic=features["intrinsic"],
        )
        assert value.ndim == 2 and value.shape[1] == 1
        return value

    def evaluate_actions(self, x: dict, action_ids: torch.Tensor, return_diagnostics: bool = False):
        """Score (s, a) for the PPO update loop.

        `return_diagnostics=False` for production callers so they unpack a
        3-tuple; test paths pass `True` to grab the raw forward tensors.
        """
        features = self._preprocess_obs(x, action_ids=action_ids)
        out = self.vla.evaluate_action(
            input_ids=features["input_ids"],
            attention_mask=features["attention_mask"],
            pixel_values=features["pixel_values"],
            intrinsic=features["intrinsic"],
            labels=features["labels"],
            token_type_ids=features.get("token_type_ids"),
            unnorm_key=self.args.vla_unnorm_key,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            logprobs, entropy, values, diag = out
        else:
            logprobs, entropy, values = out
        assert logprobs.ndim == 2 and logprobs.shape[1] == 1
        assert entropy.ndim == 2 and entropy.shape[1] == 1
        assert values.ndim == 2 and values.shape[1] == 1
        return out

    # --- mode / stats ----------------------------------------------------------

    def prep_rollout(self) -> None:
        """Switch to eval mode. Matches `OpenVLAPolicy.prep_rollout`."""
        self.vla.eval()

    def prep_training(self) -> None:
        """Switch to train mode. SpatialVLA's LoRA has dropout 0.0 and Gemma2's
        RMSNorm has no train/eval state, so this mostly affects `config.training`."""
        self.vla.train()

    def get_action_stats(self, unnorm_key=None):
        """Pass-through to the model."""
        return self.vla.get_action_stats(unnorm_key)

    # --- save / load ---------------------------------------------------------

    def save(self, path: Path, extra_state: dict = None) -> None:
        """Persist adapter + value head + both optimizers + norm stats.

        The action statistics live on the processor, so `self.vla.statistics` (the
        same dict) is written to `dataset_statistics.json` for `load` to restore.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # PEFT adapter (adapter_config.json + adapter_*.safetensors).
        self.vla.save_pretrained(str(path))

        # Value head + optimizers + caller-supplied resume bookkeeping.
        training_state = {
            "vh": self.vla.value_head.state_dict(),
            "vh_optimizer": self.vh_optimizer.state_dict(),
            "vla_optimizer": self.vla_optimizer.state_dict(),
        }
        if extra_state:
            training_state.update(extra_state)
        torch.save(training_state, path / "training_state.pt")

        # Action statistics, saved next to the adapter.
        stats = self._statistics_dict()
        with open(path / "dataset_statistics.json", "w") as f:
            json.dump(stats, f)

    def load(self, path: Path) -> None:
        """Reload the full PPO surface from `path`.

        Tears down the current model, fresh-loads the base from `vla_path`,
        wraps it with the saved adapter (`load_peft_adapter`), re-bridges stats + the
        action tokenizer, restores the value head, and re-creates both
        optimizers from `training_state.pt`.
        """
        path = Path(path)

        del self.vla
        torch.cuda.empty_cache()

        self.vla = SpatialVLAForActionPredictionWithValueHead.from_pretrained(
            self.args.vla_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=f"cuda:{self.device_id}",
            vh_mode="a0",
        )
        # Set the statistics before PEFT wraps the model, so `model.statistics` is
        # the processor's dict.
        self.vla.set_action_stats(self.processor.statistics)
        self.vla.set_action_tokenizer(self.processor.action_tokenizer)

        # Wrap with the saved PEFT adapter (trainable so resumed training can
        # take optimizer steps).
        self.vla = load_peft_adapter(self.vla, path, is_trainable=True)
        self.vla.print_trainable_parameters()

        # If the saved adapter had a custom norm_stats sidecar (e.g., trained
        # on a different unnorm_key), merge it back in.
        stats_path = path / "dataset_statistics.json"
        if stats_path.exists():
            ds = json.loads(stats_path.read_text())
            stats = self._statistics_dict()
            for k, v in ds.items():
                # Don't blindly overwrite the processor's pinned stats — only
                # add entries the live dict is missing (e.g., the user trained
                # under a different unnorm_key).
                if k not in stats:
                    stats[k] = v

        training_state_path = path / "training_state.pt"
        ts = torch.load(training_state_path, map_location=self.tpdv["device"],
                        weights_only=False)

        if "vh" in ts:
            self.vla.value_head.load_state_dict(ts["vh"], assign=True)
        else:
            print("Warning: value_head state not found in training_state")

        # Re-enable value_head trainable + rebuild optimizers BEFORE loading
        # their state, so the param ordering matches what was saved.
        for name, param in self.vla.named_parameters():
            if "value_head" in name:
                param.requires_grad = True
        self._setup_optimizer()
        self.vh_optimizer.load_state_dict(ts["vh_optimizer"])
        self.vla_optimizer.load_state_dict(ts["vla_optimizer"])

    def _statistics_dict(self) -> dict:
        """Return the model's statistics dict (proxies through PEFT if wrapped)."""
        # PeftModel proxies via __getattr__ → base_model.model → our model.
        # `statistics` is a regular instance attribute; getattr finds it.
        return self.vla.statistics
