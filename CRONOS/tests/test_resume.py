"""Resuming an interrupted run: what `scripts/train.sh` passes to `main.py`, and
`tools/resume_watchdog.py`'s checkpoint and process matching. No GPU, no model.

`train.sh` is run with a stub `python` first on PATH, which records its
arguments instead of training.

Run from the CRONOS directory:
    python -m pytest tests/ -q
"""

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("resume_watchdog", ROOT / "tools" / "resume_watchdog.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)


def _has_yaml() -> bool:
    return subprocess.run(["python3", "-c", "import yaml"], capture_output=True).returncode == 0


@unittest.skipUnless(shutil.which("bash") and _has_yaml(), "needs bash and python3 with PyYAML")
class TestTrainShResume(unittest.TestCase):
    CONFIG = "configs/four_group_sequential_2x2.yaml"       # 64 envs

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        stub = self.root / "bin" / "python"
        stub.parent.mkdir()
        stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$STUB_ARGV"\n')
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        self.ckpt = self.root / "glob" / "episode_0008"
        self.ckpt.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def run_train(self, *args, **env):
        argv_file = self.root / "argv.txt"
        if argv_file.exists():
            argv_file.unlink()
        full = dict(os.environ, PATH=f"{self.root / 'bin'}:{os.environ['PATH']}",
                    STUB_ARGV=str(argv_file), RUN_OUT_DIR=str(self.root / "out"))
        for k in ("CKPT", "RESUME", "RESUME_SCENE", "RESUME_SCENE_POSE", "MAX_EPISODES",
                  "EVAL_INTERVAL", "ENV_ID", "LEGACY_RNG", "WANDB_DIR"):
            full.pop(k, None)
        full.update({k: str(v) for k, v in env.items()})
        r = subprocess.run(["bash", "scripts/train.sh", *args], cwd=ROOT, env=full,
                           capture_output=True, text=True)
        argv = argv_file.read_text().splitlines() if argv_file.exists() else None
        return r, argv

    @staticmethod
    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    def test_fresh_run_defaults(self):
        r, argv = self.run_train("t320a", "0", "0", "normal", self.CONFIG)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(argv[0], "main.py")
        self.assertEqual(self.value(argv, "--max-episodes"), "32")
        self.assertEqual(self.value(argv, "--max-reset"), str(32 * 64))
        self.assertEqual(self.value(argv, "--env-id"), "PickPlaceNxM-v1")
        for flag in ("--resume-from", "--resume-scene", "--vla-load-path"):
            self.assertNotIn(flag, argv)

    def test_resume_continues_with_the_remaining_episodes(self):
        r, argv = self.run_train("t320a", "0", "0", "normal", self.CONFIG,
                                 RESUME=self.ckpt, MAX_EPISODES=24)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.value(argv, "--resume-from"), str(self.ckpt))
        self.assertEqual(self.value(argv, "--max-episodes"), "24")
        self.assertEqual(self.value(argv, "--max-reset"), str(24 * 64))      # budget follows it
        self.assertNotIn("--resume-scene", argv)

    def test_resuming_a_chained_run_needs_no_separate_ckpt(self):
        # a `b` run normally needs CKPT; when resumed it loads RESUME itself
        r, argv = self.run_train("t320b", "0", "0", "normal", self.CONFIG,
                                 RESUME=self.ckpt, MAX_EPISODES=8)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.value(argv, "--resume-from"), str(self.ckpt))
        self.assertEqual(self.value(argv, "--vla-load-path"), str(self.ckpt))
        # without RESUME it still refuses to start
        r, argv = self.run_train("t320b", "0", "0", "normal", self.CONFIG)
        self.assertNotEqual(r.returncode, 0)
        self.assertIsNone(argv)

    def test_resume_scene(self):
        r, argv = self.run_train("t2560a", "0", "0", "noep", self.CONFIG,
                                 RESUME=self.ckpt, MAX_EPISODES=2, RESUME_SCENE=1)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--resume-scene", argv)
        self.assertEqual(self.value(argv, "--reset-mode"), "none")
        self.assertIn("--reset-unsuitable", argv)
        self.assertEqual(self.value(argv, "--max-reset"), str(2 * 32 * 64))   # HSR worst case
        pose = self.root / "pose.csv"
        r, argv = self.run_train("t2560a", "0", "0", "noep", self.CONFIG, RESUME=self.ckpt,
                                 RESUME_SCENE=1, RESUME_SCENE_POSE=pose)
        self.assertEqual(self.value(argv, "--resume-scene-pose"), str(pose))
        # RESUME_SCENE alone is an error, as is a missing checkpoint
        r, argv = self.run_train("t2560a", "0", "0", "noep", self.CONFIG, RESUME_SCENE=1)
        self.assertNotEqual(r.returncode, 0)
        r, argv = self.run_train("t320a", "0", "0", "normal", self.CONFIG,
                                 RESUME=self.root / "nowhere")
        self.assertNotEqual(r.returncode, 0)
        self.assertIsNone(argv)

    def test_env_and_eval_interval(self):
        r, argv = self.run_train("t80a", "0", "0", "normal", "configs/stack_cube_1x1.yaml",
                                 "spatialvla", ENV_ID="StackCubeBridge-v1", EVAL_INTERVAL=32)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.value(argv, "--env-id"), "StackCubeBridge-v1")
        self.assertEqual(self.value(argv, "--eval-interval"), "32")
        self.assertEqual(self.value(argv, "--policy"), "spatialvla")


class TestWatchdog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def checkpoint(self, run: str, episode: int, files=W.CKPT_FILES) -> Path:
        d = self.root / "wandb" / run / "glob" / f"episode_{episode:04d}"
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text("x")
        return d

    def test_latest_complete_checkpoint(self):
        self.assertEqual(W.latest_checkpoint(self.root), (-1, None))
        self.checkpoint("run-a", 8)
        self.checkpoint("run-a", 16)
        newest = self.checkpoint("run-b", 24)
        self.checkpoint("run-b", 32, files=W.CKPT_FILES[:1])       # crashed while saving
        self.assertEqual(W.latest_checkpoint(self.root), (24, newest))

    def test_train_sh_is_matched_per_job(self):
        job = dict(mode="t320a", seed=0, reset="normal",
                   config="configs/four_group_sequential_2x2.yaml", run_out_dir="/runs/s0")
        sh = ["bash", "scripts/train.sh"]
        cfg = job["config"]
        ok = lambda argv, env=None: W.is_job_train_sh(argv, env or {}, **job)  # noqa: E731
        self.assertTrue(ok(sh + ["t320a", "0", "3", "normal", cfg]))
        self.assertFalse(ok(sh + ["t320a", "1", "3", "normal", cfg]))        # another seed
        self.assertFalse(ok(sh + ["t320a", "0", "3", "HSR", cfg]))           # another reset mode
        self.assertFalse(ok(sh + ["t80a", "0", "3", "normal", cfg]))
        self.assertFalse(ok(["python", "main.py", "--name", "x"]))
        # RUN_OUT_DIR, when the launch set it, decides
        self.assertTrue(ok(sh + ["t320a", "0", "3", "normal", cfg], {"RUN_OUT_DIR": "/runs/s0"}))
        self.assertFalse(ok(sh + ["t320a", "0", "3", "normal", cfg], {"RUN_OUT_DIR": "/runs/s1"}))
        # arguments left out take train.sh's defaults
        default = dict(job, config=W.TRAIN_SH_DEFAULTS[4])
        self.assertTrue(W.is_job_train_sh(sh + ["t320a"], {}, **default))

    def test_relaunch_command(self):
        spec = {"defaults": {"vla": "spatialvla"},
                "jobs": [{"name": "j", "gpu": 2, "mode": "t2560a", "reset": "noep",
                          "config": "configs/four_group_sequential_2x2.yaml",
                          "run_tag": "tag", "run_out_dir": str(self.root),
                          "target_episode": 10, "resume_scene": True}]}
        wd = W.Watchdog(spec, self.root / "wd.log", dry_run=True)
        ckpt = self.checkpoint("run-a", 4)
        argv, env = wd.command(spec["jobs"][0], ckpt, 4)
        self.assertEqual(argv, ["bash", "scripts/train.sh", "t2560a", "0", "2", "noep",
                                "configs/four_group_sequential_2x2.yaml", "spatialvla", "on"])
        self.assertEqual(env, {"RESUME": str(ckpt), "MAX_EPISODES": "6",
                               "ENV_ID": "PickPlaceNxM-v1", "RUN_OUT_DIR": str(self.root),
                               "RESUME_SCENE": "1"})
        spec["jobs"][0].update(eval_interval=2, resume_scene=False)
        argv, env = wd.command(spec["jobs"][0], ckpt, 4)
        self.assertEqual(env.get("EVAL_INTERVAL"), "2")
        self.assertNotIn("RESUME_SCENE", env)


if __name__ == "__main__":
    unittest.main()
