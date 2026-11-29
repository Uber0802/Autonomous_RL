#!/usr/bin/env python3
"""Keep a set of CRONOS training runs alive: relaunch any run that stops before
its target episode from its latest complete checkpoint.

Usage (from the CRONOS directory, in the training conda env, inside tmux):

    python tools/resume_watchdog.py jobs.json            # loop forever
    python tools/resume_watchdog.py jobs.json --dry-run  # one pass, launch nothing

Jobs file (`defaults` apply to every job that does not set the key itself;
`cronos_dir` is optional and defaults to this checkout)::

    {
      "defaults": {"env_id": "PickPlaceNxM-v1", "seed": 0, "reset": "normal",
                   "vla": "spatialvla", "eer": "on", "max_restarts": 5},
      "jobs": [
        {"name": "T320", "gpu": 0, "mode": "t320a",
         "config": "configs/four_group_sequential_2x2.yaml",
         "run_tag": "CRONOS-spatialvla-four_group_sequential_2x2-T320-normal-seed0",
         "run_out_dir": "/path/to/runs/T320",
         "target_episode": 64, "eval_interval": 8}
      ]
    }

`run_tag` must be the RUN_TAG train.sh builds for that job (it is how a live
run is recognised); `run_out_dir` is passed as RUN_OUT_DIR and must be unique
per job. Optional per job or in `defaults`: `eval_interval` (EVAL_INTERVAL) and
`resume_scene` (true = RESUME_SCENE=1, for reset `noep`).

Every `--interval` seconds, for each job in the JSON file:

  done      the newest complete checkpoint (any run dir under the job's
            RUN_OUT_DIR) has episode >= `target_episode`      -> nothing more
  running   a `main.py --name <run_tag>` process exists, or the train.sh this
            watchdog launched is still alive                 -> leave it
  stopped   neither, on two consecutive checks               -> relaunch:
            RESUME=<newest complete checkpoint>
            MAX_EPISODES=target_episode - <its episode>
            bash scripts/train.sh <mode> <seed> <gpu> ...     (same GPU as the job)

A checkpoint counts only when adapter weights, training_state.pt and
scheduler_state.json are all present (a crash during a save leaves a partial
dir, which is skipped). Relaunched runs start in their own session
(`setsid`), so a dying tmux / ssh / watchdog does not take them down; their
output goes to <RUN_OUT_DIR>/launch_<time>.log. A job is given up after
`max_restarts` relaunches (crash loop), logged to the watchdog log.

The watchdog only reads checkpoints and process tables and runs train.sh; it
never edits or deletes anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

CKPT_FILES = ("adapter_model.safetensors", "training_state.pt", "scheduler_state.json")


def now() -> str:
    return datetime.now().strftime("%m-%d %H:%M:%S")


def latest_checkpoint(run_out_dir: Path) -> Tuple[int, Optional[Path]]:
    """(episode, dir) of the newest complete checkpoint across every run dir."""
    best_ep, best = -1, None
    for d in run_out_dir.glob("wandb/*/glob/episode_*"):
        m = re.fullmatch(r"episode_(\d+)", d.name)
        if not m or not all((d / f).exists() for f in CKPT_FILES):
            continue
        ep = int(m.group(1))
        if ep > best_ep or (ep == best_ep and d.stat().st_mtime > best.stat().st_mtime):
            best_ep, best = ep, d
    return best_ep, best


def main_py_running(run_tag: str) -> bool:
    """A live `python main.py --name <run_tag>` (token-exact) by this user."""
    uid = os.getuid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in argv if a]
        if any(a.endswith("main.py") for a in args):
            for i, a in enumerate(args[:-1]):
                if a == "--name" and args[i + 1] == run_tag:
                    return True
    return False


# train.sh's positional arguments and their defaults:
#   <mode> [seed] [cuda] [reset] [config] ...
TRAIN_SH_DEFAULTS = ("t80a", "0", "3", "normal", "configs/one_group_seq_random_2x2.yaml")


def is_job_train_sh(argv, env, *, mode: str, seed, reset: str, config: str,
                    run_out_dir) -> bool:
    """Whether a process (`argv`, `env`) is the `scripts/train.sh` of this job.

    A launch that set RUN_OUT_DIR (every launch of this watchdog does) is
    matched on it, since it is unique per job. Otherwise the launch is matched
    on mode, seed, reset and config, so two seeds of one config are told apart.
    """
    idx = next((i for i, a in enumerate(argv) if a.endswith("train.sh")), None)
    if idx is None:
        return False
    pos = list(argv[idx + 1:])
    arg = lambda k: pos[k] if len(pos) > k else TRAIN_SH_DEFAULTS[k]  # noqa: E731
    if arg(0) != mode:
        return False
    out = env.get("RUN_OUT_DIR")
    if out:
        return os.path.abspath(out) == os.path.abspath(str(run_out_dir))
    return (arg(1), arg(3), arg(4)) == (str(seed), reset, config)


def train_sh_running(**job) -> bool:
    """A live `bash scripts/train.sh` of this job by this user: covers the
    seconds between a launch and its main.py appearing (manual launches included)."""
    uid = os.getuid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
            argv = [a.decode(errors="replace")
                    for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]
        except OSError:
            continue
        if not any(a.endswith("train.sh") for a in argv):
            continue
        try:
            raw = open(f"/proc/{pid}/environ", "rb").read().decode(errors="replace")
            env = dict(e.split("=", 1) for e in raw.split("\0") if "=" in e)
        except OSError:
            env = {}
        if is_job_train_sh(argv, env, **job):
            return True
    return False


class Watchdog:
    def __init__(self, spec: dict, log_path: Path, dry_run: bool):
        self.cronos = Path(spec.get("cronos_dir", Path(__file__).resolve().parents[1]))
        self.defaults = spec.get("defaults", {})
        self.jobs = spec["jobs"]
        self.log_path = log_path
        self.dry_run = dry_run
        self.children: Dict[str, subprocess.Popen] = {}
        self.misses: Dict[str, int] = {j["name"]: 0 for j in self.jobs}
        self.restarts: Dict[str, int] = {j["name"]: 0 for j in self.jobs}
        self.finished: set = set()
        self.given_up: set = set()

    def log(self, msg: str) -> None:
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        if not self.dry_run:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")

    # train.sh's own defaults, for keys neither the job nor `defaults` sets
    FALLBACK = {"seed": 0, "reset": "normal", "vla": "openvla", "eer": "on",
                "env_id": "PickPlaceNxM-v1", "max_restarts": 5}

    def cfg(self, job: dict, key: str):
        return job.get(key, self.defaults.get(key, self.FALLBACK.get(key)))

    def command(self, job: dict, ckpt: Path, ckpt_ep: int):
        """(argv, environment overrides) that relaunch `job` from `ckpt`."""
        env = {"RESUME": str(ckpt),
               "MAX_EPISODES": str(int(job["target_episode"]) - ckpt_ep),
               "ENV_ID": str(self.cfg(job, "env_id")),
               "RUN_OUT_DIR": str(job["run_out_dir"])}
        if self.cfg(job, "eval_interval") is not None:
            env["EVAL_INTERVAL"] = str(self.cfg(job, "eval_interval"))
        if self.cfg(job, "resume_scene"):
            env["RESUME_SCENE"] = "1"
        argv = ["bash", "scripts/train.sh", job["mode"], str(self.cfg(job, "seed")),
                str(job["gpu"]), self.cfg(job, "reset"), job["config"],
                self.cfg(job, "vla"), self.cfg(job, "eer")]
        return argv, env

    def launch(self, job: dict, ckpt: Path, ckpt_ep: int) -> None:
        name, out = job["name"], Path(job["run_out_dir"])
        remaining = int(job["target_episode"]) - ckpt_ep
        argv, overrides = self.command(job, ckpt, ckpt_ep)
        env = dict(os.environ, **overrides)
        log_file = out / f"launch_{datetime.now():%m%d_%H%M%S}.log"
        self.log(f"{name}: LAUNCH gpu={job['gpu']} from {ckpt} (ep {ckpt_ep}) +{remaining} episodes "
                 f"-> {log_file}" + ("   [dry-run: not started]" if self.dry_run else ""))
        if self.dry_run:
            return
        out.mkdir(parents=True, exist_ok=True)
        with open(log_file, "w") as lf:
            self.children[name] = subprocess.Popen(argv, cwd=self.cronos, env=env, stdout=lf,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
        self.restarts[name] += 1

    def check(self, first: bool) -> bool:
        """One pass; True while some job is still pending."""
        pending = False
        for job in self.jobs:
            name = job["name"]
            if name in self.finished or name in self.given_up:
                continue
            ep, ckpt = latest_checkpoint(Path(job["run_out_dir"]))
            if ep >= int(job["target_episode"]):
                self.finished.add(name)
                self.log(f"{name}: DONE (checkpoint episode {ep} >= {job['target_episode']})")
                continue
            pending = True
            child = self.children.get(name)
            alive = (main_py_running(job["run_tag"])
                     or train_sh_running(mode=job["mode"], seed=self.cfg(job, "seed"),
                                         reset=self.cfg(job, "reset"), config=job["config"],
                                         run_out_dir=job["run_out_dir"])
                     or (child is not None and child.poll() is None))
            if alive:
                if self.misses[name]:
                    self.log(f"{name}: running again")
                self.misses[name] = 0
                if first:
                    self.log(f"{name}: running (latest checkpoint ep {ep})")
                continue
            self.misses[name] += 1
            if ckpt is None:
                self.log(f"{name}: NOT RUNNING and no complete checkpoint under {job['run_out_dir']}; skipped")
                self.given_up.add(name)
                continue
            # Startup grace: a run that was never seen alive is launched at once;
            # a run that disappears must be missing on two checks in a row.
            if self.misses[name] < 2 and not first:
                self.log(f"{name}: not running (check 1/2), latest checkpoint ep {ep}")
                continue
            if self.restarts[name] >= int(self.cfg(job, "max_restarts")):
                self.log(f"{name}: GIVE UP after {self.restarts[name]} relaunches (latest checkpoint ep {ep})")
                self.given_up.add(name)
                continue
            self.launch(job, ckpt, ep)
            self.misses[name] = 0
        return pending


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", help="JSON file with `jobs` (and optional `defaults`, `cronos_dir`)")
    ap.add_argument("--interval", type=int, default=60, help="seconds between checks")
    ap.add_argument("--dry-run", action="store_true", help="one pass; report, launch nothing")
    ap.add_argument("--log", default=None, help="watchdog log (default: <jobs file>.log)")
    a = ap.parse_args()

    spec = json.loads(Path(a.jobs).read_text())
    log_path = Path(a.log) if a.log else Path(a.jobs).with_suffix(".log")
    wd = Watchdog(spec, log_path, a.dry_run)
    wd.log(f"watchdog start: {len(wd.jobs)} jobs, interval {a.interval}s, cronos {wd.cronos}"
           + (" [dry-run]" if a.dry_run else ""))
    if not a.dry_run and not os.environ.get("CONDA_DEFAULT_ENV"):
        wd.log("WARNING: no conda env active; relaunched runs inherit this shell's python")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    first = True
    while True:
        pending = wd.check(first)
        first = False
        if a.dry_run:
            return
        if not pending:
            wd.log(f"all jobs finished or given up: done={sorted(wd.finished)} given_up={sorted(wd.given_up)}")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
