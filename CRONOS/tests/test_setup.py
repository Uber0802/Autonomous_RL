"""`setup.sh`: which packages each policy installs, and that the post-install
check covers the installed backbones and only those. No GPU, no network.

`setup.sh` is run with a stub `pip` first on PATH, which records its arguments
and, for the editable install of a backbone, drops a stand-in for it into a
directory of stand-in packages (`torch`, `tensorflow`, `simpler_env`, ...) that
shadows the real ones. As in the real adapters, importing a stand-in adapter
imports its backbone.

Run from the CRONOS directory:
    python -m pytest tests/ -q
"""

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PIP_STUB = """#!/bin/bash
printf "%s\\n" "$*" >> "$STUB_PIP_LOG"
case "$*" in
  *"-e ../openvla"*)    [ "$STUB_BROKEN" = openvla ] || : > "$STUB_PACKAGES/stub_openvla_backbone.py" ;;
  *"-e ../SpatialVLA"*) [ "$STUB_BROKEN" = spatialvla ] || : > "$STUB_PACKAGES/stub_spatialvla_backbone.py" ;;
esac
"""

STAND_INS = {
    "torch/__init__.py": (
        '__version__ = "0.0"\n'
        'class version:\n    cuda = "0.0"\n'
        "class cuda:\n    @staticmethod\n    def is_available():\n        return True\n"),
    "tensorflow.py": '__version__ = "0.0"\n',
    "tensorflow_datasets.py": '__version__ = "0.0"\n',
    "simpler_env/__init__.py": "",
    "simpler_env/policies/__init__.py": "",
    "simpler_env/policies/openvla/__init__.py": "",
    "simpler_env/policies/openvla/openvla_train.py": (
        "import stub_openvla_backbone\nclass OpenVLAPolicy:\n    act_token_len = 7\n"),
    "simpler_env/policies/spatialvla/__init__.py": "",
    "simpler_env/policies/spatialvla/spatialvla_train.py": (
        "import stub_spatialvla_backbone\nclass SpatialVLAPolicy:\n    act_token_len = 3\n"),
}


class TestSetupSh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.packages = root / "packages"
        for name, text in STAND_INS.items():
            path = self.packages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.pip_log = root / "pip.log"
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, text in (("pip", PIP_STUB),
                           ("python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')):
            stub = bin_dir / name
            stub.write_text(text)
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                        PYTHONPATH=str(self.packages), PYTHONDONTWRITEBYTECODE="1",
                        CONDA_DEFAULT_ENV="cronos_test", STUB_PIP_LOG=str(self.pip_log),
                        STUB_PACKAGES=str(self.packages))
        self.env.pop("STUB_BROKEN", None)

    def tearDown(self):
        self.tmp.cleanup()

    def run_setup(self, *args, **env):
        self.pip_log.unlink(missing_ok=True)
        for backbone in self.packages.glob("stub_*_backbone.py"):
            backbone.unlink()
        r = subprocess.run(["bash", "setup.sh", *args], cwd=ROOT, env=dict(self.env, **env),
                           capture_output=True, text=True)
        pip = self.pip_log.read_text() if self.pip_log.exists() else ""
        return r, pip

    def test_spatialvla_only(self):
        r, pip = self.run_setup("spatialvla")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("-e ../SpatialVLA", pip)
        self.assertNotIn("../openvla", pip)
        self.assertNotIn("dlimp", pip)
        self.assertIn("transformers==4.47.0", pip)
        self.assertIn("torch==2.5.1", pip)
        self.assertIn("SpatialVLA  act_token_len=3", r.stdout)
        self.assertNotIn("OpenVLA ", r.stdout)
        self.assertIn("Done (policy=spatialvla, gpu=default)", r.stdout)

    def test_spatialvla_only_on_blackwell(self):
        r, pip = self.run_setup("spatialvla", "blackwell")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("torch==2.7.0", pip)
        self.assertIn("whl/cu128", pip)
        self.assertIn("transformers==4.47.0", pip)
        self.assertNotIn("../openvla", pip)

    def test_openvla_only_stacks(self):
        for policy, transformers in (("openvla", "4.47.0"), ("openvla_v01", "4.40.1")):
            with self.subTest(policy=policy):
                r, pip = self.run_setup(policy)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("-e ../openvla", pip)
                self.assertNotIn("../SpatialVLA", pip)
                self.assertIn(f"transformers=={transformers}", pip)
                self.assertIn("OpenVLA     act_token_len=7", r.stdout)
                self.assertNotIn("SpatialVLA ", r.stdout)

    def test_all_checks_both_backbones(self):
        r, pip = self.run_setup("all")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("-e ../openvla", pip)
        self.assertIn("-e ../SpatialVLA", pip)
        self.assertIn("OpenVLA     act_token_len=7", r.stdout)
        self.assertIn("SpatialVLA  act_token_len=3", r.stdout)

    def test_a_backbone_that_did_not_install_fails_the_check(self):
        for broken in ("openvla", "spatialvla"):
            with self.subTest(broken=broken):
                r, _ = self.run_setup("all", STUB_BROKEN=broken)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(f"No module named 'stub_{broken}_backbone'", r.stderr)
                self.assertNotIn("Done (policy=all", r.stdout)

    def test_unknown_policy_installs_nothing(self):
        r, pip = self.run_setup("spatial_vla")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Unknown policy", r.stdout)
        self.assertEqual(pip, "")


if __name__ == "__main__":
    unittest.main()
