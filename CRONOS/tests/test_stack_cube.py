"""StackCubeBridge-v1: layout tables and wrapper hooks. No GPU, no sim instance.

Importing `envs.stack_cube` needs ManiSkill / SAPIEN installed (it registers the
env); the tests are skipped where they are not.

Run from the CRONOS directory:
    python -m pytest tests/ -q
"""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    from envs import stack_cube as SC
except Exception as e:  # ManiSkill / SAPIEN / cv2 missing
    SC = None
    _IMPORT_ERROR = e


@unittest.skipIf(SC is None, "envs.stack_cube not importable (ManiSkill missing)")
class TestStackCube(unittest.TestCase):
    CENTRE = np.array([-0.16, 0.0])

    def test_close_layouts(self):
        cfg = SC.close_pose_configs(2)
        self.assertEqual(cfg.shape[1:], (2, 3))
        self.assertGreater(len(cfg), 0)
        half = np.array(SC.ID_HALF_EXTENT)
        d = np.linalg.norm(cfg[:, 0, :2] - cfg[:, 1, :2], axis=1)
        np.testing.assert_allclose(d, SC.CLOSE_DIST, atol=1e-9)
        # never interpenetrating, whatever the yaws: two half-diagonals apart
        self.assertGreater(SC.CLOSE_DIST, 2 * SC.CUBE_HALF_SIZE * np.sqrt(2))
        # slot 0 on the in-domain grid, slot 1 inside the extent + margin
        self.assertTrue(np.all(np.abs(cfg[:, 0, :2] - self.CENTRE) <= half + 1e-9))
        self.assertTrue(np.all(np.abs(cfg[:, 1, :2] - self.CENTRE) <= half + SC.CLOSE_MARGIN + 1e-9))
        np.testing.assert_allclose(cfg[:, :, 2], SC.SPAWN_Z)
        # every grid point keeps at least one direction
        self.assertEqual(len({tuple(np.round(p, 6)) for p in cfg[:, 0, :2]}), len(SC.GRID_POS_UNIT))
        self.assertEqual(len({tuple(np.round(r, 6)) for r in cfg.reshape(len(cfg), -1)}), len(cfg))

    def test_close_is_two_cubes_only(self):
        for n in (3, 4):
            with self.assertRaises(ValueError):
                SC.close_pose_configs(n)

    def test_eval_domains_are_known_to_the_plan(self):
        from evaluation.plan import EXTRA_DOMAINS, KNOWN_DOMAINS, VALID_DOMAINS
        self.assertTrue(set(SC.StackCubeBridge.EVAL_DOMAINS) <= set(KNOWN_DOMAINS))
        self.assertTrue(set(VALID_DOMAINS) <= set(SC.StackCubeBridge.EVAL_DOMAINS))
        self.assertTrue(set(EXTRA_DOMAINS) <= set(SC.StackCubeBridge.EVAL_DOMAINS))

    def test_gym_kwargs_rejects_hsr_and_lsr(self):
        ok = SimpleNamespace(env_n=1, env_m=1, reset_unsuitable=False, enable_backward=False)
        self.assertEqual(SC.gym_kwargs(ok), {"N": 2})
        for flag in ("reset_unsuitable", "enable_backward"):
            bad = SimpleNamespace(**{**vars(ok), flag: True})
            with self.assertRaises(NotImplementedError):
                SC.gym_kwargs(bad)

    def test_seed_reset_options(self):
        opts = SC.seed_reset_options(SimpleNamespace(env_n=1, env_m=1))
        self.assertEqual(opts, {"obj1_index": 1, "plate1_index": 2})

    def test_sample_configs_name_valid_colours(self):
        import yaml
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / "configs"
        for name in ("stack_cube_1x1.yaml", "stack_cube_1x1_red_blue.yaml"):
            cfg = yaml.safe_load((root / name).read_text())
            for g in cfg["groups"]:
                ids = list(g["obj"]) + list(g["recep"])
                self.assertEqual(len(ids), 2, name)
                self.assertEqual(len(set(ids)), 2, name)
                self.assertTrue(all(1 <= i <= len(SC.CUBE_NAMES) for i in ids), name)


if __name__ == "__main__":
    unittest.main()
