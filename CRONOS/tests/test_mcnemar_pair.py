"""`plotting/mcnemar_pair.py` reads the standalone eval's per-trial file. Internal:
the tool is not part of the public release (history/public_release/internal_paths.txt).

Run from the CRONOS directory:
    python -m pytest tests/ -q
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from evaluation import records as R  # noqa: E402
import test_eval_plan as T  # noqa: E402


class TestMcNemarPair(unittest.TestCase):
    simulate = T.TestRecordsAndOutputs.simulate
    plan_dict = T.TestRecordsAndOutputs.plan_dict

    def test_reads_every_round(self):
        from plotting import mcnemar_pair as mc
        plan, pd = self.plan_dict(domains=["in_domain"])
        with tempfile.TemporaryDirectory() as d:
            self.simulate(d, plan)
            path = Path(d) / R.PER_TRIAL
            rows = R.read_rows(path)
            for r in rows:
                r["prefix"] = f"in_domain_seq{r['seq_idx']}_task{r['task_idx']}"
            R.atomic_write_csv(path, R.PER_TRIAL_FIELDS, rows)
            self.assertEqual(len(mc.read_per_trial(path)), 6 * 4 * 64)
            self.assertEqual(len(mc.read_per_trial(path, {"training"})), 4 * 64)


if __name__ == "__main__":
    unittest.main()
