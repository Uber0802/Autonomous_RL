"""The plotting tools: shared style, colours and command line, and
`plot_eval_domains.py` / `plot_sequence_eval.py` on synthetic `eval_per_trial.csv`
files.

Needs pandas and matplotlib (`scripts/requirements_plot.txt`); skipped without them.

Run from the CRONOS directory:
    python -m pytest tests/ -q
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plotting"))

try:
    import plot as P
    import plot_common as C
    import plot_eval_domains as D
    import plot_rollout_success as R
    import plot_sequence_eval as SE
    from plot_common import Group, PlotConfig
except Exception:  # pandas / matplotlib missing
    D = None

TASKS = ("put red on blue", "put blue on red")
DOMAINS = ("in_domain", "out_of_domain", "close", "stacked")


def write_eval(glob_dir: Path, n_success: dict, n: int = 8, rounds=(0,)):
    """One eval glob dir: `n` trials per (round, domain, task), the first
    `n_success[(domain, task)]` of each round successful."""
    glob_dir.mkdir(parents=True)
    fields = ["seq_idx", "task_idx", "obj_set", "task", "env_idx", "success",
              "success_chained", "grasp", "obj_grasped", "prefix", "eval_kind",
              "seq_kind", "group", "pass_label"]
    with open(glob_dir / "eval_per_trial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rounds:
            for d in DOMAINS:
                for ti, task in enumerate(TASKS):
                    for e in range(n):
                        ok = int(e < n_success.get((d, task), 0))
                        w.writerow(dict(seq_idx=r, task_idx=ti, obj_set="rand", task=task,
                                        env_idx=e + ti * n, success=ok, success_chained=ok,
                                        grasp=1, obj_grasped=1, prefix=f"{d}_seq{r}_task{ti}",
                                        eval_kind=d, seq_kind="single", group="scene",
                                        pass_label="all_scenes"))


@unittest.skipIf(D is None, "pandas / matplotlib not installed")
class TestPlotEvalDomains(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # two series (eval seeds) for group A, one for group B
        write_eval(self.root / "a0", {("in_domain", TASKS[0]): 8, ("in_domain", TASKS[1]): 4,
                                      ("close", TASKS[0]): 2})
        write_eval(self.root / "a1", {("in_domain", TASKS[0]): 4, ("in_domain", TASKS[1]): 4,
                                      ("close", TASKS[0]): 6})
        write_eval(self.root / "b0", {("stacked", TASKS[1]): 8})

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, groups):
        return PlotConfig(name="t", out_dir=self.root / "out",
                          groups=[Group(label=l, chains=[[self.root / r] for r in runs])
                                  for l, runs in groups])

    def row(self, table, group, task, domain):
        m = table[(table.group == group) & (table.task == task) & (table.domain == domain)]
        self.assertEqual(len(m), 1)
        return m.iloc[0]

    def test_rates_mean_and_std_over_series(self):
        table = D.collect(self.cfg([("A", ["a0", "a1"]), ("B", ["b0"])]), ["success"], required=False)
        r = self.row(table, "A", TASKS[0], "in_domain")          # series rates 1.0 and 0.5
        self.assertAlmostEqual(r["mean"], 0.75)
        self.assertAlmostEqual(r["std"], 0.25)                   # population std
        self.assertEqual((r["n_series"], r["n_trials"]), (2, 16))
        r = self.row(table, "A", D.ALL_TASKS, "in_domain")       # 12/16 and 8/16
        self.assertAlmostEqual(r["mean"], 0.625)
        self.assertEqual(r["n_trials"], 32)
        r = self.row(table, "A", TASKS[0], "close")              # 0.25 and 0.75
        self.assertAlmostEqual(r["mean"], 0.5)
        r = self.row(table, "B", TASKS[1], "stacked")
        self.assertEqual((r["mean"], r["std"], r["n_series"]), (1.0, 0.0, 1))
        self.assertEqual(self.row(table, "B", TASKS[0], "stacked")["mean"], 0.0)

    def test_shards_of_one_eval_are_one_series(self):
        write_eval(self.root / "c_r0", {("in_domain", TASKS[0]): 8}, rounds=(0,))
        write_eval(self.root / "c_r1", {("in_domain", TASKS[0]): 0}, rounds=(1,))
        cfg = PlotConfig(name="t", out_dir=self.root / "out",
                         groups=[Group(label="C", chains=[[self.root / "c_r0", self.root / "c_r1"]])])
        r = self.row(D.collect(cfg, ["success"], required=False), "C", TASKS[0], "in_domain")
        self.assertEqual((r["mean"], r["n_series"], r["n_trials"]), (0.5, 1, 16))

    def test_domain_order_and_selection(self):
        self.assertEqual(D.order_domains(["stacked", "close", "zzz", "out_of_domain", "in_domain"]),
                         ["in_domain", "out_of_domain", "close", "stacked", "zzz"])
        self.assertEqual(D.order_domains(["in_domain", "close"], ["close", "nope", "in_domain"]),
                         ["close", "in_domain"])

    def test_missing_run_is_skipped(self):
        table = D.collect(self.cfg([("A", ["a0", "missing"]), ("gone", ["missing"])]),
                          ["success"], required=False)
        self.assertEqual(set(table.group), {"A"})
        self.assertEqual(self.row(table, "A", TASKS[0], "in_domain")["n_series"], 1)

    def test_markdown_and_figures(self):
        cfg = self.cfg([("A", ["a0", "a1"]), ("B", ["b0"])])
        table = D.collect(cfg, ["success"], required=False)
        domains = D.order_domains(table["domain"].unique())
        md = D.markdown(table, cfg, domains, {"close": "Cluttered"})
        self.assertIn("| Group | in-domain | out-of-domain | Cluttered | stacked |", md)
        self.assertIn("| A | 75.0 ± 25.0 | 0.0 ± 0.0 | 50.0 ± 25.0 | 0.0 ± 0.0 |", md)
        self.assertIn("| B | 0.0 | 0.0 | 0.0 | 100.0 |", md)        # one series: no ±
        written = D.render_all(table, cfg, domains, {}, per_task=True)
        self.assertEqual(len(written), 1 + len(TASKS))
        self.assertTrue(all(p.exists() and p.stat().st_size > 0 for p in written))


@unittest.skipIf(D is None, "pandas / matplotlib not installed")
class TestSharedStyleAndCli(unittest.TestCase):
    def test_one_style_is_applied_on_import(self):
        import matplotlib
        for key, value in C.STYLE_RC.items():
            self.assertIn(matplotlib.rcParams[key], (value, [value]), key)   # rc stores families as a list
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])
        self.assertEqual(matplotlib.rcParams["savefig.dpi"], C.SAVE_DPI)
        # axis titles are sentence case everywhere
        for label in list(C.METRIC_AXIS_LABEL.values()) + list(C.X_LABEL.values()):
            self.assertTrue(label[0].isupper(), label)

    def test_group_colours(self):
        from matplotlib.colors import to_hex, to_rgb
        plain = [Group(f"g{i}", []) for i in range(3)]
        self.assertEqual([to_hex(c) for c in C.group_colors(plain).values()],
                         [to_hex(c) for c in C.default_colors(3)])
        groups = [Group("A T=80", [], family="A"), Group("A T=320", [], family="A"),
                  Group("B T=80", [], family="B"), Group("B T=320", [], family="B"),
                  Group("fixed", [], color="#123456")]
        col = {k: to_rgb(v) for k, v in C.group_colors(groups).items()}
        self.assertEqual(to_hex(col["fixed"]), "#123456")
        luma = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
        # one hue per family, light to dark in config order; families differ
        self.assertGreater(luma(col["A T=80"]), luma(col["A T=320"]))
        self.assertGreater(luma(col["B T=80"]), luma(col["B T=320"]))
        self.assertGreater(col["A T=320"][2], col["A T=320"][0])       # blue family
        self.assertGreater(col["B T=320"][0], col["B T=320"][2])       # orange family
        # shade_families=False: every member takes the family's plain hue
        plain_hue = C.group_colors(groups, shade_families=False)
        self.assertEqual(plain_hue["A T=80"], plain_hue["A T=320"])
        self.assertNotEqual(plain_hue["A T=80"], plain_hue["B T=80"])
        # a group keeps its colour when another group is dropped from the figure
        self.assertEqual(C.group_colors(groups[:2]), {k: v for k, v in C.group_colors(groups).items()
                                                      if k.startswith("A")})

    def test_config_reads_colour_keys_and_rejects_unknown(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            path.write_text(json.dumps({"groups": [
                {"label": "a", "runs": ["/x"], "family": "F", "color": "red"}]}))
            g = C.load_plot_config(path).groups[0]
            self.assertEqual((g.family, g.color), ("F", "red"))
            path.write_text(json.dumps({"groups": [{"label": "a", "runs": ["/x"], "colour": "red"}]}))
            with self.assertRaisesRegex(ValueError, "unknown keys"):
                C.load_plot_config(path)

    def test_every_figure_takes_the_same_source_and_output_options(self):
        import contextlib
        import importlib
        import io
        self.assertEqual(set(P.FIGURES), {"eval-success", "rollout-success", "positions",
                                          "sequence", "domains"})
        for name, (module, _) in P.FIGURES.items():
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                importlib.import_module(module).main(["--help"])
            self.assertEqual(cm.exception.code, 0, name)
            for option in ("--config", "--run-dir", "--out-dir", "--name"):
                self.assertIn(option, out.getvalue(), f"{name} lacks {option}")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(P.main([]), 0)
            self.assertEqual(P.main(["no-such-figure"]), 2)


@unittest.skipIf(D is None, "pandas / matplotlib not installed")
class TestPlotSequenceEval(unittest.TestCase):
    def test_position_figures_in_both_layouts(self):
        import contextlib
        import io
        import json
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, n_ok in (("a", 8), ("b", 4)):
                write_eval(root / name, {("in_domain", t): n_ok for t in TASKS})
            cfg = root / "seq.json"
            cfg.write_text(json.dumps({"name": "s", "out_dir": str(root / "out"), "groups": [
                {"label": "A", "family": "F", "runs": [str(root / "a")]},
                {"label": "B", "family": "F", "runs": [str(root / "b")]}]}))
            with contextlib.redirect_stderr(io.StringIO()):
                common = ["sequence", "--config", str(cfg), "--metric", "success",
                          "--no-per-task", "--no-per-scene", "--no-final-eval"]
                P.main(common + ["--name", "renamed"])
                P.main(common + ["--name", "g", "--cluster-by", "group"])
                P.main(common + ["--name", "b", "--cluster-by", "both"])
            out = root / "out"
            names = sorted(p.name for p in out.glob("*.png"))
            by_position = "{}_seq_position_success_single_in_domain.png"
            by_group = "{}_seq_position_success_single_in_domain_by_group.png"
            self.assertIn(by_position.format("renamed"), names)          # default layout
            self.assertNotIn(by_group.format("renamed"), names)
            self.assertIn(by_group.format("g"), names)                   # group: instead
            self.assertNotIn(by_position.format("g"), names)
            self.assertIn(by_position.format("b"), names)                # both
            self.assertIn(by_group.format("b"), names)
            import pandas as pd
            t = pd.read_csv(out / "renamed_seq_position.csv")
            row = t[(t.group == "B") & (t.eval_kind == "in_domain") & (t.task == SE.ALL_TASKS)]
            self.assertEqual(sorted(row["position"]), [1, 2])
            self.assertTrue((row["mean"] == 0.5).all())
        self.assertEqual(SE.position_tick(3), "Task 3")
        self.assertEqual(SE.task_tick_line("put ketchup bottle on yellow_plate"),
                         "ketchup bottle \u2192 yellow plate")


def write_rollout(glob_dir: Path, rate: float, *, episodes=2, segments=4, envs=4) -> Path:
    """A synthetic `rollout_success.csv`: `rate` of the envs succeed in every segment."""
    glob_dir.mkdir(parents=True)
    with open(glob_dir / "rollout_success.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "segment", "total_steps", "total_resets", "env_idx",
                    "direction", "success", "consecutive_grasp", "is_src_obj_grasped"])
        step = 0
        for ep in range(1, episodes + 1):
            for seg in range(1, segments + 1):
                step += 80 * envs
                for env in range(envs):
                    ok = float(env < rate * envs)
                    w.writerow([ep, seg, step, (ep - 1) * envs, env, "forward", ok, ok, ok])
    return glob_dir


@unittest.skipIf(D is None, "pandas / matplotlib not installed")
class TestPlotRolloutSuccess(unittest.TestCase):
    def test_uses_the_shared_curve_style(self):
        import contextlib
        import io
        import json
        from unittest import mock
        self.assertEqual(R.ROLLOUT_FIGSIZE, C.CURVE_FIGSIZE)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = root / "r.json"
            cfg.write_text(json.dumps({"name": "r", "out_dir": str(root / "out"), "groups": [
                {"label": "A", "runs": [str(write_rollout(root / "a0", 0.5)),
                                        str(write_rollout(root / "a1", 0.25))]},
                {"label": "B", "runs": [str(write_rollout(root / "b0", 0.75))]}]}))
            seen = []
            real = C.save_figure

            def spy(fig, out_path):
                ax = fig.axes[0]
                seen.append({
                    "name": Path(out_path).name,
                    "size": tuple(fig.get_size_inches()),
                    "xlabel": (ax.get_xlabel(), ax.xaxis.label.get_fontsize()),
                    "ylabel": (ax.get_ylabel(), ax.yaxis.label.get_fontsize()),
                    "tick": ax.get_xticklabels()[0].get_fontsize(),
                    "widths": {line.get_linewidth() for line in ax.get_lines()
                               if line.get_transform() is ax.transData and len(line.get_xdata()) > 2},
                    "colors": [line.get_color() for line in ax.get_lines()
                               if line.get_transform() is ax.transData and len(line.get_xdata()) > 2],
                    "legend": ax.get_legend() is not None,
                    "grid": any(g.get_visible() for g in ax.get_xgridlines()),
                })
                return real(fig, out_path)

            with mock.patch.object(R, "save_figure", spy), \
                    contextlib.redirect_stderr(io.StringIO()):
                P.main(["rollout-success", "--config", str(cfg), "--smooth", "1"])
            names = [s["name"] for s in seen]
            self.assertEqual(names, ["r_rollout_success.png", "r_rollout_success_A.png",
                                     "r_rollout_success_B.png"])
            for s in seen:
                self.assertEqual(s["size"], tuple(C.CURVE_FIGSIZE), s["name"])
                self.assertEqual(s["xlabel"], (C.X_LABEL["total_steps"], C.AXIS_LABEL_PT))
                self.assertEqual(s["ylabel"], ("Rollout success rate", C.AXIS_LABEL_PT))
                self.assertEqual(s["tick"], C.TICK_LABEL_PT)
                self.assertEqual(s["widths"], {C.CURVE_LINEWIDTH}, s["name"])
                self.assertTrue(s["grid"])
            main, panel_a, panel_b = seen
            self.assertTrue(main["legend"])
            self.assertFalse(panel_a["legend"])
            # a group keeps its colour from the all-groups figure in its own figure
            self.assertEqual(panel_a["colors"][0], main["colors"][0])
            self.assertEqual(panel_b["colors"][0], main["colors"][1])
            self.assertNotEqual(main["colors"][0], main["colors"][1])
            for name in names:
                self.assertTrue((root / "out" / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
