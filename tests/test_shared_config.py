"""Regression checks for compact dataset files and explicit overrides."""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from configuration import TRAINING_DEFAULTS, export_settings, parse_training_args
from main_train import load_config_file, write_config_snapshot
from pseudolabel import _config
from pseudolabel.gw import projector_from_solver_config


CONFIG = Path(__file__).resolve().parents[1] / "config"


class SharedConfigTests(unittest.TestCase):
    def load_with(self, **changes):
        raw = yaml.safe_load((CONFIG / "scene15.yaml").read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.yaml"
            path.write_text(yaml.safe_dump({**raw, **changes}))
            return load_config_file(path)

    def test_only_scene15_disables_projection_warm_starts(self):
        for path in CONFIG.glob("*.yaml"):
            with self.subTest(config=path.name):
                raw = yaml.safe_load(path.read_text())
                warm_start = path.stem != "scene15"
                overrides = {} if warm_start else {"solver": {"warm_start": False}}
                self.assertEqual({k: raw[k] for k in raw.keys() & _config.FIELDS}, overrides)
                cfg = load_config_file(path)
                self.assertNotIn("algorithm", cfg)
                self.assertEqual(cfg["init"], "diagonal")
                self.assertEqual(
                    cfg["prior_gate"], dict(lock=True, lockmass=0.001, on_projection_failure=True)
                )
                self.assertEqual(
                    cfg["solver"],
                    dict(relative_tol=0.001, max_iter=200, warm_start=warm_start),
                )
                projector = projector_from_solver_config(cfg["solver"])
                self.assertIs(projector.warm_start, warm_start)
                compact = _config.compact(cfg)
                self.assertEqual({k: compact[k] for k in compact.keys() & _config.FIELDS}, overrides)
                if not warm_start:
                    self.assertEqual((cfg["warmup_epochs"], cfg["diagonal_epochs"]), (20, 20))

    def test_partial_overrides_survive_a_compact_snapshot(self):
        overrides = dict(solver={"warm_start": False}, prior_gate={"lock": False})
        first = self.load_with(**overrides)
        other = self.load_with(solver={})
        self.assertFalse(first["solver"]["warm_start"])
        self.assertFalse(projector_from_solver_config(first["solver"]).warm_start)
        self.assertTrue(other["solver"]["warm_start"])
        self.assertTrue(other["prior_gate"]["lock"])
        with TemporaryDirectory() as tmp:
            first["output_dir"] = tmp
            write_config_snapshot(Namespace(**first))
            path = Path(tmp) / "config_effective.yaml"
            raw = yaml.safe_load(path.read_text())
            for key in overrides:
                self.assertEqual(raw[key], overrides[key])
            self.assertEqual(load_config_file(path), first)

    def test_legacy_aliases_are_not_shadowed(self):
        cfg = self.load_with(prior_gate={"enabled": False, "offdiag_tol": 0.2})
        gate = cfg["prior_gate"]
        self.assertNotIn("lock", gate)
        self.assertNotIn("lockmass", gate)
        self.assertFalse(gate["enabled"])
        self.assertEqual(gate["offdiag_tol"], 0.2)
        self.assertEqual(_config.compact(cfg)["prior_gate"], gate)

    def test_archived_v1_keeps_its_original_behavior(self):
        cfg = load_config_file(CONFIG / "archive" / "scene15_v1.yaml")
        self.assertNotIn("prior_gate", cfg)
        self.assertTrue(projector_from_solver_config(cfg["solver"]).warm_start)
        self.assertEqual(cfg["solver"]["relative_tol"], 1e-4)

    def test_invalid_options_are_not_silently_replaced(self):
        for changes in [
            {"solver": None},
            {"prior_gate": []},
            {"solver": {"warm_start": 1}},
            {"solver": {"max_iter": False}},
            {"solver": {"unknown": True}},
            {"prior_gate": {"lockmass": -0.01}},
            {"init": "uniform"},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load_with(**changes)

    def test_dataset_files_only_specify_overrides(self):
        for path in CONFIG.glob("*.yaml"):
            with self.subTest(dataset=path.stem):
                raw = yaml.safe_load(path.read_text())
                self.assertFalse(
                    {"n_views", "min_blr", "eval_batch_size", "steps", "step_size"} & raw.keys()
                )
                self.assertTrue({"gw_steps", "gw_step_size"} <= raw.keys())
                for key, value in TRAINING_DEFAULTS.items():
                    if key in raw:
                        self.assertNotEqual(raw[key], value)
                resolved = load_config_file(path)
                self.assertEqual(resolved["n_views"], len(raw["view_indices"]))
                self.assertEqual(resolved["eval_batch_size"], raw["batch_size"])
                self.assertEqual(resolved["min_blr"], raw["blr"])
                self.assertEqual(
                    resolved["ema_dropout"], raw.get("ema_dropout", resolved["drop_rate"])
                )

    def test_cli_overrides_precede_inherited_values(self):
        args = parse_training_args(
            [
                "--config_file",
                str(CONFIG / "scene15.yaml"),
                "--seed",
                "4",
                "--num_runs",
                "1",
                "--m_ratio",
                "0.5",
                "--gw_steps",
                "9",
                "--gw_step_size",
                "0.02",
                "--batch_size",
                "128",
                "--blr",
                "0.0002",
                "--drop_rate",
                "0.4",
                "--diagonal_epochs",
                "7",
            ]
        )
        self.assertEqual((args.seed, args.num_runs, args.m_ratio), (4, 1, 0.5))
        self.assertEqual((args.steps, args.step_size), (9, 0.02))
        self.assertEqual((args.batch_size, args.eval_batch_size), (128, 128))
        self.assertEqual((args.min_blr, args.ema_dropout), (0.0002, 0.4))
        self.assertEqual((args.diagonal_epochs, args.start_rectify_epoch), (7, 7))
        self.assertEqual(args.warmup_epochs, 20)

    def test_explicit_training_exceptions_are_preserved(self):
        food = parse_training_args(
            ["--config_file", str(CONFIG / "food101.yaml"), "--start_rectify_epoch", "20"]
        )
        self.assertEqual((food.warmup_epochs, food.diagonal_epochs), (30, 20))
        hw = parse_training_args(
            [
                "--config_file",
                str(CONFIG / "handwritten.yaml"),
                "--drop_rate",
                "0.4",
                "--eval_batch_size",
                "64",
            ]
        )
        self.assertEqual((hw.ema_dropout, hw.eval_batch_size), (0.0, 64))

    def test_legacy_gw_keys_resolve_and_conflicts_fail(self):
        current = load_config_file(CONFIG / "scene15.yaml")
        raw = yaml.safe_load((CONFIG / "scene15.yaml").read_text())
        raw["steps"] = raw.pop("gw_steps")
        raw["step_size"] = raw.pop("gw_step_size")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene15.yaml"
            path.write_text(yaml.safe_dump(raw))
            self.assertEqual(load_config_file(path), current)
        with self.assertRaisesRegex(ValueError, "cannot disagree"):
            self.load_with(steps=10)
        with self.assertRaisesRegex(ValueError, "cannot disagree"):
            self.load_with(step_size=0.5)

    def test_snapshot_from_training_namespace_can_be_reloaded(self):
        args = parse_training_args(
            [
                "--config_file",
                str(CONFIG / "handwritten.yaml"),
                "--gw_steps",
                "4",
                "--seed",
                "2",
                "--num_runs",
                "1",
            ]
        )
        with TemporaryDirectory() as tmp:
            args.output_dir = tmp
            args.run_id = "run"
            args.train_id = 0
            args.visual_dir = tmp
            write_config_snapshot(args)
            path = Path(tmp) / "config_effective.yaml"
            raw = yaml.safe_load(path.read_text())
            self.assertEqual(raw, export_settings(args))
            self.assertEqual(raw["gw_steps"], 4)
            self.assertFalse(
                {"steps", "config_file", "train_id", "run_id", "visual_dir"} & raw.keys()
            )
            resolved = load_config_file(path)
            for field in (
                "steps",
                "step_size",
                "solver",
                "prior_gate",
                "seed",
                "num_runs",
                "ema_dropout",
            ):
                self.assertEqual(resolved[field], getattr(args, field))

    def test_original_model_and_projector_imports(self):
        from model import CorreGenBaselineModel, OursModel, STRIDEModel
        from solver import EuclideanProjector, build_projector

        self.assertIs(CorreGenBaselineModel, STRIDEModel)
        self.assertIs(OursModel, STRIDEModel)
        self.assertIsInstance(build_projector({}), EuclideanProjector)
        self.assertIs(projector_from_solver_config, build_projector)

    def test_baseline_defaults_are_omitted_but_overrides_are_saved(self):
        args = parse_training_args(["--config_file", str(CONFIG / "scene15.yaml")])
        self.assertFalse(
            {"beta", "reg", "rho", "m", "p", "start_guide_epoch", "embed_dim"}
            & export_settings(args).keys()
        )
        args.beta = 0.2
        self.assertEqual(export_settings(args)["beta"], 0.2)

    def test_repeated_invocations_keep_independent_snapshots(self):
        from main_train import main
        from unittest.mock import patch

        def metrics(args, logger):
            value = 0.5 + 0.01 * args.seed
            return {199: {"k-means": dict.fromkeys(("acc", "nmi", "ari", "car", "f"), value)}}

        with TemporaryDirectory() as tmp, patch("main_train.train_one_seed", side_effect=metrics):
            for steps in (2, 3):
                args = parse_training_args(
                    [
                        "--config_file",
                        str(CONFIG / "scene15.yaml"),
                        "--output_dir",
                        tmp,
                        "--num_runs",
                        "2",
                        "--gw_steps",
                        str(steps),
                    ]
                )
                main(args)
            runs = list(Path(tmp).glob("run_*"))
            self.assertEqual(len(runs), 2)
            self.assertEqual(
                {load_config_file(path / "config_effective.yaml")["steps"] for path in runs}, {2, 3}
            )
            for path in runs:
                for seed in (1, 2):
                    saved = load_config_file(path / f"seed_{seed}" / "config_effective.yaml")
                    self.assertEqual(saved["seed"], seed)
                self.assertIn("ACC = 51.50(0.50)", (path / "log_summary.txt").read_text())

    def test_unsupported_legacy_selectors_fail(self):
        with self.assertRaisesRegex(ValueError, "Unsupported legacy projection"):
            self.load_with(solver={"backend": "unknown"})
        with self.assertRaisesRegex(ValueError, "Unknown legacy training"):
            self.load_with(algorithm="unknown")
