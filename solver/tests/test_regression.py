"""Compare projected plans with fixed FP64 outputs from the reference implementation."""

import json
from pathlib import Path
import unittest

import torch

from solver import project


class RegressionTests(unittest.TestCase):
    def test_pinned_reference_plans(self):
        path = Path(__file__).with_name("reference_plans.json")
        for case in json.loads(path.read_text(encoding="utf-8")):
            candidate = torch.tensor(case["candidate"], dtype=torch.float64)
            expected = torch.tensor(case["plan"], dtype=torch.float64)
            with self.subTest(size=len(candidate)):
                plan, info = project(candidate, max_iter=50, relative_tol=1e-3, return_info=True)
                torch.testing.assert_close(plan, expected, rtol=1e-12, atol=1e-14)
                self.assertEqual(info["solver"], case["solver"])
                self.assertEqual(info["iterations"], case["iterations"])
