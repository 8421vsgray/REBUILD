"""Save a reproducible B=512 comparison of CVXPY and semismooth Newton projection."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from solver.benchmarks.cvxpy_reference import solve_reference
from solver.benchmarks.gw_like import generate_gw_like, gw_candidate
from solver import primal_dual_certificate, project


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    B, dim, mr, seed = 512, 64, 0.5, 20261020
    output_dir = Path("output") / "benchmarks"
    output_dir.mkdir(exist_ok=True)
    sample = generate_gw_like(B=B, dim=dim, mr=mr, seed=seed, dtype=torch.float64)
    matrix = gw_candidate(sample["transport"], sample["d_source"], sample["d_target"])
    cvx_start = time.perf_counter()
    reference, reference_objective, cvx_status = solve_reference(
        matrix, eps_abs=1.0e-8, eps_rel=1.0e-8, max_iter=200_000
    )
    cvx_seconds = time.perf_counter() - cvx_start
    reference = torch.as_tensor(reference, dtype=torch.float64)
    projected_start = time.perf_counter()
    projected, info = project(matrix, relative_tol=1.0e-3, max_iter=50, return_info=True)
    projected_seconds = time.perf_counter() - projected_start
    projected_objective = 0.5 * (projected - matrix).square().sum().item()
    artifact = {
        "source": "synthetic_gw_like",
        "B": B,
        "dim": dim,
        "mr": mr,
        "seed": seed,
        "dtype": str(matrix.dtype),
        "device": str(matrix.device),
        "cvxpy": {
            "solver": "OSQP",
            "status": cvx_status,
            "eps_abs": 1.0e-8,
            "eps_rel": 1.0e-8,
            "max_iter": 200_000,
            "seconds": cvx_seconds,
            "objective": reference_objective,
            "row_residual": float((reference.sum(1) - 1.0 / B).abs().max()),
            "col_residual": float((reference.sum(0) - 1.0 / B).abs().max()),
            "min": float(reference.min()),
        },
        "semismooth_newton": {
            "relative_tol": 1.0e-3,
            "max_iter": 50,
            "seconds": projected_seconds,
            "objective": projected_objective,
            "max_abs_error": float((projected - reference).abs().max()),
            "mean_abs_error": float((projected - reference).abs().mean()),
            "objective_abs_gap": abs(projected_objective - reference_objective),
            "objective_rel_gap": abs(projected_objective - reference_objective)
            / abs(reference_objective),
            "row_residual": float((projected.sum(1) - 1.0 / B).abs().max()),
            "col_residual": float((projected.sum(0) - 1.0 / B).abs().max()),
            "min": float(projected.min()),
            "info": {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool))},
            "certificate": primal_dual_certificate(matrix, projected, info.get("dual_state")),
        },
        "sha256": {
            "input": tensor_sha256(matrix),
            "cvxpy_solution": tensor_sha256(reference),
            "projected_plan": tensor_sha256(projected),
        },
    }
    torch.save(
        {"input": matrix, "cvxpy_solution": reference, "projected_plan": projected},
        output_dir / "b512_cvxpy_mr05_20261020.pt",
    )
    with (output_dir / "b512_cvxpy_mr05_20261020.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
    print(json.dumps(artifact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
