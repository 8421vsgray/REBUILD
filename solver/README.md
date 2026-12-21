# Euclidean transport projection

A semismooth Newton method projects each square candidate onto the uniform transport polytope.

```text
minimize    0.5 ||T - X||_F^2
subject to  T >= 0,  T 1 = T^T 1 = (1 / B) 1
```

## Usage

The solver is part of REBUILD and depends only on PyTorch. Run the following example from the repository root.

```python
import torch
from solver import project

batch_size = 32
X = 0.1 * torch.eye(batch_size, device="cuda" if torch.cuda.is_available() else "cpu")
T, info = project(X, relative_tol=1e-3, max_iter=200, return_info=True)
if info.get("status") != "verified":
    raise RuntimeError(f"Projection was not verified: {info}")
```

## Diagnostics

| Status | Meaning |
|---|---|
| `verified` | The plan passes feasibility and optimality checks. |
| `feasible_only` | Marginals and nonnegativity pass the feasibility checks. Optimality is unverified. |
| `failed` | The solver reports failure or the plan violates feasibility tolerances. |

Use `return_info=True` to inspect the certificate and residuals. Require `verified` when an optimality certificate is needed. The `EuclideanProjector` class manages optional dual and support warm starts across GW iterations. Training resets this state between directions and batches.

## Numerical validation

Run `python -m unittest discover -s solver/tests -v` from the repository root. The suite covers analytic cases, primal and dual feasibility, small convex reference problems and FP64 regression fixtures. The [source attribution](../THIRD_PARTY_NOTICES.md) records the revision used to generate the fixtures.
