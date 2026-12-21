# FASTNEWTON

FASTNEWTON uses a semismooth Newton method for Euclidean projection onto the uniform transport polytope.

```text
minimize    0.5 ||T - X||_F^2
subject to  T >= 0,  T 1 = T^T 1 = (1 / B) 1
```

## Installation

Install the project requirements and the solver package from the REBUILD root.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e ./solver/FASTNEWTON
```

## Projection

```python
import torch
from fastnewton import project

batch_size = 32
X = 0.1 * torch.eye(batch_size, device="cuda")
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

Use `return_info=True` to inspect the certificate and residuals. Require `verified` when an optimality certificate is needed. The training adapter and the validation routines are exposed through the top-level `solver` package.

See [source provenance](vendor/BASELINE_PROVENANCE.md) for the reference implementation used in regression tests.
