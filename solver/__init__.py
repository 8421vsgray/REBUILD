"""Euclidean transport projection and feasibility checks."""

from typing import Any, Mapping

from .fastnewton_adapter import FastNewtonProjector
from .projection_interface import (
    ProjectionDiagnostics,
    ProjectionResult,
    TransportProjector,
    validate_transport_plan,
)
from .reference_projection import DykstraProjector

__all__ = [
    "DykstraProjector",
    "FastNewtonProjector",
    "ProjectionDiagnostics",
    "ProjectionResult",
    "TransportProjector",
    "build_projector",
    "validate_transport_plan",
]


def build_projector(solver_config: Mapping[str, Any]) -> TransportProjector:
    """Construct the transport projector from resolved solver options."""
    backend = str(solver_config.get("backend", "")).lower()
    if backend == "drot":
        raise ValueError("solver.backend 'drot' was removed. Use 'fastnewton'.")
    if backend != "fastnewton":
        raise ValueError("unsupported GW projector backend: {}".format(backend))

    allowed = {
        "backend",
        "relative_tol",
        "max_iter",
        "absolute_tol",
        "certificate_tol",
        "warm_start",
    }
    unknown = sorted(set(solver_config).difference(allowed))
    if unknown:
        raise ValueError("Unsupported FASTNEWTON solver field(s): {}".format(", ".join(unknown)))
    required = {"backend", "relative_tol", "max_iter"}
    missing = sorted(required.difference(solver_config))
    if missing:
        raise ValueError("solver config missing: {}".format(", ".join(missing)))

    return FastNewtonProjector(
        relative_tolerance=float(solver_config["relative_tol"]),
        max_iterations=int(solver_config["max_iter"]),
        absolute_tolerance=float(solver_config.get("absolute_tol", 1.0e-8)),
        certificate_tolerance=(
            None
            if "certificate_tol" not in solver_config
            else float(solver_config["certificate_tol"])
        ),
        warm_start=solver_config.get("warm_start", True),
    )
