"""Euclidean projection onto the transport polytope."""

from typing import Any, Mapping

from .diagnostics import kkt_diagnostics, primal_dual_certificate
from .projection import ProjectionFailure, project
from .projection_interface import (
    ProjectionDiagnostics,
    ProjectionResult,
    TransportProjector,
    validate_transport_plan,
)
from .transport import EuclideanProjector

__all__ = [
    "EuclideanProjector",
    "ProjectionDiagnostics",
    "ProjectionFailure",
    "ProjectionResult",
    "TransportProjector",
    "build_projector",
    "kkt_diagnostics",
    "primal_dual_certificate",
    "project",
    "validate_transport_plan",
]


def build_projector(options: Mapping[str, Any]) -> EuclideanProjector:
    """Create the stateful projector used during GW refinement."""
    parameters = {
        "relative_tol": "relative_tolerance",
        "absolute_tol": "absolute_tolerance",
        "certificate_tol": "certificate_tolerance",
        "max_iter": "max_iterations",
        "warm_start": "warm_start",
    }
    unknown = options.keys() - parameters.keys()
    if unknown:
        raise ValueError(f"Unknown projection options: {', '.join(sorted(unknown))}")
    return EuclideanProjector(**{parameters[key]: value for key, value in options.items()})
