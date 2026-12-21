"""Compatibility import for the original projection class."""

from ._semismooth_newton import SemismoothNewtonProjector as EuclideanProjector

__all__ = ["EuclideanProjector"]
