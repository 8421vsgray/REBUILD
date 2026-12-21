"""Transport defaults and compatibility with earlier experiment files."""

from typing import NamedTuple

_DEFAULTS = {
    "init": "diagonal",
    "prior_gate": {"lock": True, "lockmass": 0.001, "on_projection_failure": True},
    "solver": {
        "relative_tol": 0.001,
        "max_iter": 200,
        "warm_start": False,
    },
}
FIELDS = frozenset(_DEFAULTS)
_GATE_ALIASES = {"lock": "enabled", "lockmass": "offdiag_tol"}


class DiagonalPrior(NamedTuple):
    enabled: bool
    minimum_off_diagonal_mass: float
    fallback_on_failure: bool


def diagonal_prior(options):
    """Read the prior from a resolved configuration or a legacy run."""
    options = options or {}
    defaults = _DEFAULTS["prior_gate"]
    return DiagonalPrior(
        bool(options.get("lock", options.get("enabled", False))),
        float(options.get("lockmass", options.get("offdiag_tol", defaults["lockmass"]))),
        bool(options.get("on_projection_failure", defaults["on_projection_failure"])),
    )


def _mapping(config, name, extra=()):
    value = config.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown = value.keys() - _DEFAULTS[name].keys() - set(extra)
    if unknown:
        raise ValueError(f"Unknown {name} field(s): {', '.join(sorted(unknown))}")
    return value


def resolve(config):
    """Resolve and validate independent per-run settings before training."""
    # Archived v1 files used an implicit unlocked gate and a warm projector.
    legacy = config.get("config_version") == 1
    if config.setdefault("init", _DEFAULTS["init"]) != "diagonal":
        raise ValueError("the current STRIDE configuration requires init=diagonal")
    if not legacy or "prior_gate" in config:
        gate = _mapping(config, "prior_gate", _GATE_ALIASES.values())
        for field in ("enabled", "lock", "on_projection_failure"):
            if field in gate and not isinstance(gate[field], bool):
                raise ValueError(f"prior_gate.{field} must be boolean")
        for field in ("lockmass", "offdiag_tol"):
            if field in gate and not float(gate[field]) >= 0.0:
                raise ValueError(f"prior_gate.{field} must be non-negative")
        if not legacy:
            # Never shadow an explicitly supplied legacy alias with a default.
            defaults = {
                k: v for k, v in _DEFAULTS["prior_gate"].items() if _GATE_ALIASES.get(k) not in gate
            }
            config["prior_gate"] = {**defaults, **gate}

    solver = _mapping(config, "solver", ("absolute_tol", "certificate_tol"))
    defaults = _DEFAULTS["solver"].copy()
    if legacy:
        defaults.pop("warm_start")
    solver = {**defaults, **solver}
    for field in ("relative_tol", "absolute_tol", "certificate_tol"):
        if field in solver:
            value = float(solver[field])
            if not 0.0 < value < float("inf"):
                raise ValueError(f"solver.{field} must be positive and finite")
            solver[field] = value
    if "warm_start" in solver and not isinstance(solver["warm_start"], bool):
        raise ValueError("solver.warm_start must be boolean")
    if type(solver["max_iter"]) is not int or solver["max_iter"] <= 0:
        raise ValueError("solver.max_iter must be a positive integer")
    config["solver"] = solver


def compact(config):
    """Keep overrides visible in logs and snapshots without changing runtime state."""
    out = dict(config)
    if out.get("config_version") == 1 or "solver" not in out:
        return out
    for key, default in _DEFAULTS.items():
        value = out.get(key)
        if isinstance(default, dict) and isinstance(value, dict):
            if key == "prior_gate" and value.keys() & _GATE_ALIASES.values():
                continue
            value = {k: v for k, v in value.items() if k not in default or v != default[k]}
            if value:
                out[key] = value
            else:
                out.pop(key, None)
        elif value == default:
            del out[key]
    return out


def uses_gw(args):
    """Archived baseline runs have no GW projection settings."""
    return (
        getattr(args, "solver", None) is not None
        and getattr(args, "algorithm", None) != "corregen_baseline"
    )
