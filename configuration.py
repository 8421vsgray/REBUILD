"""Dataset configuration, command-line overrides and validation."""

import argparse
from pathlib import Path

import yaml

from pseudolabel import _config as gw_config

# Run settings shared by all canonical STRIDE datasets.
TRAINING_DEFAULTS = {
    "data_path": "dataset",
    "data_norm": "standard",
    "epochs": 200,
    "warmup_epochs": 20,
    "diagonal_epochs": 20,
    "weight_decay": 0.0,
    "temperature": 0.5,
    "drop_rate": 0.2,
    "m_ratio": 0.8,
    "num_runs": 5,
    "seed": 1,
    "device": "cuda:0",
    "output_dir": "output",
}
_BASELINE_DEFAULTS = {
    "beta": 0.5,
    "reg": 0.03,
    "rho": 0.2,
    "start_guide_epoch": 100,
    "p": 0.1,
    "m": 10,
}
MAX_BATCH_SIZE = 2000
SUPPORTED_CONFIG_FIELDS = gw_config.FIELDS | {
    "algorithm",
    "alignment_diagnostics",
    "batch_size",
    "beta",
    "blr",
    "config_version",
    "data_norm",
    "data_path",
    "dataset",
    "diagonal_epochs",
    "device",
    "drop_rate",
    "ema_dropout",
    "target_drop_rate",
    "embed_dim",
    "encoder_dim",
    "epochs",
    "eval_batch_size",
    "lr",
    "m",
    "m_ratio",
    "min_blr",
    "min_lr",
    "momentum",
    "n_classes",
    "n_views",
    "num_runs",
    "num_workers",
    "output_dir",
    "p",
    "pin_mem",
    "print_freq",
    "reg",
    "rho",
    "save_ckpt",
    "seed",
    "start_epoch",
    "start_guide_epoch",
    "start_rectify_epoch",
    "step_size",
    "steps",
    "transport_gradient",
    "temperature",
    "threads",
    "train_time",
    "view_indices",
    "warmup_epochs",
    "weight_decay",
}
ALIGNMENT_DIAGNOSTIC_FIELDS = {
    "enabled",
    "output_subdir",
    "softmax_temperatures",
}
STANDARD_CONFIG_REQUIRED_FIELDS = {
    "dataset",
    "view_indices",
    "n_classes",
    "encoder_dim",
    "batch_size",
    "blr",
    "momentum",
    "steps",
    "step_size",
}
_GW_KEYS = {"gw_steps": "steps", "gw_step_size": "step_size"}


def _normalize_keys(values):
    values = dict(values)
    # Accept identifiers from earlier experiment snapshots only at the input boundary.
    if values.get("algorithm") == "stride_gw":
        values.pop("algorithm")
    elif "algorithm" in values and values["algorithm"] != "corregen_baseline":
        raise ValueError("Unknown legacy training algorithm")
    options = values.get("solver")
    if isinstance(options, dict) and "backend" in options:
        options = dict(options)
        if str(options.pop("backend")).lower() != "fastnewton":
            raise ValueError("Unsupported legacy projection method")
        values["solver"] = options
    for key, internal in _GW_KEYS.items():
        if key in values:
            if internal in values and values[internal] != values[key]:
                raise ValueError(f"{key} and {internal} cannot disagree")
            values[internal] = values.pop(key)
    return values


def _apply_training_defaults(config):
    if "start_rectify_epoch" in config:
        config.setdefault("diagonal_epochs", config["start_rectify_epoch"])
    for key, value in TRAINING_DEFAULTS.items():
        config.setdefault(key, value)
    views = config.get("view_indices")
    if isinstance(views, list):
        config.setdefault("n_views", len(views))
    config.setdefault("eval_batch_size", config.get("batch_size"))
    config.setdefault("min_blr", config.get("blr"))
    if "target_drop_rate" not in config:
        config.setdefault("ema_dropout", config["drop_rate"])


def get_args_parser(*, defaults=True):
    """Expose training options while accepting historical CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train a multi-view clustering model",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    parser.add_argument("--config_file", help="YAML path or dataset filename under config/")
    parser.add_argument(
        "--validate_config", action="store_true", help="Check settings without training"
    )
    data = parser.add_argument_group("Data and output")
    data.add_argument("--data_path")
    data.add_argument("--data_norm", choices=["standard", "min-max", "l2-norm"])
    data.add_argument("--m_ratio", type=float, help="Mismatch ratio in [0, 1]")
    data.add_argument("--output_dir")
    data.add_argument("--device")
    data.add_argument("--seed", type=int, help="First training seed")
    data.add_argument("--num_runs", type=int)
    data.add_argument("--save_ckpt", action="store_true")
    data.add_argument("--threads", type=int)
    data.add_argument("--num_workers", type=int)
    data.add_argument("--pin_mem", action="store_true")
    data.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    training = parser.add_argument_group("Training")
    for name in (
        "batch_size",
        "eval_batch_size",
        "epochs",
        "warmup_epochs",
        "start_epoch",
        "print_freq",
    ):
        training.add_argument("--" + name, type=int)
    for name in (
        "temperature",
        "momentum",
        "drop_rate",
        "ema_dropout",
        "weight_decay",
        "lr",
        "min_lr",
        "blr",
        "min_blr",
    ):
        training.add_argument("--" + name, type=float)
    refinement = parser.add_argument_group("GW refinement")
    refinement.add_argument(
        "--diagonal_epochs",
        "--start_rectify_epoch",
        type=int,
        help="Epochs of diagonal supervision before refinement",
    )
    refinement.add_argument("--gw_steps", type=int, help="Projected gradient steps per batch")
    refinement.add_argument("--gw_step_size", type=float, help="GW step size")

    # Compatibility with earlier experiment commands.
    for name, dtype in (
        ("dataset", str),
        ("n_views", int),
        ("n_classes", int),
        ("embed_dim", int),
        ("target_drop_rate", float),
        ("beta", float),
        ("reg", float),
        ("rho", float),
        ("start_guide_epoch", int),
        ("p", float),
        ("m", float),
    ):
        parser.add_argument("--" + name, type=dtype, help=argparse.SUPPRESS)
    parser.add_argument("--encoder_dim", type=list, nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--algorithm", help=argparse.SUPPRESS)
    if defaults:
        # Preserve the original entry point for runs without a dataset file.
        parser.set_defaults(
            **{key: value for key, value in TRAINING_DEFAULTS.items() if key != "diagonal_epochs"}
        )
        parser.set_defaults(
            config_file=None,
            validate_config=False,
            dataset="LandUse21",
            data_path="./",
            output_dir="output_log_test",
            m_ratio=0.0,
            seed=None,
            num_runs=None,
            encoder_dim=[],
            embed_dim=0,
            n_views=2,
            n_classes=10,
            batch_size=256,
            eval_batch_size=None,
            blr=5e-4,
            min_blr=5e-4,
            lr=None,
            min_lr=None,
            momentum=0.99,
            ema_dropout=None,
            target_drop_rate=None,
            threads=8,
            num_workers=0,
            pin_mem=True,
            print_freq=5,
            start_epoch=0,
            save_ckpt=False,
            start_rectify_epoch=20,
            **_BASELINE_DEFAULTS,
        )
    return parser


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_standard_config(configs):
    missing = sorted(STANDARD_CONFIG_REQUIRED_FIELDS.difference(configs))
    if missing:
        raise ValueError("Missing configuration fields: {}".format(", ".join(missing)))

    n_views = configs.get("n_views")
    if not _is_integer(n_views) or n_views <= 0:
        raise ValueError("n_views must be a positive integer")

    view_indices = configs["view_indices"]
    if (
        not isinstance(view_indices, list)
        or len(view_indices) != n_views
        or any(not _is_integer(index) or index < 0 for index in view_indices)
        or len(set(view_indices)) != len(view_indices)
    ):
        raise ValueError("view_indices must be a unique list of non-negative integers")

    encoder_dim = configs["encoder_dim"]
    if (
        not isinstance(encoder_dim, list)
        or len(encoder_dim) != n_views
        or any(
            not isinstance(view_layers, list)
            or len(view_layers) < 2
            or not _is_integer(view_layers[0])
            or view_layers[0] <= 0
            for view_layers in encoder_dim
        )
    ):
        raise ValueError("encoder_dim must provide one positive input dimension per view")

    if configs["data_norm"] not in {"standard", "min-max", "l2-norm"}:
        raise ValueError("data_norm must be standard, min-max or l2-norm")
    if not _is_integer(configs["batch_size"]) or not 0 < configs["batch_size"] <= MAX_BATCH_SIZE:
        raise ValueError("batch_size must be a positive integer <= {}".format(MAX_BATCH_SIZE))
    if "eval_batch_size" in configs and (
        not _is_integer(configs["eval_batch_size"])
        or not 0 < configs["eval_batch_size"] <= MAX_BATCH_SIZE
    ):
        raise ValueError("eval_batch_size must be a positive integer <= {}".format(MAX_BATCH_SIZE))
    if not 0.0 <= float(configs["m_ratio"]) <= 1.0:
        raise ValueError("m_ratio must be in [0, 1]")
    if (
        configs.get("ema_dropout") is not None
        and configs.get("target_drop_rate") is not None
        and float(configs["ema_dropout"]) != float(configs["target_drop_rate"])
    ):
        raise ValueError("ema_dropout and deprecated target_drop_rate cannot disagree")
    for field in ("drop_rate", "ema_dropout", "target_drop_rate"):
        if field in configs and configs[field] is not None:
            if not 0.0 <= float(configs[field]) < 1.0:
                raise ValueError("{} must be in [0, 1)".format(field))
    if configs.get("algorithm") is None and n_views != 2:
        raise ValueError("STRIDE requires exactly two views")
    for option in ("epochs", "num_runs", "print_freq"):
        if option in configs and (not _is_integer(configs[option]) or configs[option] < 1):
            raise ValueError(f"{option} must be a positive integer")
    for option in ("warmup_epochs", "diagonal_epochs"):
        if not _is_integer(configs[option]) or configs[option] < 0:
            raise ValueError(f"{option} must be a non-negative integer")
    gw_config.resolve(configs)
    if not _is_integer(configs["steps"]) or configs["steps"] <= 0:
        raise ValueError("gw_steps must be a positive integer")
    if not 0 < float(configs["step_size"]) < float("inf"):
        raise ValueError("gw_step_size must be positive")
    transport_gradient = str(configs.get("transport_gradient", "structural")).lower()
    if transport_gradient not in {"structural", "pointwise"}:
        raise ValueError("transport_gradient must be structural or pointwise")

    if "alignment_diagnostics" in configs:
        alignment_diagnostics = configs["alignment_diagnostics"]
        if not isinstance(alignment_diagnostics, dict):
            raise ValueError("alignment_diagnostics must be a mapping")
        unknown_alignment_fields = sorted(
            set(alignment_diagnostics).difference(ALIGNMENT_DIAGNOSTIC_FIELDS)
        )
        if unknown_alignment_fields:
            raise ValueError(
                "Unknown alignment_diagnostics field(s): {}".format(
                    ", ".join(unknown_alignment_fields)
                )
            )
        if "enabled" in alignment_diagnostics and not isinstance(
            alignment_diagnostics["enabled"], bool
        ):
            raise ValueError("alignment_diagnostics.enabled must be boolean")
        if "output_subdir" in alignment_diagnostics:
            output_subdir = alignment_diagnostics["output_subdir"]
            if not isinstance(output_subdir, str) or not output_subdir:
                raise ValueError("alignment_diagnostics.output_subdir must be a non-empty string")
            if Path(output_subdir).is_absolute() or ".." in Path(output_subdir).parts:
                raise ValueError("alignment_diagnostics.output_subdir must stay inside output_dir")
        if "softmax_temperatures" in alignment_diagnostics:
            temperatures = alignment_diagnostics["softmax_temperatures"]
            if not isinstance(temperatures, list) or not temperatures:
                raise ValueError(
                    "alignment_diagnostics.softmax_temperatures must be a non-empty list"
                )
            if any(float(value) <= 0.0 for value in temperatures):
                raise ValueError("alignment_diagnostics.softmax_temperatures must be positive")


def finalize_ema_dropout(args):
    """Resolve the EMA dropout setting and its deprecated compatibility alias."""
    ema_value = args.ema_dropout
    legacy_value = args.target_drop_rate
    if (
        ema_value is not None
        and legacy_value is not None
        and float(ema_value) != float(legacy_value)
    ):
        raise ValueError("ema_dropout and deprecated target_drop_rate cannot disagree")
    if ema_value is None:
        ema_value = legacy_value if legacy_value is not None else args.drop_rate
    ema_value = float(ema_value)
    if not 0.0 <= ema_value < 1.0:
        raise ValueError("ema_dropout must be in [0, 1)")
    args.ema_dropout = ema_value
    args.target_drop_rate = None


def resolve_config_path(config_file):
    """Resolve either a repository-relative path or a config basename."""
    requested = Path(config_file)
    candidates = [requested]
    if not requested.is_absolute():
        candidates.append(Path("config") / requested)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Configuration file not found; checked: {}".format(
            ", ".join(str(candidate) for candidate in candidates)
        )
    )


def load_config_file(config_path, *, overrides=None):
    """Load and validate a REBUILD YAML configuration."""
    with open(config_path, encoding="utf-8") as config_stream:
        configs = yaml.safe_load(config_stream) or {}
    if not isinstance(configs, dict):
        raise ValueError("YAML configuration must be a mapping")
    configs = _normalize_keys(configs)
    if overrides:
        overrides = _normalize_keys(overrides)
        if "num_runs" in overrides:
            configs.pop("train_time", None)
        if "diagonal_epochs" in overrides:
            configs.pop("start_rectify_epoch", None)
        if "ema_dropout" in overrides:
            configs.pop("target_drop_rate", None)
        if "target_drop_rate" in overrides:
            configs.pop("ema_dropout", None)
        configs.update(overrides)
    removed_fields = sorted(set(configs).intersection({"c_ratio"}))
    if removed_fields:
        fields = ", ".join(removed_fields)
        raise ValueError(
            "Removed configuration field(s): {}. Use m_ratio for noisy correspondence.".format(
                fields
            )
        )
    unknown_fields = sorted(set(configs).difference(SUPPORTED_CONFIG_FIELDS))
    if unknown_fields:
        raise ValueError("Unknown configuration field(s): {}".format(", ".join(unknown_fields)))
    if "train_time" in configs:
        if "num_runs" in configs:
            raise ValueError("train_time and num_runs cannot both be set")
        configs["num_runs"] = configs.pop("train_time")
    standard_markers = {"algorithm", "view_indices", "solver", "steps", "step_size"}
    if standard_markers.intersection(configs):
        _apply_training_defaults(configs)
        _validate_standard_config(configs)
        if configs.get("diagonal_epochs") is not None:
            if (
                "start_rectify_epoch" in configs
                and configs["start_rectify_epoch"] != configs["diagonal_epochs"]
            ):
                raise ValueError("diagonal_epochs and start_rectify_epoch cannot disagree")
            configs.setdefault("start_rectify_epoch", configs["diagonal_epochs"])
    return configs


def finalize_run_count(args):
    """Apply the stable default after YAML and CLI values have been merged."""
    if args.num_runs is None:
        args.num_runs = TRAINING_DEFAULTS["num_runs"]
    if args.num_runs <= 0:
        raise ValueError("num_runs must be positive")


def export_settings(args):
    """Use the public YAML schema for logs and reproducible per-seed snapshots."""
    settings = gw_config.compact(vars(args))
    settings = {k: v for k, v in settings.items() if k in SUPPORTED_CONFIG_FIELDS and v is not None}
    if gw_config.uses_gw(args):
        for key, default in _BASELINE_DEFAULTS.items():
            if settings.get(key) == default:
                del settings[key]
        if settings.get("embed_dim") in (0, args.encoder_dim[0][-1]):
            settings.pop("embed_dim", None)
    if "diagonal_epochs" in settings:
        settings.pop("start_rectify_epoch", None)
    for key, internal in _GW_KEYS.items():
        if internal in settings:
            settings[key] = settings.pop(internal)
    return settings


def parse_training_args(argv=None):
    """Apply explicit CLI values after the YAML and before dependent defaults."""
    supplied = vars(get_args_parser(defaults=False).parse_args(argv))
    args = get_args_parser().parse_args([])
    path = supplied.pop("config_file", None)
    args.validate_config = supplied.pop("validate_config", False)
    if path is not None:
        resolved = resolve_config_path(path)
        settings = load_config_file(resolved, overrides=supplied)
        vars(args).update(settings)
        args.config_file = path
        args.config_path = str(resolved)
    else:
        vars(args).update(_normalize_keys(supplied))
        if "diagonal_epochs" in supplied:
            args.start_rectify_epoch = supplied["diagonal_epochs"]
    finalize_ema_dropout(args)
    finalize_run_count(args)
    return args
