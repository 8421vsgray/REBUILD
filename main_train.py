"""Train and evaluate STRIDE across independent random seeds."""

import copy
import datetime
import os
from pathlib import Path
import time
import uuid
import warnings

import numpy as np
import torch
import yaml

import utils
from configuration import (
    MAX_BATCH_SIZE,
    export_settings,
    parse_training_args,
    # Import paths retained for external experiment scripts.
    _validate_standard_config,
    finalize_ema_dropout,
    finalize_run_count,
    get_args_parser,
    load_config_file,
    resolve_config_path,
)
from dataset_loader import load_dataset
from engine_train import train_one_epoch
from model import STRIDEModel
from pseudolabel._config import uses_gw
from solver import build_projector

warnings.filterwarnings("ignore")


def resolve_batch_sizes(args, n_train, n_test):
    """Cap the requested batch sizes at the available sample counts."""
    if n_train <= 0 or n_test <= 0:
        raise ValueError("training and evaluation datasets must be non-empty")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.batch_size > MAX_BATCH_SIZE:
        raise ValueError(
            "Training batch_size must be <= {} for the transport solver".format(MAX_BATCH_SIZE)
        )

    eval_batch_size = args.eval_batch_size
    if eval_batch_size is None:
        eval_batch_size = args.batch_size
    if eval_batch_size <= 0:
        raise ValueError("eval_batch_size must be positive")
    if eval_batch_size > MAX_BATCH_SIZE:
        raise ValueError(
            "Evaluation batch size must be <= {} for the transport solver".format(MAX_BATCH_SIZE)
        )

    return min(args.batch_size, n_train), min(eval_batch_size, n_test)


def build_data_loaders(dataset_train, dataset_test, args):
    """Build independent random-sampler loaders for training and evaluation."""
    train_batch_size, eval_batch_size = resolve_batch_sizes(
        args, len(dataset_train), len(dataset_test)
    )
    args.batch_size = train_batch_size
    args.eval_batch_size = eval_batch_size

    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    sampler_test = torch.utils.data.RandomSampler(dataset_test)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=train_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        sampler=sampler_test,
        batch_size=eval_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
    )
    return data_loader_train, data_loader_test


def build_run_output_dir(experiment_dir, run_id, seed):
    """Return a unique per-run directory and reject accidental reuse."""
    seed_label = "seed_none" if seed is None else "seed_{}".format(seed)
    run_dir = Path(experiment_dir) / run_id / seed_label
    if run_dir.exists():
        raise FileExistsError("Run output already exists; choose a new run_id: {}".format(run_dir))
    return run_dir


def write_config_snapshot(args):
    """Persist the effective configuration without silently overwriting it."""
    snapshot_path = Path(args.output_dir) / "config_effective.yaml"
    snapshot = yaml.safe_dump(export_settings(args), sort_keys=True, default_flow_style=None)
    if snapshot_path.exists():
        existing = snapshot_path.read_text(encoding="utf-8")
        if existing != snapshot:
            raise FileExistsError("Existing config snapshot differs: {}".format(snapshot_path))
        return
    snapshot_path.write_text(snapshot, encoding="utf-8")


def build_experiment_folder_name(args):
    return "_".join(
        [
            args.dataset,
            "temperature",
            str(args.temperature),
            "mismatch_ratio",
            str(args.m_ratio),
            "epochs",
            str(args.epochs),
        ]
    )


def train_one_seed(args, state_logger):
    utils.fix_random_seeds(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dataset_train, dataset_test = load_dataset(args)
    args.n_sample = len(dataset_train)
    args.n_sample_test = len(dataset_test)

    data_loader_train, data_loader_test = build_data_loaders(dataset_train, dataset_test, args)

    model = STRIDEModel(
        n_views=args.n_views,
        layer_dims=args.encoder_dim,
        temperature=args.temperature,
        n_classes=args.n_classes,
        drop_rate=args.drop_rate,
        ema_dropout=args.ema_dropout,
        beta=args.beta,
        reg=args.reg,
        rho=args.rho,
    )

    model = model.to(device)
    projector = build_projector(args.solver) if uses_gw(args) else None
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99)
    )
    scheduler = utils.Ratioschedule(
        args.warmup_epochs, args.epochs, args.lr, args.min_lr, schedule_type="exp", gamma=0.98
    )
    info_buffer = utils.InfoBuffer(args)

    if args.train_id == 0:
        print("Project directory: {}".format(os.path.dirname(os.path.realpath(__file__))))
        state_logger.write("Train batch size: {}".format(args.batch_size))
        state_logger.write("Eval batch size: {}".format(args.eval_batch_size))
        state_logger.write(
            "Start time: {}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        )
        state_logger.write(
            yaml.safe_dump(export_settings(args), sort_keys=True, default_flow_style=None).rstrip()
        )
    state_logger.write(f"Run {args.train_id + 1}/{args.num_runs}  seed={args.seed}")

    epoch_results = dict()
    for epoch in range(args.start_epoch, args.epochs):
        args.print_this_epoch = (epoch + 1) % args.print_freq == 0 or epoch + 1 == args.epochs
        train_state = train_one_epoch(
            model,
            data_loader_train,
            data_loader_test,
            optimizer,
            device,
            info_buffer,
            epoch,
            scheduler,
            args,
            projector,
        )
        if train_state is not None:
            epoch_results[epoch] = train_state
        if args.print_this_epoch:
            clustering_metrics = train_state["k-means"]
            state_logger.write(f"Epoch {epoch}")
            state_logger.write(
                "K-means  : ACC_k = {:.4f} NMI_k = {:.4f} ARI_k = {:.4f} F_k = {:.4f} CAR = {:.4f}".format(
                    clustering_metrics["acc"],
                    clustering_metrics["nmi"],
                    clustering_metrics["ari"],
                    clustering_metrics["f"],
                    clustering_metrics["car"],
                )
            )

    if args.save_ckpt:
        torch.save(model, os.path.join(args.output_dir, f"checkpoint_{args.epochs}"))

    return epoch_results


train_one_time = train_one_seed


def main(args):
    start_time = time.time()
    metric_template = {"k-means": {"nmi": [], "ari": [], "f": [], "acc": [], "car": []}}
    result_dict = dict()

    batch_scale = args.batch_size / 256
    if args.lr is None:
        args.lr = args.blr * batch_scale
    if args.min_lr is None:
        args.min_lr = args.min_blr * batch_scale
    experiment_dir = Path(args.output_dir)
    run_id = "run_{}_{}".format(
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        uuid.uuid4().hex[:8],
    )
    run_root = experiment_dir / run_id
    if run_root.exists():
        raise FileExistsError("Run root already exists; refusing to overwrite: {}".format(run_root))
    run_root.mkdir(parents=False)
    snapshot_args = copy.copy(args)
    snapshot_args.output_dir = str(run_root)
    write_config_snapshot(snapshot_args)
    summary_logger = utils.FileLogger(str(run_root / "log_summary.txt"))
    summary_logger.write("Experiment run id: {}".format(run_id))
    summary_logger.write("Independent runs: {}".format(args.num_runs))

    for run_index in range(args.num_runs):
        run_args = copy.deepcopy(args)
        run_args.train_id = run_index
        run_args.seed = None if args.seed is None else args.seed + run_index
        run_args.run_id = run_id
        run_args.output_dir = str(build_run_output_dir(experiment_dir, run_id, run_args.seed))
        run_args.visual_dir = os.path.join(run_args.output_dir, "visualize")
        Path(run_args.output_dir).mkdir(parents=True, exist_ok=False)
        Path(run_args.visual_dir).mkdir(parents=True, exist_ok=False)
        write_config_snapshot(run_args)
        run_logger = utils.FileLogger(os.path.join(run_args.output_dir, "log_train.txt"))
        epoch_results = train_one_seed(run_args, run_logger)
        for epoch, train_state in epoch_results.items():
            result_dict.setdefault(epoch, copy.deepcopy(metric_template))
            for method, metrics in train_state.items():
                for name, value in metrics.items():
                    result_dict[epoch][method][name].append(value)

    for epoch_metrics in result_dict.values():
        for metrics in epoch_metrics.values():
            for name, values in metrics.items():
                percentages = np.asarray(values) * 100
                metrics[name] = [percentages.mean(), percentages.std()]

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))

    for epoch, epoch_metrics in result_dict.items():
        clustering_metrics = epoch_metrics["k-means"]
        summary_logger.write(f"Epoch {epoch}")
        summary_logger.write(
            "K-means mean (std)  ACC = {:.2f}({:.2f}) NMI = {:.2f}({:.2f}) ARI = {:.2f}({:.2f}) CAR = {:.2f}({:.2f})".format(
                *clustering_metrics["acc"],
                *clustering_metrics["nmi"],
                *clustering_metrics["ari"],
                *clustering_metrics["car"],
            )
        )
    summary_logger.write("Total training time: {}".format(total_time_str))


if __name__ == "__main__":
    args = parse_training_args()

    if args.validate_config:
        print(yaml.safe_dump(export_settings(args), sort_keys=True, default_flow_style=None))
        raise SystemExit(0)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    folder_name = build_experiment_folder_name(args)

    args.output_dir = os.path.join(args.output_dir, args.dataset, folder_name)
    args.visual_dir = os.path.join(args.output_dir, "visualize")
    print(f"Output directory: {args.output_dir}")
    args.embed_dim = args.encoder_dim[0][-1]
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.visual_dir).mkdir(parents=True, exist_ok=True)
    main(args)
