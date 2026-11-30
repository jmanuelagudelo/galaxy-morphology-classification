"""Run controlled CNN experiments and compare validation metrics only.

The reserved test.csv is intentionally never opened by this pipeline.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
BASE_TRAIN = DATA_DIR / "train.csv"
BASE_VALIDATION = DATA_DIR / "validation.csv"
BASE_MODEL = DATA_DIR / "models" / "spiral_arms_cnn.pt"
BASE_HISTORY = DATA_DIR / "models" / "training_history.csv"
VOTES_COLUMN = "has-spiral-arms_total-votes"
BASELINE = {
    "image_size": 128,
    "batch_size": 32,
    "max_epochs": 10,
    "patience": 3,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "min_votes": 1,
    "consensus_threshold": 0.7,
    "seed": 42,
    "num_workers": 2,
    "device": "cpu",
}

# Each run changes one setting from the reference configuration. The larger
# image run is last because it is expected to take the longest on CPU.
EXPERIMENTS = [
    #{"name": "learning_rate_0p0003", "learning_rate": 0.0003},
    #{"name": "weight_decay_0p0001", "weight_decay": 0.0001},
    {"name": "minimum_votes_5", "min_votes": 5},
    #{"name": "image_size_224", "image_size": 224},
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ejecuta experimentos CNN controlados con límite total de tiempo."
    )
    parser.add_argument(
        "--max-hours", type=float, default=8.0,
        help="Tiempo máximo total de entrenamiento (predeterminado: 8 horas).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/processed/experiments"),
        help="Carpeta donde se guardan los resultados.",
    )
    args = parser.parse_args()
    if args.max_hours <= 0:
        parser.error("--max-hours debe ser mayor que cero.")
    return args


def write_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n")


def require_baseline_files():
    required = [BASE_TRAIN, BASE_VALIDATION, BASE_MODEL, BASE_HISTORY]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Faltan archivos de la línea base; primero prepara las particiones "
            "y entrena train_cnn.py:\n- " + "\n- ".join(missing)
        )


def load_history_metrics(history_path):
    history = pd.read_csv(history_path)
    needed = {
        "epoch", "train_accuracy", "train_macro_f1", "validation_loss",
        "validation_accuracy", "validation_balanced_accuracy", "validation_macro_f1",
    }
    if history.empty or not needed.issubset(history.columns):
        raise ValueError(f"Historial inválido o incompleto: {history_path}")
    best = history.loc[history["validation_loss"].idxmin()]
    return {
        "best_epoch": int(best["epoch"]),
        "validation_loss": float(best["validation_loss"]),
        "validation_accuracy": float(best["validation_accuracy"]),
        "validation_balanced_accuracy": float(best["validation_balanced_accuracy"]),
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "train_accuracy": float(best["train_accuracy"]),
        "train_macro_f1": float(best["train_macro_f1"]),
        "epochs_completed": int(history["epoch"].max()),
    }


def plot_history(history_path, output_path):
    history = pd.read_csv(history_path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train")
    axes[0].plot(
        history["epoch"], history["validation_loss"], marker="o", label="Validación"
    )
    axes[0].set(title="Pérdida por época", xlabel="Época", ylabel="Pérdida")
    axes[0].legend()
    for column, label in (
        ("train_accuracy", "Exactitud train"),
        ("validation_accuracy", "Exactitud validación"),
        ("train_macro_f1", "F1 macro train"),
        ("validation_macro_f1", "F1 macro validación"),
    ):
        axes[1].plot(history["epoch"], history[column], marker="o", label=label)
    axes[1].set(
        title="Exactitud y F1 macro por época",
        xlabel="Época",
        ylabel="Puntuación",
        ylim=(0, 1),
    )
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(history["epoch"])
        ax.grid(alpha=0.25)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def summary_row(name, status, config, run_dir, metrics=None, seconds=0.0):
    try:
        display_dir = str(run_dir.relative_to(PROJECT_DIR))
    except ValueError:
        display_dir = str(run_dir)
    row = {
        "experiment": name,
        "status": status,
        "image_size": config["image_size"],
        "learning_rate": config["learning_rate"],
        "weight_decay": config["weight_decay"],
        "min_votes": config["min_votes"],
        "seconds": round(seconds, 1),
        "run_dir": display_dir,
    }
    if metrics:
        row.update(metrics)
    return row


def save_summary(rows, output_path):
    pd.DataFrame(rows).to_csv(output_path, index=False)


def create_baseline_reference(root, rows):
    run_dir = root / "baseline_reference"
    run_dir.mkdir(parents=True)
    shutil.copy2(BASE_TRAIN, run_dir / "train.csv")
    shutil.copy2(BASE_VALIDATION, run_dir / "validation.csv")
    shutil.copy2(BASE_MODEL, run_dir / "model.pt")
    shutil.copy2(BASE_HISTORY, run_dir / "training_history.csv")
    config = {
        **BASELINE,
        "name": "baseline_reference",
        "source": "Entrenamiento inicial ya realizado; no se vuelve a entrenar.",
        "metrics_selection": "Época con menor pérdida de validación.",
    }
    write_json(run_dir / "config.json", config)
    plot_history(run_dir / "training_history.csv", run_dir / "training_history.png")
    metrics = load_history_metrics(run_dir / "training_history.csv")
    rows.append(
        summary_row("baseline_reference", "reference", BASELINE, run_dir, metrics)
    )


def prepare_partitions(run_dir, min_votes):
    train = pd.read_csv(BASE_TRAIN)
    validation = pd.read_csv(BASE_VALIDATION)
    if min_votes > 1:
        if VOTES_COLUMN not in train.columns:
            raise ValueError(f"train.csv no contiene {VOTES_COLUMN}.")
        # Keep one fixed validation population across all experiments so the
        # resulting metrics are directly comparable.
        train = train[train[VOTES_COLUMN] >= min_votes].copy()
    for name, table in (("train", train), ("validation", validation)):
        labels = set(table["label"].astype(int).unique())
        if labels != {0, 1}:
            raise ValueError(
                f"Con mínimo de {min_votes} votos, {name} no conserva ambas clases."
            )
        table.to_csv(run_dir / f"{name}.csv", index=False)
    return len(train), len(validation)


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def execute_experiment(root, experiment, deadline, rows, summary_path):
    name = experiment["name"]
    config = {**BASELINE, **{k: v for k, v in experiment.items() if k != "name"}}
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "logs").mkdir()
    try:
        train_count, validation_count = prepare_partitions(run_dir, config["min_votes"])
    except (ValueError, KeyError) as error:
        config.update({"status": "invalid_data", "error": str(error)})
        write_json(run_dir / "config.json", config)
        rows.append(summary_row(name, "invalid_data", config, run_dir))
        save_summary(rows, summary_path)
        print(f"{name}: datos insuficientes ({error})")
        return
    config.update(
        {
            "name": name,
            "train_examples": train_count,
            "validation_examples": validation_count,
            "comparison": "Una variable cambia respecto a baseline_reference.",
            "selection_metric": "Menor pérdida de validación; F1 macro y exactitud se reportan.",
            "test_used": False,
        }
    )
    write_json(run_dir / "config.json", config)

    remaining = deadline - time.monotonic()
    if remaining <= 5:
        config["status"] = "skipped_time_budget"
        write_json(run_dir / "config.json", config)
        rows.append(summary_row(name, "skipped_time_budget", config, run_dir))
        save_summary(rows, summary_path)
        return

    model_path = run_dir / "model.pt"
    history_path = run_dir / "training_history.csv"
    log_path = run_dir / "logs" / "train.log"
    command = [
        sys.executable, "-u", str(PROJECT_DIR / "train_cnn.py"),
        "--train-file", str(run_dir / "train.csv"),
        "--validation-file", str(run_dir / "validation.csv"),
        "--model-file", str(model_path),
        "--history-file", str(history_path),
        "--image-size", str(config["image_size"]),
        "--batch-size", str(config["batch_size"]),
        "--max-epochs", str(config["max_epochs"]),
        "--patience", str(config["patience"]),
        "--learning-rate", str(config["learning_rate"]),
        "--weight-decay", str(config["weight_decay"]),
        "--seed", str(config["seed"]),
        "--num-workers", str(config["num_workers"]),
        "--device", config["device"],
    ]
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    start = time.monotonic()
    status = "completed"
    return_code = None
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=max(1, deadline - time.monotonic()))
            if return_code != 0:
                status = "failed"
        except subprocess.TimeoutExpired:
            stop_process_group(process)
            status = "time_limit"
    seconds = time.monotonic() - start
    metrics = None
    if history_path.is_file():
        try:
            metrics = load_history_metrics(history_path)
            plot_history(history_path, run_dir / "training_history.png")
        except (ValueError, KeyError, pd.errors.EmptyDataError):
            status = "failed_incomplete_history"
    config.update(
        {
            "status": status,
            "return_code": return_code,
            "started_at": started_at,
            "duration_seconds": round(seconds, 1),
            "model_saved": model_path.is_file(),
            "history_saved": history_path.is_file(),
        }
    )
    write_json(run_dir / "config.json", config)
    rows.append(summary_row(name, status, config, run_dir, metrics, seconds))
    save_summary(rows, summary_path)
    print(f"{name}: {status} ({seconds / 60:.1f} min)")


def main():
    args = parse_args()
    require_baseline_files()
    root = args.output_dir
    if not root.is_absolute():
        root = PROJECT_DIR / root
    run_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    root = root / run_id
    root.mkdir(parents=True, exist_ok=False)
    summary_path = root / "experiments_summary.csv"
    rows = []
    deadline = time.monotonic() + args.max_hours * 60 * 60

    create_baseline_reference(root, rows)
    save_summary(rows, summary_path)
    write_json(
        root / "pipeline_config.json",
        {
            "max_hours": args.max_hours,
            "baseline": BASELINE,
            "experiments": EXPERIMENTS,
            "comparison_policy": "Validation only; test.csv is never read.",
        },
    )

    try:
        display_root = root.relative_to(PROJECT_DIR)
    except ValueError:
        display_root = root
    print(f"Resultados: {display_root}")
    print(f"Límite total: {args.max_hours:g} horas")
    for experiment in EXPERIMENTS:
        execute_experiment(root, experiment, deadline, rows, summary_path)
    print(f"Resumen comparativo: {summary_path}")
    print("Revisa validation_macro_f1 y métricas por época; test.csv no se usó.")


if __name__ == "__main__":
    main()
