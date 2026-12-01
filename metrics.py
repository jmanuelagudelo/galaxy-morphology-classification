"""Evaluate saved CNN checkpoints or compare models on a shared split."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from train_cnn import (
    BATCH_SIZE,
    GalaxyCNN as GalaxyCNNV1,
    GalaxyDataset as GalaxyDatasetV1,
    HISTORY_FILE,
    IMAGE_SIZE,
    MODEL_FILE,
)
from train_cnn_v2 import (
    BATCH_SIZE as BATCH_SIZE_V2,
    GalaxyCNN as GalaxyCNNV2,
    GalaxyDataset as GalaxyDatasetV2,
    HISTORY_FILE as HISTORY_FILE_V2,
    IMAGE_SIZE as IMAGE_SIZE_V2,
    MODEL_FILE as MODEL_FILE_V2,
)


DATA_DIR = Path("data/processed")
TEST_FILE = DATA_DIR / "test.csv"
OUTPUT_DIR = DATA_DIR / "models"
CONFUSION_MATRIX_FILE = OUTPUT_DIR / "confusion_matrix_test.png"
HISTORY_PLOT_FILE = OUTPUT_DIR / "training_history.png"
PREDICTIONS_FILE = OUTPUT_DIR / "test_predictions.csv"
REPORT_FILE = OUTPUT_DIR / "test_classification_report.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
COMPARISON_OUTPUT_DIR = OUTPUT_DIR / "model_comparison_validation"


def parse_args():
    """Read optional settings for evaluating one model or comparing models."""
    parser = argparse.ArgumentParser(description="Evalúa y compara CNN de galaxias.")
    parser.add_argument(
        "--compare", action="store_true",
        help="Compara el baseline y el modelo v2 sobre la misma partición.",
    )
    parser.add_argument(
        "--split", choices=("validation", "test"), default=None,
        help="Partición de evaluación; por defecto validation al comparar y test en modo individual.",
    )
    parser.add_argument(
        "--test-file", type=Path, default=TEST_FILE,
        help="CSV de test. Permite evaluar una partición reservada distinta de data/processed/test.csv.",
    )
    parser.add_argument(
        "--model", choices=("baseline", "v2"), default="baseline",
        help="Modelo para evaluación individual; v2 también carga checkpoints v2.1.",
    )
    parser.add_argument(
        "--model-name", default=None,
        help="Nombre que se registra en los resultados de la evaluación individual.",
    )
    parser.add_argument("--baseline-model", type=Path, default=MODEL_FILE)
    parser.add_argument("--baseline-history", type=Path, default=HISTORY_FILE)
    parser.add_argument("--v2-model", type=Path, default=MODEL_FILE_V2)
    parser.add_argument("--v2-history", type=Path, default=HISTORY_FILE_V2)
    parser.add_argument(
        "--v2-name", default="v2",
        help="Nombre que se registra para el segundo modelo en una comparación (por ejemplo, v2_1).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=COMPARISON_OUTPUT_DIR,
        help="Carpeta raíz para los artefactos de evaluación.",
    )
    return parser.parse_args()


def load_split_data(split_file, split_name):
    """Read a data split and validate the fields needed for inference."""
    if not split_file.is_file():
        raise FileNotFoundError(f"No se encontró el conjunto {split_name}: {split_file}")
    test = pd.read_csv(split_file)
    required = {"image_path", "label"}
    if not required.issubset(test.columns):
        raise ValueError(f"{split_file.name} debe incluir las columnas: {sorted(required)}")
    if test[list(required)].isna().any().any():
        raise ValueError(f"{split_file.name} contiene rutas o etiquetas vacías.")
    labels = set(test["label"].astype(int).unique())
    if not labels or min(labels) < 0:
        raise ValueError(f"Las etiquetas de {split_file.name} deben ser enteros no negativos.")
    missing = ~test["image_path"].map(lambda path: Path(path).is_file())
    if missing.any():
        raise FileNotFoundError(
            f"{split_file.name} contiene {int(missing.sum()):,} imágenes inexistentes."
        )
    return test


def load_model(model_file, device):
    """Restore a checkpoint using its recorded architecture identifier."""
    if not model_file.is_file():
        raise FileNotFoundError(f"No se encontró el modelo guardado: {model_file}")
    checkpoint = torch.load(model_file, map_location=device, weights_only=True)
    architecture = checkpoint.get("architecture", "cnn_baseline")
    if architecture == "cnn_4blocks_bn_v2":
        model_class = GalaxyCNNV2
        dataset_class = GalaxyDatasetV2
        expected_image_size = IMAGE_SIZE_V2
        batch_size = BATCH_SIZE_V2
    elif architecture == "cnn_baseline":
        model_class = GalaxyCNNV1
        dataset_class = GalaxyDatasetV1
        expected_image_size = IMAGE_SIZE
        batch_size = BATCH_SIZE
    else:
        raise ValueError(f"Arquitectura de checkpoint no reconocida: {architecture}")
    if checkpoint.get("image_size") != expected_image_size:
        raise ValueError(
            f"El modelo espera imágenes de {checkpoint.get('image_size')} px, "
            f"pero su Dataset está configurado para {expected_image_size} px."
        )
    model = model_class(checkpoint["number_of_classes"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    class_names = {
        int(label): name for label, name in checkpoint["class_names"].items()
    }
    return model, class_names, dataset_class, batch_size, architecture


def predict(model, data, device, dataset_class, batch_size):
    """Run inference once over the selected images."""
    loader = DataLoader(
        dataset_class(data),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    predictions = []
    with torch.inference_mode():
        for images, _ in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return predictions


def save_confusion_matrix(y_true, y_pred, class_names, output_file, split_name):
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    names = [class_names.get(label, str(label)) for label in labels]
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Número de galaxias")
    ax.set(
        xticks=labels,
        yticks=labels,
        xticklabels=names,
        yticklabels=names,
        xlabel="Etiqueta predicha",
        ylabel="Etiqueta real",
        title=(
            "Matriz de confusión — conjunto de prueba"
            if split_name == "test"
            else "Matriz de confusión — conjunto de validación"
        ),
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def plot_history(history_path, output_file):
    if not history_path.is_file():
        raise FileNotFoundError(f"No se encontró el historial: {history_path}")
    history = pd.read_csv(history_path)
    required = {"epoch", "train_loss", "validation_loss", "train_accuracy",
                "validation_accuracy", "train_macro_f1", "validation_macro_f1"}
    if not required.issubset(history.columns):
        raise ValueError(f"El historial no contiene las columnas: {sorted(required)}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train")
    axes[0].plot(
        history["epoch"], history["validation_loss"], marker="o", label="Validación"
    )
    axes[0].set(title="Pérdida por época", xlabel="Época", ylabel="Pérdida")
    axes[0].legend()
    for column, label in (("train_accuracy", "Exactitud train"),
                          ("validation_accuracy", "Exactitud validación"),
                          ("train_macro_f1", "F1 macro train"),
                          ("validation_macro_f1", "F1 macro validación")):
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
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def evaluate_model(name, model_file, history_file, data, split_name, device, output_dir):
    """Evaluate one checkpoint and save its metrics and plots separately."""
    model, class_names, dataset_class, batch_size, architecture = load_model(
        model_file, device
    )
    y_true = data["label"].astype(int).tolist()
    y_pred = predict(model, data, device, dataset_class, batch_size)
    labels = list(range(len(class_names)))
    target_names = [class_names.get(label, str(label)) for label in labels]
    output_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    report_path = output_dir / "classification_report.csv"
    pd.DataFrame(report).transpose().to_csv(report_path)
    predictions = data.copy()
    predictions["prediction"] = y_pred
    predictions["prediction_class"] = predictions["prediction"].map(class_names)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    confusion_path = output_dir / "confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, class_names, confusion_path, split_name)
    plot_history(history_file, output_dir / "training_history.png")

    result = {
        "model": name,
        "architecture": architecture,
        "split": split_name,
        "examples": len(data),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "model_file": str(model_file),
        "history_file": str(history_file),
        "confusion_matrix": str(confusion_path),
        "classification_report": str(report_path),
    }
    return result


def compare_models(args, split_name, device):
    """Evaluate both architectures on one identical split and save a summary."""
    split_file = VALIDATION_FILE if split_name == "validation" else args.test_file
    data = load_split_data(split_file, split_name)
    models = (
        ("baseline", args.baseline_model, args.baseline_history),
        (args.v2_name, args.v2_model, args.v2_history),
    )
    results = []
    for name, model_file, history_file in models:
        result_dir = args.output_dir / split_name / name
        result = evaluate_model(
            name, model_file, history_file, data, split_name, device, result_dir
        )
        results.append(result)
        print(
            f"{name}: exactitud={result['accuracy']:.3f} | "
            f"exactitud balanceada={result['balanced_accuracy']:.3f} | "
            f"F1 macro={result['macro_f1']:.3f}"
        )

    summary_file = args.output_dir / split_name / "comparison_summary.csv"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(summary_file, index=False)
    print(f"Resumen comparativo: {summary_file}")
    print(f"Artefactos por modelo: {args.output_dir / split_name}")


def evaluate_single_model(args, split_name, device):
    """Evaluate one selected checkpoint and save its artifacts and summary."""
    if args.model == "baseline":
        model_file, history_file = args.baseline_model, args.baseline_history
    else:
        model_file, history_file = args.v2_model, args.v2_history

    split_file = VALIDATION_FILE if split_name == "validation" else args.test_file
    data = load_split_data(split_file, split_name)
    name = args.model_name or args.model
    result_dir = args.output_dir / split_name / name
    result = evaluate_model(
        name, model_file, history_file, data, split_name, device, result_dir
    )
    summary_file = result_dir / "evaluation_summary.csv"
    pd.DataFrame([result]).to_csv(summary_file, index=False)
    print(
        f"{name}: exactitud={result['accuracy']:.3f} | "
        f"exactitud balanceada={result['balanced_accuracy']:.3f} | "
        f"F1 macro={result['macro_f1']:.3f}"
    )
    print(f"Resumen de evaluación: {summary_file}")
    print(f"Artefactos: {result_dir}")


def evaluate_baseline_test(device):
    """Keep the original default behavior: evaluate the baseline on test.csv."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test = load_split_data(TEST_FILE, "test")
    model, class_names, dataset_class, batch_size, _ = load_model(MODEL_FILE, device)
    y_true = test["label"].astype(int).tolist()
    y_pred = predict(model, test, device, dataset_class, batch_size)
    labels = list(range(len(class_names)))
    target_names = [class_names.get(label, str(label)) for label in labels]

    print(f"Dispositivo: {device} | ejemplos test: {len(test):,}")
    print(f"Exactitud: {accuracy_score(y_true, y_pred):.3f}")
    print(f"Exactitud balanceada: {balanced_accuracy_score(y_true, y_pred):.3f}")
    print(f"F1 macro: {f1_score(y_true, y_pred, average='macro'):.3f}")
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names,
        output_dict=True, zero_division=0,
    )
    print("\nReporte por clase:")
    print(classification_report(
        y_true, y_pred, labels=labels, target_names=target_names, zero_division=0
    ))
    pd.DataFrame(report).transpose().to_csv(REPORT_FILE)
    results = test.copy()
    results["prediction"] = y_pred
    results["prediction_class"] = results["prediction"].map(class_names)
    results.to_csv(PREDICTIONS_FILE, index=False)
    save_confusion_matrix(y_true, y_pred, class_names, CONFUSION_MATRIX_FILE, "test")
    plot_history(HISTORY_FILE, HISTORY_PLOT_FILE)
    print(f"Matriz de confusión: {CONFUSION_MATRIX_FILE}")
    print(f"Gráfica del historial: {HISTORY_PLOT_FILE}")
    print(f"Predicciones: {PREDICTIONS_FILE}")
    print(f"Reporte por clase: {REPORT_FILE}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.compare:
        split_name = args.split or "validation"
        compare_models(args, split_name, device)
    elif (
        args.model == "baseline"
        and args.split is None
        and args.test_file == TEST_FILE
        and args.model_name is None
    ):
        # Preserve the original default output paths for the historical baseline test.
        evaluate_baseline_test(device)
    else:
        split_name = args.split or "test"
        evaluate_single_model(args, split_name, device)


if __name__ == "__main__":
    main()
