"""Compare the frozen baseline and v2 CNNs on a held-out part 3 sample."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split

from metrics import load_model, predict, save_confusion_matrix
from train_cnn import MODEL_FILE as BASELINE_MODEL
from train_cnn_v2 import MODEL_FILE as V2_MODEL


PROJECT_DIR = Path(__file__).resolve().parent
CATALOG_FILE = PROJECT_DIR / "data/gz_decals_volunteers_5.parquet"
PART3_DIR = PROJECT_DIR / "data/gz_decals_dr5_png_part3"
PROCESSED_DIR = PROJECT_DIR / "data/processed"
OUTPUT_DIR = PROCESSED_DIR / "final_test_part3"
HOLDOUT_FILE = OUTPUT_DIR / "part3_holdout.csv"

ID_COLUMN = "iauname"
VOTES_COLUMN = "has-spiral-arms_total-votes"
YES_COLUMN = "has-spiral-arms_yes_fraction"
NO_COLUMN = "has-spiral-arms_no_fraction"
CONSENSUS_THRESHOLD = 0.7
TEST_FRACTION = 0.2
RANDOM_SEED = 42
CLASS_NAMES = {0: "spiral_arms_no", 1: "spiral_arms_yes"}


def project_path(path: Path) -> Path:
    """Resolve a command-line path relative to the project when needed."""
    return path if path.is_absolute() else PROJECT_DIR / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compara CNN v1 y v2 con un test reservado de la parte 3."
    )
    parser.add_argument("--baseline-model", type=Path, default=BASELINE_MODEL)
    parser.add_argument("--v2-model", type=Path, default=V2_MODEL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=TEST_FRACTION,
        help="Fracción de galaxias etiquetadas de part3 que se reserva la primera vez.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def load_part3_labeled_data() -> pd.DataFrame:
    """Join part 3 PNGs to the catalog and apply the project's label rule."""
    if not CATALOG_FILE.is_file():
        raise FileNotFoundError(f"No se encontró el Parquet: {CATALOG_FILE}")
    if not PART3_DIR.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta: {PART3_DIR}")

    image_paths = {}
    for path in PART3_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".png":
            image_id = path.stem.strip()
            if image_id in image_paths:
                raise ValueError(f"Identificador PNG duplicado en part3: {image_id}")
            image_paths[image_id] = str(path.resolve())

    if not image_paths:
        raise ValueError(f"No se encontraron PNG en {PART3_DIR}")

    catalog = pd.read_parquet(
        CATALOG_FILE,
        columns=[ID_COLUMN, VOTES_COLUMN, YES_COLUMN, NO_COLUMN],
    )
    catalog[ID_COLUMN] = catalog[ID_COLUMN].astype("string").str.strip()
    catalog = catalog.dropna(subset=[ID_COLUMN])
    if catalog[ID_COLUMN].duplicated().any():
        duplicated = (
            catalog.loc[catalog[ID_COLUMN].duplicated(keep=False), ID_COLUMN]
            .drop_duplicates()
            .head(5)
            .tolist()
        )
        raise ValueError(f"Hay iauname duplicados en el Parquet. Ejemplos: {duplicated}")

    images = pd.DataFrame(
        {ID_COLUMN: list(image_paths), "image_path": list(image_paths.values())}
    )
    matched = catalog.merge(images, on=ID_COLUMN, how="inner", validate="one_to_one")
    for column in (VOTES_COLUMN, YES_COLUMN, NO_COLUMN):
        matched[column] = pd.to_numeric(matched[column], errors="coerce")

    yes_label = matched[YES_COLUMN] >= CONSENSUS_THRESHOLD
    no_label = matched[NO_COLUMN] >= CONSENSUS_THRESHOLD
    has_label = (matched[VOTES_COLUMN].fillna(0) > 0) & (yes_label | no_label)
    labeled = matched.loc[has_label].copy()
    labeled["label"] = yes_label.loc[has_label].astype("int64")
    labeled["class_name"] = labeled["label"].map(CLASS_NAMES)
    labeled["consensus_fraction"] = labeled[YES_COLUMN].where(
        labeled["label"] == 1, labeled[NO_COLUMN]
    )
    return labeled


def split_identifiers(split_file: Path) -> set[str]:
    """Return identifiers from an existing project partition for leakage checks."""
    if not split_file.is_file():
        raise FileNotFoundError(f"No se encontró la partición {split_file}")
    split = pd.read_csv(split_file)
    if ID_COLUMN in split:
        values = split[ID_COLUMN].astype("string").str.strip()
    elif "image_path" in split:
        values = split["image_path"].map(lambda value: Path(value).stem)
    else:
        raise ValueError(
            f"{split_file.name} debe incluir '{ID_COLUMN}' o 'image_path'."
        )
    return set(values.dropna().astype(str))


def check_no_overlap(part3: pd.DataFrame) -> None:
    """Fail if part 3 contains any identifier from the historical partitions."""
    previous_ids = set()
    for name in ("train.csv", "validation.csv", "test.csv"):
        previous_ids.update(split_identifiers(PROCESSED_DIR / name))
    overlap = previous_ids.intersection(part3[ID_COLUMN].astype(str))
    if overlap:
        examples = sorted(overlap)[:5]
        raise ValueError(
            f"Se detectaron {len(overlap):,} identificadores de part3 en las "
            f"particiones históricas. Ejemplos: {examples}"
        )


def get_or_create_holdout(
    labeled: pd.DataFrame, output_dir: Path, test_fraction: float, seed: int
) -> pd.DataFrame:
    """Create the stratified holdout once, then reuse its saved identifiers."""
    holdout_file = output_dir / HOLDOUT_FILE.name
    if holdout_file.is_file():
        saved = pd.read_csv(holdout_file)
        if ID_COLUMN not in saved:
            raise ValueError(f"{holdout_file.name} no contiene {ID_COLUMN}.")
        available = labeled.set_index(ID_COLUMN, verify_integrity=True)
        selected_ids = saved[ID_COLUMN].astype(str).tolist()
        missing_ids = set(selected_ids) - set(available.index.astype(str))
        if missing_ids:
            raise ValueError(
                "El holdout guardado contiene identificadores que ya no están "
                f"etiquetados en part3: {sorted(missing_ids)[:5]}"
            )
        # Refresh paths and labels from the current catalog while preserving the split.
        holdout = available.loc[selected_ids].reset_index()
        if "label" in saved:
            saved_labels = dict(
                zip(saved[ID_COLUMN].astype(str), saved["label"].astype(int))
            )
            current_labels = dict(zip(holdout[ID_COLUMN].astype(str), holdout["label"]))
            if saved_labels != current_labels:
                raise ValueError("Las etiquetas del holdout guardado cambiaron.")
        print(f"Se reutiliza el test previamente reservado: {holdout_file}")
        return holdout

    counts = labeled["label"].value_counts()
    if set(counts.index.astype(int)) != set(CLASS_NAMES):
        raise ValueError("Part3 debe contener ejemplos etiquetados de ambas clases.")
    if counts.min() < 2:
        raise ValueError("No hay suficientes ejemplos de ambas clases para separar.")
    _, holdout = train_test_split(
        labeled,
        test_size=test_fraction,
        random_state=seed,
        stratify=labeled["label"],
    )
    holdout = holdout.sort_values(ID_COLUMN).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(holdout_file, index=False)
    print(
        f"Test de part3 reservado y guardado: {holdout_file} "
        f"({len(holdout):,} de {len(labeled):,} galaxias etiquetadas)."
    )
    return holdout


def evaluate_checkpoint(
    model_name: str,
    model_file: Path,
    holdout: pd.DataFrame,
    output_dir: Path,
    device: torch.device,
) -> tuple[dict, dict[int, str]]:
    """Predict on the shared holdout and save per-model comparison artifacts."""
    model, class_names, dataset_class, batch_size, architecture = load_model(
        model_file, device
    )
    if class_names != CLASS_NAMES:
        raise ValueError(
            f"Clases inesperadas en {model_file.name}: {class_names}; "
            f"se esperaban {CLASS_NAMES}."
        )

    y_true = holdout["label"].astype(int).tolist()
    y_pred = predict(model, holdout, device, dataset_class, batch_size)
    model_output = output_dir / model_name
    model_output.mkdir(parents=True, exist_ok=True)

    predictions = holdout.copy()
    predictions["prediction"] = y_pred
    predictions["prediction_class"] = predictions["prediction"].map(class_names)
    predictions.to_csv(model_output / "predictions.csv", index=False)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_NAMES),
        target_names=[CLASS_NAMES[label] for label in CLASS_NAMES],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        model_output / "classification_report.csv"
    )
    save_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        model_output / "confusion_matrix.png",
        "test",
    )

    summary = {
        "model": model_name,
        "architecture": architecture,
        "examples": len(holdout),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "f1_spiral_arms_no": report[CLASS_NAMES[0]]["f1-score"],
        "f1_spiral_arms_yes": report[CLASS_NAMES[1]]["f1-score"],
        "model_file": str(model_file),
    }
    return summary, class_names


def main() -> None:
    args = parse_args()
    if not 0 < args.test_fraction < 1:
        raise ValueError("--test-fraction debe estar entre 0 y 1.")

    baseline_model = project_path(args.baseline_model)
    v2_model = project_path(args.v2_model)
    output_dir = project_path(args.output_dir)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    labeled = load_part3_labeled_data()
    check_no_overlap(labeled)
    holdout = get_or_create_holdout(labeled, output_dir, args.test_fraction, args.seed)
    holdout_counts = holdout["class_name"].value_counts().reindex(CLASS_NAMES.values(), fill_value=0)

    print(f"Dispositivo: {device}")
    print("Imágenes etiquetadas en part3:", f"{len(labeled):,}")
    print("Ejemplos reservados por clase:")
    print(holdout_counts.to_string())

    results = []
    for model_name, model_file in (
        ("baseline_v1", baseline_model),
        ("cnn_v2", v2_model),
    ):
        result, _ = evaluate_checkpoint(
            model_name, model_file, holdout, output_dir, device
        )
        results.append(result)
        print(
            f"{model_name}: exactitud={result['accuracy']:.3f} | "
            f"exactitud balanceada={result['balanced_accuracy']:.3f} | "
            f"F1 macro={result['macro_f1']:.3f}"
        )

    summary = pd.DataFrame(results).sort_values(
        ["macro_f1", "balanced_accuracy"], ascending=False
    )
    summary_file = output_dir / "comparison_summary.csv"
    summary.to_csv(summary_file, index=False)
    winner = summary.iloc[0]["model"]
    print(f"Ganador por F1 macro (desempate: exactitud balanceada): {winner}")
    print(f"Resumen comparativo: {summary_file}")
    print(f"Matrices, reportes y predicciones: {output_dir}")
    print(
        "Este test queda reservado para la comparación. No uses sus métricas "
        "para ajustar hiperparámetros ni lo incluyas en el reentrenamiento."
    )


if __name__ == "__main__":
    main()
