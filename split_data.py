"""Create reproducible train, validation, and test partitions."""

import argparse
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
MANIFEST_DEFAULT = Path("data/processed/gzd5_part1_part2_labeled_manifest.csv")
OUTPUT_DIR_DEFAULT = Path("data/processed")
PREVIOUS_PART3_HOLDOUT_DEFAULT = Path(
    "data/processed/final_test_part3/part3_holdout.csv"
)
SEED = 42
LABEL = "label"
ID = "iauname"
PART_PATTERN = re.compile(r"gz_decals_dr5_png_part([123])")
CLASS_NAMES = {0: "brazos_no (0)", 1: "brazos_si (1)"}


def project_path(path: Path) -> Path:
    """Resolve a relative file path from the project directory."""
    return path if path.is_absolute() else PROJECT_DIR / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Crea particiones reproducibles para entrenar CNN de galaxias."
    )
    parser.add_argument("--manifest-file", type=Path, default=MANIFEST_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument(
        "--test-source-part",
        type=int,
        choices=(3,),
        default=None,
        help=(
            "Reserva el test solo de part3 y excluye los IDs del test previo."
        ),
    )
    parser.add_argument(
        "--previous-part3-holdout",
        type=Path,
        default=PREVIOUS_PART3_HOLDOUT_DEFAULT,
        help="IDs del test anterior de part3; se excluyen del nuevo test.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.20,
        help="Fracción del pool elegible de la parte de test que se reserva.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Fracción del manifiesto completo que se asigna a validación.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.70,
        help="Fracción de train para el modo histórico sin test de una parte concreta.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def infer_image_part(row: pd.Series) -> str:
    """Return the image part from the explicit column or image path."""
    value = row.get("image_part")
    if pd.notna(value):
        match = PART_PATTERN.search(str(value))
        if match:
            return f"part{match.group(1)}"
    match = PART_PATTERN.search(str(row["image_path"]))
    return f"part{match.group(1)}" if match else "unknown"


def load_manifest(manifest_file: Path) -> pd.DataFrame:
    """Load the labeled table and validate its identifiers, labels, and images."""
    if not manifest_file.is_file():
        raise FileNotFoundError(f"No se encontró el manifiesto: {manifest_file}")
    data = pd.read_csv(manifest_file)
    required = {ID, LABEL, "image_path"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"{manifest_file.name} no contiene las columnas requeridas: "
            f"{sorted(missing_columns)}"
        )
    if data[[ID, LABEL, "image_path"]].isna().any().any():
        raise ValueError("El manifiesto contiene identificadores, etiquetas o rutas vacías.")
    data[ID] = data[ID].astype(str).str.strip()
    if data[ID].duplicated().any():
        examples = data.loc[data[ID].duplicated(keep=False), ID].drop_duplicates().head(5)
        raise ValueError(f"El manifiesto tiene {ID} duplicados: {examples.tolist()}")

    labels = pd.to_numeric(data[LABEL], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("La columna 'label' debe contener solo 0 y 1, sin vacíos.")
    data[LABEL] = labels.astype("int8")
    data["image_part"] = data.apply(infer_image_part, axis=1)

    def image_exists(value: str) -> bool:
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_DIR / path
        return path.is_file()

    missing_images = ~data["image_path"].map(image_exists)
    if missing_images.any():
        examples = data.loc[missing_images, "image_path"].head(5).tolist()
        raise FileNotFoundError(
            f"Hay {int(missing_images.sum()):,} rutas inexistentes. Ejemplos: {examples}"
        )
    if set(data[LABEL].unique()) != {0, 1}:
        raise ValueError("El manifiesto debe contener ejemplos etiquetados de ambas clases.")
    return data


def old_holdout_ids(holdout_file: Path) -> set[str]:
    """Read IDs from the part 3 sample previously used to compare v1 and v2."""
    if not holdout_file.is_file():
        raise FileNotFoundError(
            f"No se encontró el test previo de part3: {holdout_file}. "
            "Pásalo con --previous-part3-holdout."
        )
    holdout = pd.read_csv(holdout_file)
    if ID not in holdout:
        raise ValueError(f"{holdout_file.name} debe contener la columna {ID}.")
    return set(holdout[ID].dropna().astype(str).str.strip())


def make_part3_test(
    data: pd.DataFrame,
    previous_holdout_file: Path,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Reserve a fresh stratified test from part 3 and split the remainder."""
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction debe estar entre 0 y 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("--validation-fraction debe estar entre 0 y 1.")

    previous_ids = old_holdout_ids(previous_holdout_file)
    part3 = data.loc[data["image_part"] == "part3"]
    part3_ids = set(part3[ID])
    missing_old_ids = previous_ids - part3_ids
    if missing_old_ids:
        raise ValueError(
            "El manifiesto no contiene todos los IDs del test previo de part3. "
            f"Faltan {len(missing_old_ids):,}; ejemplos: {sorted(missing_old_ids)[:5]}"
        )

    eligible_test_pool = part3.loc[~part3[ID].isin(previous_ids)]
    if eligible_test_pool.empty:
        raise ValueError("No quedan filas elegibles en part3 para reservar un test nuevo.")
    if set(eligible_test_pool[LABEL].unique()) != {0, 1} or (
        eligible_test_pool[LABEL].value_counts().min() < 2
    ):
        raise ValueError("Part3 no tiene suficientes ejemplos de ambas clases para el test.")

    _, test = train_test_split(
        eligible_test_pool,
        test_size=test_fraction,
        random_state=seed,
        stratify=eligible_test_pool[LABEL],
    )
    remaining = data.loc[~data[ID].isin(test[ID])]
    overall_test_fraction = len(test) / len(data)
    if validation_fraction >= 1 - overall_test_fraction:
        raise ValueError(
            "La fracción de validación debe ser menor que la fracción restante "
            "después de reservar test."
        )
    validation_fraction_of_remaining = validation_fraction / (1 - overall_test_fraction)
    train, validation = train_test_split(
        remaining,
        test_size=validation_fraction_of_remaining,
        random_state=seed,
        stratify=remaining[LABEL],
    )
    return train, validation, test, len(eligible_test_pool)


def make_historical_split(
    data: pd.DataFrame,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep the original stratified train/validation/test split behavior."""
    test_fraction = 1 - train_fraction - validation_fraction
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError(
            "Las fracciones de train y validation deben ser positivas y sumar menos de 1."
        )
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Las fracciones deben dejar una porción para test.")

    train_validation, test = train_test_split(
        data,
        test_size=test_fraction,
        random_state=seed,
        stratify=data[LABEL],
    )
    validation_fraction_of_remaining = validation_fraction / (
        train_fraction + validation_fraction
    )
    train, validation = train_test_split(
        train_validation,
        test_size=validation_fraction_of_remaining,
        random_state=seed,
        stratify=train_validation[LABEL],
    )
    return train, validation, test


def summarize_partitions(
    data: pd.DataFrame,
    partitions: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Print and save class counts and split sizes."""
    summary = pd.DataFrame(
        {
            name: partition[LABEL].value_counts().reindex([0, 1], fill_value=0)
            for name, partition in partitions.items()
        }
    ).astype(int)
    summary.index = [CLASS_NAMES[label] for label in summary.index]
    summary["total"] = summary.sum(axis=1)
    print(f"Total de galaxias etiquetadas: {len(data):,}")
    print("\nEjemplos por clase y partición:")
    print(summary.to_string())
    print("\nTamaño de las particiones:")
    for name, partition in partitions.items():
        print(f"{name}: {len(partition):,} ({len(partition) / len(data):.1%})")
    print(f"\nResumen guardado en: {output_dir / 'partition_summary.csv'}")


def main() -> None:
    args = parse_args()
    manifest_file = project_path(args.manifest_file)
    output_dir = project_path(args.output_dir)
    data = load_manifest(manifest_file)

    if args.test_source_part == 3:
        train, validation, test, eligible_test_count = make_part3_test(
            data,
            project_path(args.previous_part3_holdout),
            args.test_fraction,
            args.validation_fraction,
            args.seed,
        )
        print(
            "Pool elegible para el nuevo test de part3 (excluye el test previo): "
            f"{eligible_test_count:,}"
        )
        old_ids = old_holdout_ids(project_path(args.previous_part3_holdout))
        if old_ids.intersection(test[ID]):
            raise RuntimeError("El nuevo test se cruza con el test anterior de part3.")
        print("El nuevo test solo usa imágenes de part3 y no se cruza con el anterior.")
    elif args.test_source_part is not None:
        raise ValueError(
            "La reserva por parte de origen está configurada para part3; "
            "usa --test-source-part 3."
        )
    else:
        train, validation, test = make_historical_split(
            data, args.train_fraction, args.validation_fraction, args.seed
        )

    partitions = {
        "train": train.sort_values(ID).reset_index(drop=True),
        "validation": validation.sort_values(ID).reset_index(drop=True),
        "test": test.sort_values(ID).reset_index(drop=True),
    }
    identifiers = {name: set(partition[ID]) for name, partition in partitions.items()}
    if identifiers["train"] & identifiers["validation"]:
        raise RuntimeError("Train y validation comparten identificadores.")
    if identifiers["train"] & identifiers["test"]:
        raise RuntimeError("Train y test comparten identificadores.")
    if identifiers["validation"] & identifiers["test"]:
        raise RuntimeError("Validation y test comparten identificadores.")

    output_files = [
        output_dir / "train.csv",
        output_dir / "validation.csv",
        output_dir / "test.csv",
        output_dir / "partition_summary.csv",
    ]
    existing_files = [path for path in output_files if path.exists()]
    if existing_files:
        raise FileExistsError(
            "Para evitar sobrescribir datos, ya existen estos archivos:\n"
            + "\n".join(f"- {path}" for path in existing_files)
            + "\nElige una nueva ruta con --output-dir."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, partition in partitions.items():
        partition.to_csv(output_dir / f"{name}.csv", index=False)
    summary = pd.DataFrame(
        {
            name: partition[LABEL].value_counts().reindex([0, 1], fill_value=0)
            for name, partition in partitions.items()
        }
    ).astype(int)
    summary.index = [CLASS_NAMES[label] for label in summary.index]
    summary["total"] = summary.sum(axis=1)
    summary.to_csv(output_dir / "partition_summary.csv", index_label="clase")

    print(f"Manifiesto de entrada: {manifest_file}")
    print(f"Semilla aleatoria: {args.seed}")
    summarize_partitions(data, partitions, output_dir)
    print(f"Archivos de train/validation/test: {output_dir}")


if __name__ == "__main__":
    main()
