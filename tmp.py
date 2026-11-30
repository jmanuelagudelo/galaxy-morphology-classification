"""Compare labeled images from parts 1-3 and visualize validation samples."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent
CATALOG_FILE = PROJECT_DIR / "data/gz_decals_volunteers_5.parquet"
OLD_TRAIN_FILE = PROJECT_DIR / "data/processed/train.csv"
IMAGE_DIRS = (
    PROJECT_DIR / "data/gz_decals_dr5_png_part1",
    PROJECT_DIR / "data/gz_decals_dr5_png_part2",
    PROJECT_DIR / "data/gz_decals_dr5_png_part3",
)

ID_COLUMN = "iauname"
VOTES_COLUMN = "has-spiral-arms_total-votes"
YES_COLUMN = "has-spiral-arms_yes_fraction"
NO_COLUMN = "has-spiral-arms_no_fraction"
CLASS_NAMES = {0: "spiral_arms_no", 1: "spiral_arms_yes"}
CONSENSUS_THRESHOLD = 0.7
VALIDATION_FILE = PROJECT_DIR / "data/processed/validation.csv"
SAMPLE_OUTPUT_FILE = PROJECT_DIR / "data/sample_images/validation_sample.png"
SAMPLES_PER_CLASS = 4
RANDOM_SEED = 42


def load_old_training_data() -> pd.DataFrame:
    """Read and normalize the historical training split."""
    required = {"label", VOTES_COLUMN, "consensus_fraction"}
    old = pd.read_csv(OLD_TRAIN_FILE)
    missing = required - set(old.columns)
    if missing:
        raise ValueError(
            f"{OLD_TRAIN_FILE.name} no contiene las columnas requeridas: "
            f"{sorted(missing)}"
        )

    old["label"] = old["label"].astype(int)
    old["class_name"] = old["label"].map(CLASS_NAMES)
    old[VOTES_COLUMN] = pd.to_numeric(old[VOTES_COLUMN], errors="coerce")
    old["consensus_fraction"] = pd.to_numeric(
        old["consensus_fraction"], errors="coerce"
    )
    return old


def load_new_labeled_data() -> tuple[
    pd.DataFrame, dict[str, int], int, int, int, int
]:
    """Join PNGs from all three parts to the Parquet and apply the project labels."""
    if not CATALOG_FILE.is_file():
        raise FileNotFoundError(f"No se encontró el Parquet: {CATALOG_FILE}")
    missing_dirs = [folder for folder in IMAGE_DIRS if not folder.is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            "No se encontraron estas carpetas:\n"
            + "\n".join(f"- {folder}" for folder in missing_dirs)
        )

    catalog = pd.read_parquet(
        CATALOG_FILE, columns=[ID_COLUMN, VOTES_COLUMN, YES_COLUMN, NO_COLUMN]
    )
    catalog_rows = len(catalog)
    catalog[ID_COLUMN] = catalog[ID_COLUMN].astype("string").str.strip()
    catalog = catalog.dropna(subset=[ID_COLUMN])
    duplicated_catalog_ids = int(catalog[ID_COLUMN].duplicated(keep=False).sum())
    if duplicated_catalog_ids:
        examples = (
            catalog.loc[catalog[ID_COLUMN].duplicated(keep=False), ID_COLUMN]
            .drop_duplicates()
            .head(5)
            .tolist()
        )
        raise ValueError(
            f"El Parquet tiene {duplicated_catalog_ids:,} filas con iauname "
            f"duplicado. Ejemplos: {examples}"
        )

    image_paths: dict[str, str] = {}
    image_parts: dict[str, str] = {}
    png_counts: dict[str, int] = {}
    duplicate_png_ids: set[str] = set()
    for folder in IMAGE_DIRS:
        count = 0
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            count += 1
            image_id = path.stem.strip()
            if image_id in image_paths:
                duplicate_png_ids.add(image_id)
            else:
                image_paths[image_id] = str(path)
                image_parts[image_id] = folder.name
        png_counts[folder.name] = count

    catalog["image_path"] = catalog[ID_COLUMN].map(image_paths)
    matched = catalog.dropna(subset=["image_path"]).copy()
    matched[VOTES_COLUMN] = pd.to_numeric(matched[VOTES_COLUMN], errors="coerce")
    matched[YES_COLUMN] = pd.to_numeric(matched[YES_COLUMN], errors="coerce")
    matched[NO_COLUMN] = pd.to_numeric(matched[NO_COLUMN], errors="coerce")

    yes_label = matched[YES_COLUMN] >= CONSENSUS_THRESHOLD
    no_label = matched[NO_COLUMN] >= CONSENSUS_THRESHOLD
    keep = (matched[VOTES_COLUMN].fillna(0) > 0) & (yes_label | no_label)
    labeled = matched.loc[keep].copy()
    labeled["label"] = yes_label.loc[keep].astype("int8")
    labeled["class_name"] = labeled["label"].map(CLASS_NAMES)
    labeled["image_part"] = labeled[ID_COLUMN].map(image_parts)
    labeled["consensus_fraction"] = labeled[YES_COLUMN].where(
        labeled["label"] == 1, labeled[NO_COLUMN]
    )
    return (
        labeled,
        png_counts,
        catalog_rows,
        len(matched),
        len(image_paths),
        len(duplicate_png_ids),
    )


def summarize(dataset: pd.DataFrame, name: str) -> pd.DataFrame:
    """Print class counts, proportions, vote counts, and consensus strength."""
    total = len(dataset)
    rows = []
    for label, class_name in CLASS_NAMES.items():
        group = dataset.loc[dataset["label"] == label]
        rows.append(
            {
                "Clase": class_name,
                "Galaxias": len(group),
                "Porcentaje_dataset": 100 * len(group) / total if total else 0,
                "Votos_media": group[VOTES_COLUMN].mean(),
                "Votos_mediana": group[VOTES_COLUMN].median(),
                "Consenso_medio": group["consensus_fraction"].mean(),
            }
        )

    result = pd.DataFrame(rows).set_index("Clase")
    print(f"\n{name}")
    print(f"Total de galaxias etiquetadas: {total:,}")
    print(result.to_string(float_format=lambda value: f"{value:.3f}"))
    return result


def print_comparison(old: pd.DataFrame, new: pd.DataFrame, title: str) -> None:
    """Print absolute and proportional changes by class against old train.csv."""
    old_counts = old["class_name"].value_counts()
    new_counts = new["class_name"].value_counts()
    old_total = len(old)
    new_total = len(new)
    rows = []
    for class_name in CLASS_NAMES.values():
        old_count = int(old_counts.get(class_name, 0))
        new_count = int(new_counts.get(class_name, 0))
        old_share = 100 * old_count / old_total if old_total else 0
        new_share = 100 * new_count / new_total if new_total else 0
        rows.append(
            {
                "Clase": class_name,
                "Conteo_referencia": old_count,
                "Datos_partes_1_2_3": new_count,
                "Cambio_galaxias": new_count - old_count,
                "Cambio_porcentual": (
                    100 * (new_count - old_count) / old_count if old_count else float("nan")
                ),
                "Proporcion_referencia_pct": old_share,
                "Proporcion_nueva_pct": new_share,
                "Cambio_proporcion_pp": new_share - old_share,
            }
        )

    comparison = pd.DataFrame(rows).set_index("Clase")
    print(f"\n{title}")
    print(f"Conjunto de referencia: {old_total:,} galaxias")
    print(f"Pool etiquetado de partes 1, 2 y 3: {new_total:,} galaxias")
    print(comparison.to_string(float_format=lambda value: f"{value:.2f}"))


def create_validation_sample() -> None:
    """Save a reproducible grid with examples from both validation classes."""
    if not VALIDATION_FILE.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {VALIDATION_FILE}")

    validation = pd.read_csv(VALIDATION_FILE)
    required = {"class_name", "image_path", ID_COLUMN, "consensus_fraction"}
    missing = required - set(validation.columns)
    if missing:
        raise ValueError(
            f"{VALIDATION_FILE.name} no contiene las columnas requeridas: "
            f"{sorted(missing)}"
        )

    class_order = ["spiral_arms_no", "spiral_arms_yes"]
    samples = []
    for class_name in class_order:
        class_rows = validation.loc[validation["class_name"] == class_name]
        if len(class_rows) < SAMPLES_PER_CLASS:
            raise ValueError(f"No hay suficientes ejemplos de {class_name}.")
        samples.append(
            class_rows.sample(SAMPLES_PER_CLASS, random_state=RANDOM_SEED)
        )

    fig, axes = plt.subplots(
        2, SAMPLES_PER_CLASS, figsize=(16, 8), constrained_layout=True
    )
    fig.suptitle(
        "Muestras de validación: brazos espirales observados (sí/no)",
        fontsize=15,
    )

    for row, (class_name, class_sample) in enumerate(zip(class_order, samples)):
        axes[row, 0].set_ylabel(
            "No observados" if class_name == "spiral_arms_no" else "Observados",
            fontsize=12,
        )
        for column, (_, galaxy) in enumerate(class_sample.iterrows()):
            image_path = Path(galaxy["image_path"])
            if not image_path.is_absolute():
                image_path = PROJECT_DIR / image_path
            with Image.open(image_path) as image:
                axes[row, column].imshow(image.convert("RGB"))
            axes[row, column].set_xlabel(
                f"{galaxy[ID_COLUMN]} | consenso: "
                f"{float(galaxy['consensus_fraction']):.2f}"
            )
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    SAMPLE_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAMPLE_OUTPUT_FILE, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nImagen de validación guardada en: {SAMPLE_OUTPUT_FILE}")
    print(f"Muestra: {SAMPLES_PER_CLASS} galaxias por clase")


def main() -> None:
    old = load_old_training_data()
    (
        new,
        png_counts,
        catalog_rows,
        matched_count,
        unique_png_count,
        duplicate_png_count,
    ) = load_new_labeled_data()

    print("Cruce de imágenes con el Parquet")
    print(f"Filas del Parquet: {catalog_rows:,}")
    for folder, count in png_counts.items():
        print(f"PNG en {folder}: {count:,}")
    print(f"Identificadores PNG únicos: {unique_png_count:,}")
    print(f"Coincidencias imagen-Parquet: {matched_count:,}")
    print(f"PNG sin identificador en el Parquet: {unique_png_count - matched_count:,}")
    print(f"Coincidencias sin etiqueta de consenso: {matched_count - len(new):,}")
    print(f"Identificadores PNG repetidos entre carpetas: {duplicate_png_count:,}")
    print(
        "La etiqueta usa el mismo criterio del proyecto: más de 0 votos y "
        f"consenso ≥{CONSENSUS_THRESHOLD:.1f}."
    )

    old_summary = summarize(old, "Conjunto histórico: data/processed/train.csv")
    old_full_pool = new.loc[
        new["image_part"].isin(
            {"gz_decals_dr5_png_part1", "gz_decals_dr5_png_part2"}
        )
    ]
    part3_only = new.loc[new["image_part"] == "gz_decals_dr5_png_part3"]
    old_pool_summary = summarize(
        old_full_pool, "Pool etiquetado anterior: partes 1 y 2 completas"
    )
    new_summary = summarize(new, "Nuevo pool etiquetado: partes 1, 2 y 3")
    summarize(part3_only, "Aporte etiquetado de la parte 3")
    print_comparison(
        old,
        new,
        "Cambio respecto al train.csv histórico (train era solo una partición)",
    )
    print_comparison(
        old_full_pool,
        new,
        "Cambio al agregar part3 respecto al pool completo de partes 1 y 2",
    )

    print("\nProporción de clases (porcentaje del conjunto)")
    share_table = pd.DataFrame(
        {
            "Train_historico_pct": old_summary["Porcentaje_dataset"],
            "Pool_partes_1_2_pct": old_pool_summary["Porcentaje_dataset"],
            "Partes_1_2_3_pct": new_summary["Porcentaje_dataset"],
        }
    )
    share_table["Cambio_vs_train_pp"] = (
        share_table["Partes_1_2_3_pct"] - share_table["Train_historico_pct"]
    )
    share_table["Cambio_vs_pool_1_2_pp"] = (
        share_table["Partes_1_2_3_pct"] - share_table["Pool_partes_1_2_pct"]
    )
    print(share_table.to_string(float_format=lambda value: f"{value:.2f}"))
    create_validation_sample()


if __name__ == "__main__":
    main()
