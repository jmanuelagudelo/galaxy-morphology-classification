"""Join Galaxy Zoo DECaLS labels to selected PNG image parts."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
CATALOG_DEFAULT = Path("data/gz_decals_volunteers_5.parquet")
PART_DIRS = {
    1: Path("data/gz_decals_dr5_png_part1"),
    2: Path("data/gz_decals_dr5_png_part2"),
    3: Path("data/gz_decals_dr5_png_part3"),
}
OUTPUT_DIR = Path("data/processed")
THRESHOLD = 0.7

ID = "iauname"
VOTES = "has-spiral-arms_total-votes"
YES = "has-spiral-arms_yes_fraction"
NO = "has-spiral-arms_no_fraction"
CLASS_NAMES = {0: "spiral_arms_no", 1: "spiral_arms_yes"}


def project_path(path: Path) -> Path:
    """Resolve a relative file path from the project directory."""
    return path if path.is_absolute() else PROJECT_DIR / path


def default_manifest_name(parts: list[int]) -> Path:
    """Build an identifiable default manifest filename for the selected parts."""
    parts_label = "_".join(f"part{part}" for part in parts)
    return OUTPUT_DIR / f"gzd5_{parts_label}_labeled_manifest.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Une imágenes PNG seleccionadas con etiquetas del catálogo GZD-5."
    )
    parser.add_argument(
        "--parts",
        type=int,
        nargs="+",
        choices=sorted(PART_DIRS),
        default=[1, 2],
        help="Partes de imágenes que se incluirán. Por defecto: 1 y 2.",
    )
    parser.add_argument("--catalog", type=Path, default=CATALOG_DEFAULT)
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Ruta del manifiesto. Si se omite, se crea un nombre según las partes.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help="Consenso mínimo para asignar una etiqueta (por defecto 0.7).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parts = sorted(set(args.parts))
    if not 0.5 < args.threshold <= 1:
        raise ValueError("--threshold debe ser mayor que 0.5 y menor o igual que 1.")

    catalog_file = project_path(args.catalog)
    manifest_file = project_path(args.output_file or default_manifest_name(parts))
    if not catalog_file.is_file():
        raise FileNotFoundError(f"No se encontró el catálogo: {catalog_file}")

    selected_dirs = {part: project_path(PART_DIRS[part]) for part in parts}
    missing_dirs = [folder for folder in selected_dirs.values() if not folder.is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            "No se encontraron estas carpetas de imágenes:\n"
            + "\n".join(f"- {folder}" for folder in missing_dirs)
        )

    image_paths: dict[str, str] = {}
    image_parts: dict[str, str] = {}
    png_counts: dict[int, int] = {}
    for part, folder in selected_dirs.items():
        count = 0
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            count += 1
            image_id = path.stem.strip()
            if image_id in image_paths:
                raise ValueError(
                    f"El identificador PNG {image_id} aparece en más de una ruta: "
                    f"{image_paths[image_id]} y {path}"
                )
            image_paths[image_id] = path.resolve().as_posix()
            image_parts[image_id] = folder.name
        png_counts[part] = count

    if not image_paths:
        raise ValueError("No se encontraron imágenes PNG en las partes indicadas.")

    catalog = pd.read_parquet(catalog_file, columns=[ID, VOTES, YES, NO])
    catalog[ID] = catalog[ID].astype("string").str.strip()
    catalog = catalog.dropna(subset=[ID])
    duplicate_ids = catalog.loc[catalog[ID].duplicated(keep=False), ID].drop_duplicates()
    if not duplicate_ids.empty:
        raise ValueError(
            "El Parquet contiene iauname duplicados. Ejemplos: "
            f"{duplicate_ids.head(5).tolist()}"
        )

    for column in (VOTES, YES, NO):
        catalog[column] = pd.to_numeric(catalog[column], errors="coerce")
    catalog["image_path"] = catalog[ID].map(image_paths)
    catalog["image_part"] = catalog[ID].map(image_parts)
    matched = catalog.dropna(subset=["image_path"]).copy()

    yes_label = matched[YES] >= args.threshold
    no_label = matched[NO] >= args.threshold
    ambiguous = yes_label & no_label
    if ambiguous.any():
        raise ValueError(
            f"{int(ambiguous.sum()):,} registros superan el umbral en ambas clases."
        )
    has_label = (matched[VOTES].fillna(0) > 0) & (yes_label | no_label)
    labeled = matched.loc[has_label].copy()
    labeled["label"] = yes_label.loc[has_label].astype("int8")
    labeled["class_name"] = labeled["label"].map(CLASS_NAMES)
    labeled["consensus_fraction"] = labeled[YES].where(
        labeled["label"] == 1, labeled[NO]
    )

    parts_label = "_".join(f"part{part}" for part in parts)
    output_prefix = manifest_file.stem.removesuffix("_labeled_manifest")
    audit_files = [
        manifest_file.with_name(f"{output_prefix}_catalog_rows_without_png.csv"),
        manifest_file.with_name(f"{output_prefix}_png_without_catalog_row.csv"),
    ]
    existing_outputs = [
        path for path in [manifest_file, *audit_files] if path.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            "Para evitar sobrescribir resultados, ya existen estos archivos:\n"
            + "\n".join(f"- {path}" for path in existing_outputs)
            + "\nElige otra ruta con --output-file."
        )

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_columns = [
        ID,
        "image_path",
        "image_part",
        "label",
        "class_name",
        "consensus_fraction",
        VOTES,
        YES,
        NO,
    ]
    labeled[manifest_columns].sort_values(ID).to_csv(manifest_file, index=False)

    catalog_ids = set(catalog[ID].astype(str))
    image_ids = set(image_paths)
    pd.Series(sorted(catalog_ids - image_ids), name=ID).to_csv(
        audit_files[0], index=False
    )
    pd.Series(sorted(image_ids - catalog_ids), name=ID).to_csv(
        audit_files[1], index=False
    )

    print(f"Catálogo: {catalog_file}")
    print(f"Partes incluidas: {parts_label}")
    for part, count in png_counts.items():
        print(f"PNG en part{part}: {count:,}")
    print(f"Filas del catálogo: {len(catalog):,}")
    print(f"Coincidencias catálogo-imagen: {len(matched):,}")
    print(f"Imágenes sin registro en el catálogo: {len(image_ids - catalog_ids):,}")
    print(f"Coincidencias sin etiqueta válida: {len(matched) - len(labeled):,}")
    print(f"Galaxias etiquetadas: {len(labeled):,}")
    print("Ejemplos por clase:")
    print(labeled["class_name"].value_counts().to_string())
    print(f"Consenso mínimo: {args.threshold:.1f}")
    print(f"Manifiesto: {manifest_file}")
    print(f"Archivos de auditoría: {audit_files[0].parent}")


if __name__ == "__main__":
    main()
