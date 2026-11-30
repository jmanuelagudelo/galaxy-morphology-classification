"""Count PNG images in parts 1 and 2 that have no ID in the GZD-5 Parquet.

This script only reads the catalog and image files. It does not move, delete,
or modify any data.
"""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
CATALOG_FILE = PROJECT_DIR / "data/gz_decals_volunteers_5.parquet"
IMAGE_DIRS = (
    PROJECT_DIR / "data/gz_decals_dr5_png_part1",
    PROJECT_DIR / "data/gz_decals_dr5_png_part2",
)
ID_COLUMN = "iauname"


def main() -> None:
    if not CATALOG_FILE.is_file():
        raise FileNotFoundError(f"No se encontró el catálogo: {CATALOG_FILE}")

    missing_dirs = [folder for folder in IMAGE_DIRS if not folder.is_dir()]
    if missing_dirs:
        paths = "\n".join(f"  - {folder}" for folder in missing_dirs)
        raise FileNotFoundError(
            "No se encontraron estas carpetas de imágenes:\n" + paths
        )

    catalog = pd.read_parquet(CATALOG_FILE, columns=[ID_COLUMN])
    catalog_ids = set(
        catalog[ID_COLUMN]
        .dropna()
        .astype("string")
        .str.strip()
    )

    total_unmatched = 0
    total_bytes = 0
    print(f"Catálogo: {CATALOG_FILE.relative_to(PROJECT_DIR)}")
    print(f"Identificadores únicos en el catálogo: {len(catalog_ids):,}\n")

    for folder in IMAGE_DIRS:
        unmatched_count = 0
        unmatched_bytes = 0

        # Match the catalog's iauname to the PNG filename without its suffix.
        for image_path in folder.rglob("*"):
            if not image_path.is_file() or image_path.suffix.lower() != ".png":
                continue

            if image_path.stem.strip() not in catalog_ids:
                unmatched_count += 1
                unmatched_bytes += image_path.stat().st_size

        total_unmatched += unmatched_count
        total_bytes += unmatched_bytes
        size_gb = unmatched_bytes / 1_000_000_000
        print(f"{folder.name}:")
        print(f"  PNG sin registro en el Parquet: {unmatched_count:,}")
        print(f"  Tamaño de esos archivos: {size_gb:.3f} GB ({unmatched_bytes:,} bytes)")

    total_gb = total_bytes / 1_000_000_000
    print("\nTotal partes 1 y 2:")
    print(f"  PNG sin registro en el Parquet: {total_unmatched:,}")
    print(f"  Tamaño de esos archivos: {total_gb:.3f} GB ({total_bytes:,} bytes)")


if __name__ == "__main__":
    main()
