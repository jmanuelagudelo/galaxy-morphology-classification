"""Join GZD-5 volunteer labels to the PNG images from parts 1 and 2."""

from pathlib import Path

import pandas as pd


# Input and output paths, relative to the project directory.
CATALOG = Path("data/gz_decals_volunteers_5.parquet")
IMAGE_DIRS = [
    Path("data/gz_decals_dr5_png_part1"),
    Path("data/gz_decals_dr5_png_part2"),
]
OUTPUT_DIR = Path("data/processed")
THRESHOLD = 0.7

# Read only the catalog fields needed to link images and create labels.
ID = "iauname"
VOTES = "has-spiral-arms_total-votes"
YES = "has-spiral-arms_yes_fraction"
NO = "has-spiral-arms_no_fraction"


def main():
    catalog = pd.read_parquet(CATALOG, columns=[ID, VOTES, YES, NO])
    catalog[ID] = catalog[ID].astype("string").str.strip()

    # Index every PNG by its filename (without .png); search subfolders too.
    image_paths = {}
    for folder in IMAGE_DIRS:
        for path in folder.rglob("*.png"):
            image_paths[path.stem] = str(path)

    # Keep only catalog records with an image, matching on iauname.
    catalog["image_path"] = catalog[ID].map(image_paths)
    matched = catalog.dropna(subset=["image_path"]).copy()

    # A confident "yes" is class 1; a confident "no" is class 0.
    yes_label = matched[YES] >= THRESHOLD
    no_label = matched[NO] >= THRESHOLD
    has_votes = matched[VOTES].fillna(0) > 0
    keep = has_votes & (yes_label | no_label)
    labeled = matched.loc[keep].copy()
    labeled["label"] = yes_label.loc[keep].astype("int8")
    labeled["class_name"] = labeled["label"].map(
        {1: "spiral_arms_yes", 0: "spiral_arms_no"}
    )
    labeled["consensus_fraction"] = labeled[YES].where(
        labeled["label"] == 1, labeled[NO]
    )

    # Save the model-ready manifest and two lists that help audit the join.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_columns = [ID, "image_path", "label", "class_name",
                        "consensus_fraction", VOTES, YES, NO]
    labeled[manifest_columns].to_csv(
        OUTPUT_DIR / "gzd5_part1_part2_labeled_manifest.csv", index=False
    )

    catalog_ids = set(catalog[ID].dropna())
    image_ids = set(image_paths)
    pd.Series(sorted(catalog_ids - image_ids), name=ID).to_csv(
        OUTPUT_DIR / "catalog_rows_without_png.csv", index=False
    )
    pd.Series(sorted(image_ids - catalog_ids), name=ID).to_csv(
        OUTPUT_DIR / "png_without_catalog_row.csv", index=False
    )

    print(f"Filas del catálogo: {len(catalog):,}")
    print(f"Imágenes PNG: {len(image_paths):,}")
    print(f"Coincidencias catálogo-imagen: {len(matched):,}")
    print(f"Casos etiquetados (umbral {THRESHOLD}): {len(labeled):,}")
    print("Ejemplos por clase:")
    print(labeled["class_name"].value_counts().to_string())
    print(f"Manifiesto y reportes guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
