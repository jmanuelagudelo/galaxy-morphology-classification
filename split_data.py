"""Create reproducible, stratified train/validation/test CSV partitions."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


MANIFEST = Path("data/processed/gzd5_part1_part2_labeled_manifest.csv")
OUTPUT_DIR = Path("data/processed")
SEED = 42
LABEL = "label"
ID = "iauname"


def main():
    # Load the prepared table; each row is one galaxy and its image path/label.
    data = pd.read_csv(MANIFEST)

    # Catch common data problems before making partitions.
    if data[ID].duplicated().any():
        raise ValueError(f"El manifiesto tiene valores {ID} duplicados.")
    if data[LABEL].isna().any() or not set(data[LABEL].unique()).issubset({0, 1}):
        raise ValueError("La columna 'label' debe contener solo 0 y 1, sin vacíos.")
    missing_images = ~data["image_path"].map(lambda path: Path(path).is_file())
    if missing_images.any():
        examples = data.loc[missing_images, "image_path"].head(5).tolist()
        raise FileNotFoundError(
            f"Hay {int(missing_images.sum()):,} rutas de imagen inexistentes. "
            f"Ejemplos: {examples}"
        )

    # First reserve 30% for validation and test; keep class proportions similar.
    train, remainder = train_test_split(
        data,
        test_size=0.30,
        random_state=SEED,
        stratify=data[LABEL],
    )

    # Split the remaining 30% equally, yielding 15% validation and 15% test.
    validation, test = train_test_split(
        remainder,
        test_size=0.50,
        random_state=SEED,
        stratify=remainder[LABEL],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    for name, partition in partitions.items():
        partition.sort_values(ID).to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    # Print a compact audit table so the split can be checked by eye.
    summary = pd.DataFrame(
        {
            name: partition[LABEL].value_counts().sort_index()
            for name, partition in partitions.items()
        }
    ).fillna(0).astype(int)
    class_names = {0: "brazos_no (0)", 1: "brazos_si (1)"}
    summary.index = [class_names.get(label, str(label)) for label in summary.index]
    summary["total"] = summary.sum(axis=1)
    print(f"Total de galaxias: {len(data):,}")
    print(f"Semilla aleatoria: {SEED}")
    print("\nEjemplos por clase y partición:")
    print(summary.to_string())
    print("\nTamaño de las particiones:")
    for name, partition in partitions.items():
        print(f"{name}: {len(partition):,} ({len(partition) / len(data):.1%})")
    print(f"\nArchivos guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
