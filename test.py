"""Create a visual sample of validation images from both label classes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


VALIDATION_FILE = Path("data/processed/validation.csv")
OUTPUT_FILE = Path("data/sample_images/validation_sample.png")
SAMPLES_PER_CLASS = 4
RANDOM_SEED = 42


def main():
    validation = pd.read_csv(VALIDATION_FILE)
    class_order = ["spiral_arms_no", "spiral_arms_yes"]
    samples = []

    # Select a repeatable random sample from each class.
    for class_name in class_order:
        class_rows = validation[validation["class_name"] == class_name]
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
            with Image.open(galaxy["image_path"]) as image:
                axes[row, column].imshow(image.convert("RGB"))
            axes[row, column].set_xlabel(
                f"{galaxy['iauname']} | consenso: "
                f"{galaxy['consensus_fraction']:.2f} | "
            )
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Imagen guardada en: {OUTPUT_FILE}")
    print(f"Muestra: {SAMPLES_PER_CLASS} galaxias por clase")


if __name__ == "__main__":
    main()
