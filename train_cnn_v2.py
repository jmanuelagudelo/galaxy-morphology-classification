"""Train a small CNN to classify visible spiral arms in galaxy PNG images.

The script trains on train.csv, uses validation.csv to select the best epoch,
and deliberately does not open test.csv. It is a transparent first baseline,
not the final multi-category model.
"""

from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


# Data and output locations, relative to the project directory.
DATA_DIR = Path("data/processed")
TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_DIR = DATA_DIR / "models"
MODEL_FILE = MODEL_DIR / "spiral_arms_cnn_v2.pt"
HISTORY_FILE = MODEL_DIR / "training_history_v2.csv"

# First-run settings. Smaller images make the initial experiment less expensive.
IMAGE_SIZE = 128
BATCH_SIZE = 32
MAX_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
RANDOM_SEED = 42
NUM_WORKERS = 2
VOTES_COLUMN = "has-spiral-arms_total-votes"


class GalaxyDataset(Dataset):
    """Load one PNG and its integer label each time an example is requested."""

    def __init__(self, table: pd.DataFrame):
        self.table = table.reset_index(drop=True)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]

        # CNN input: RGB image, resized, converted to floats in [0, 1].
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(image, dtype=np.float32) / 255.0

        # PyTorch expects image dimensions in channel, height, width order.
        image_tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        label_tensor = torch.tensor(int(row["label"]), dtype=torch.long)
        return image_tensor, label_tensor


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class GalaxyCNN(nn.Module):
    """A four-block CNN with batch normalization and a hidden classifier layer."""

    def __init__(self, number_of_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, number_of_classes),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


def set_random_seed():
    """Make initialization and data order repeatable as far as practical."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def load_partitions():
    """Read the saved split tables and check labels/image paths."""
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    for name, table in (("train", train), ("validation", validation)):
        if table[["image_path", "label"]].isna().any().any():
            raise ValueError(f"{name}.csv tiene rutas o etiquetas vacías.")
        missing = ~table["image_path"].map(lambda path: Path(path).is_file())
        if missing.any():
            raise FileNotFoundError(
                f"{name}.csv tiene {int(missing.sum()):,} imágenes inexistentes."
            )

    train_labels = set(train["label"].astype(int).unique())
    validation_labels = set(validation["label"].astype(int).unique())
    if train_labels != validation_labels:
        raise ValueError("Train y validation deben contener las mismas clases.")
    if sorted(train_labels) != list(range(len(train_labels))):
        raise ValueError("Las etiquetas deben ser enteros consecutivos desde 0.")
    return train, validation


def make_loader(table, shuffle, device):
    """Create a batch reader; images are opened as training needs them."""
    return DataLoader(
        GalaxyDataset(table),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )


def run_epoch(model, loader, loss_function, device, optimizer=None):
    """Run one training or validation pass and return loss and metrics."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    true_labels = []
    predictions = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        # Forward pass: the CNN produces one score (logit) per class.
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                # Backpropagation computes gradients; the optimizer updates weights.
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        true_labels.extend(labels.detach().cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(true_labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(true_labels, predictions, average="macro"),
    }


def parse_args():
    """Read optional settings so experiments can reuse this trainer."""
    parser = argparse.ArgumentParser(description="Entrena la CNN de galaxias.")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_FILE)
    parser.add_argument("--model-file", type=Path, default=MODEL_FILE)
    parser.add_argument("--history-file", type=Path, default=HISTORY_FILE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main():
    global TRAIN_FILE, VALIDATION_FILE, MODEL_FILE, HISTORY_FILE
    global IMAGE_SIZE, BATCH_SIZE, MAX_EPOCHS, EARLY_STOPPING_PATIENCE
    global LEARNING_RATE, WEIGHT_DECAY, RANDOM_SEED, NUM_WORKERS

    args = parse_args()
    TRAIN_FILE = args.train_file
    VALIDATION_FILE = args.validation_file
    MODEL_FILE = args.model_file
    HISTORY_FILE = args.history_file
    IMAGE_SIZE = args.image_size
    BATCH_SIZE = args.batch_size
    MAX_EPOCHS = args.max_epochs
    EARLY_STOPPING_PATIENCE = args.patience
    LEARNING_RATE = args.learning_rate
    WEIGHT_DECAY = args.weight_decay
    RANDOM_SEED = args.seed
    NUM_WORKERS = args.num_workers

    if min(IMAGE_SIZE, BATCH_SIZE, MAX_EPOCHS, EARLY_STOPPING_PATIENCE) <= 0:
        raise ValueError("Tamaño, lotes, épocas y paciencia deben ser positivos.")
    if LEARNING_RATE <= 0 or WEIGHT_DECAY < 0 or NUM_WORKERS < 0:
        raise ValueError("Tasa de aprendizaje, regularización o workers inválidos.")

    set_random_seed()
    train, validation = load_partitions()
    number_of_classes = train["label"].nunique()

    # Select the requested device, or use CUDA automatically when available.
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    print(f"Dispositivo: {device}")
    print(f"Tamaño de imagen: {IMAGE_SIZE} x {IMAGE_SIZE} RGB")
    print(f"Entrenamiento: {len(train):,} | validación: {len(validation):,}")
    print(f"Clases: {number_of_classes} | lotes de {BATCH_SIZE}")
    print(f"Tasa de aprendizaje: {LEARNING_RATE} | weight decay: {WEIGHT_DECAY}")
    print("Ejemplos por clase en entrenamiento:")
    print(train["class_name"].value_counts().to_string())
    print("\nVotos disponibles para la pregunta (entrenamiento):")
    print(train[VOTES_COLUMN].describe().round(1).to_string())

    train_loader = make_loader(train, shuffle=True, device=device)
    validation_loader = make_loader(validation, shuffle=False, device=device)
    model = GalaxyCNN(number_of_classes).to(device)

    # Inverse-frequency weights reduce the effect of the class imbalance.
    class_counts = train["label"].value_counts().sort_index()
    weights = len(train) / (number_of_classes * class_counts)
    class_weights = torch.tensor(weights.to_numpy(), dtype=torch.float32).to(device)
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = run_epoch(
            model, train_loader, loss_function, device, optimizer=optimizer
        )
        validation_metrics = run_epoch(
            model, validation_loader, loss_function, device
        )
        history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"validation_{key}": value
                   for key, value in validation_metrics.items()},
            }
        )

        print(
            f"Época {epoch:02}/{MAX_EPOCHS} | "
            f"loss train/val: {train_metrics['loss']:.4f}/"
            f"{validation_metrics['loss']:.4f} | "
            f"acc train/val: {train_metrics['accuracy']:.3f}/"
            f"{validation_metrics['accuracy']:.3f} | "
            f"F1 macro val: {validation_metrics['macro_f1']:.3f}"
        )

        # Keep the weights from the epoch that performed best on validation.
        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "number_of_classes": number_of_classes,
                    "image_size": IMAGE_SIZE,
                    "class_names": train.groupby("label")["class_name"]
                    .first()
                    .to_dict(),
                    "seed": RANDOM_SEED,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "architecture": "cnn_4blocks_bn_v2",
                },
                MODEL_FILE,
            )
            print("  Mejor modelo de validación guardado.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("Parada temprana: la pérdida de validación dejó de mejorar.")
            break

        # Save each completed epoch so a long experiment keeps its history
        # even if an external time limit stops the process.
        pd.DataFrame(history).to_csv(HISTORY_FILE, index=False)

    pd.DataFrame(history).to_csv(HISTORY_FILE, index=False)
    print(f"Historial de entrenamiento: {HISTORY_FILE}")
    print(f"Mejores pesos guardados en: {MODEL_FILE}")
    print("El conjunto test.csv no se utilizó; queda reservado para la evaluación final.")


if __name__ == "__main__":
    main()
