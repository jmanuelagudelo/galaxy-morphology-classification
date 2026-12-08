"""Visualize what a trained galaxy CNN has learned.

Three views, all computed from a saved checkpoint (baseline, v2 or v2.1):

* filters      - the weights of the first convolution (what the network
                 looks for in the raw pixels).
* feature-maps - the activations after every convolutional block for chosen
                 images (what each block "sees").
* gradcam      - a heat map of the image regions that pushed the decision
                 toward a class (where the network looks to decide).

Run it from the project root. It never trains or modifies anything; it only
reads the checkpoint and the CSV and writes PNG files.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNG files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from metrics import load_model


DEFAULT_MODEL = Path("data/processed/models/spiral_arms_cnn_v2_1.pt")
# Validation is the safer default for exploring: it keeps the reserved test
# sets untouched while you look for patterns or problems.
DEFAULT_CSV = Path("data/processed/v2_1/splits/validation.csv")
DEFAULT_OUTPUT = Path("data/processed/visualizations")
ERROR_POOL_SIZE = 400


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualiza filtros, mapas de características y Grad-CAM de la CNN."
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--mode",
        choices=("filters", "feature-maps", "gradcam", "all"),
        default="all",
    )
    parser.add_argument(
        "--ids", nargs="*", default=None,
        help="iauname de las galaxias a visualizar (si se omite, se eligen al azar).",
    )
    parser.add_argument(
        "--n-per-class", type=int, default=2,
        help="Galaxias por clase cuando no se pasan --ids.",
    )
    parser.add_argument(
        "--errors", action="store_true",
        help="Elige galaxias que el modelo clasifica mal, en vez de al azar.",
    )
    parser.add_argument(
        "--target", choices=("pred", "yes", "no"), default="pred",
        help="Clase para Grad-CAM: la predicha, o forzar 'yes'/'no'.",
    )
    parser.add_argument(
        "--channels", type=int, default=8,
        help="Canales que se muestran por bloque (los de mayor activación media).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def load_table(csv_file):
    if not csv_file.is_file():
        raise FileNotFoundError(f"No se encontró el CSV: {csv_file}")
    table = pd.read_csv(csv_file)
    missing = {"image_path", "label"} - set(table.columns)
    if missing:
        raise ValueError(f"{csv_file.name} no contiene las columnas {sorted(missing)}.")
    return table.reset_index(drop=True)


def predict_probabilities(model, dataset_class, table, device, batch_size=64):
    """Softmax probabilities for every row of a table, in order."""
    dataset = dataset_class(table)
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            batch = torch.stack(
                [dataset[i][0] for i in range(start, min(start + batch_size, len(dataset)))]
            )
            probabilities.append(model(batch.to(device)).softmax(dim=1).cpu())
    return torch.cat(probabilities).numpy()


def select_rows(args, table, model, dataset_class, device):
    """Pick the galaxies to visualize: explicit ids, errors, or random per class."""
    if args.ids:
        if "iauname" not in table.columns:
            raise ValueError("El CSV no tiene la columna iauname; no se pueden usar --ids.")
        wanted = [str(value).strip() for value in args.ids]
        found = table[table["iauname"].astype(str).str.strip().isin(wanted)]
        absent = set(wanted) - set(found["iauname"].astype(str).str.strip())
        if absent:
            print(f"Aviso: no están en el CSV: {sorted(absent)}")
        if found.empty:
            raise ValueError("Ninguno de los --ids está en el CSV.")
        return found.reset_index(drop=True)

    chosen = []
    for label in sorted(table["label"].astype(int).unique()):
        pool = table[table["label"].astype(int) == label]
        if args.errors:
            pool = pool.sample(min(len(pool), ERROR_POOL_SIZE), random_state=args.seed)
            pool = pool.reset_index(drop=True)
            predictions = predict_probabilities(model, dataset_class, pool, device).argmax(axis=1)
            pool = pool[predictions != label]
            if pool.empty:
                print(f"Aviso: sin errores de la clase {label} en la muestra de {ERROR_POOL_SIZE}.")
                continue
            chosen.append(pool.head(args.n_per_class))
        else:
            chosen.append(pool.sample(min(len(pool), args.n_per_class), random_state=args.seed))
    if not chosen:
        raise ValueError("No se pudo seleccionar ninguna galaxia.")
    return pd.concat(chosen).reset_index(drop=True)


def galaxy_name(row, index):
    return str(row["iauname"]) if "iauname" in row.index else f"fila_{index}"


def to_displayable(image_tensor):
    """Return the 128x128 image the network actually receives, as H x W x 3."""
    return image_tensor.permute(1, 2, 0).clamp(0, 1).numpy()


def relu_layers(model):
    """ReLU modules of the convolutional part: one per convolutional block."""
    return [module for module in model.features.modules() if isinstance(module, nn.ReLU)]


# ----------------------------- first-layer filters -----------------------------


def plot_filters(model, output_file):
    first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    weights = first_conv.weight.detach().cpu()  # (out, 3, k, k)
    count = weights.shape[0]
    columns = 8
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.4, rows * 1.5 + 0.8))
    axes = np.atleast_2d(axes)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= count:
            continue
        kernel = weights[index]
        kernel = (kernel - kernel.min()) / (kernel.max() - kernel.min() + 1e-8)
        axis.imshow(kernel.permute(1, 2, 0).numpy(), interpolation="nearest")
        axis.set_title(f"#{index}", fontsize=8)
    fig.suptitle(
        f"Filtros de la primera convolución ({count} filtros de "
        f"{weights.shape[2]}×{weights.shape[3]} px, RGB)"
    )
    fig.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close(fig)


# -------------------------------- feature maps ---------------------------------


def block_activations(model, image, device):
    """Capture the output of every block's ReLU for a single image."""
    captured = []
    handles = [
        layer.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().cpu()))
        for layer in relu_layers(model)
    ]
    try:
        with torch.inference_mode():
            model(image.unsqueeze(0).to(device))
    finally:
        for handle in handles:
            handle.remove()
    return [activation[0] for activation in captured]  # each: (channels, H, W)


def plot_feature_maps(image, activations, title, output_file, n_channels):
    n_columns = n_channels + 1
    fig, axes = plt.subplots(
        len(activations), n_columns, figsize=(n_columns * 1.6, len(activations) * 1.7 + 0.8)
    )
    axes = np.atleast_2d(axes)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for row, activation in enumerate(activations):
        shown = min(n_channels, activation.shape[0])
        order = activation.mean(dim=(1, 2)).argsort(descending=True)[:shown]
        axes[row, 0].axis("off")
        for column in range(1, n_columns):
            axis = axes[row, column]
            if column - 1 >= shown:
                axis.axis("off")
                continue
            channel = int(order[column - 1])
            axis.imshow(activation[channel].numpy(), cmap="viridis")
            axis.set_title(f"canal {channel}", fontsize=7)
        axes[row, 1].set_ylabel(
            f"Bloque {row + 1}\n{activation.shape[0]} canales\n"
            f"{activation.shape[1]}×{activation.shape[2]}",
            fontsize=8,
        )
    axes[0, 0].axis("on")
    axes[0, 0].imshow(to_displayable(image))
    axes[0, 0].set_title("Entrada", fontsize=8)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------- Grad-CAM ----------------------------------


def grad_cam(model, image, device, target_class):
    """Grad-CAM on the last convolutional block.

    target_class is an int, or None to explain the predicted class. Returns the
    heat map (H x W, scaled 0-1), the class probabilities and the explained class.
    """
    layer = relu_layers(model)[-1]
    stored = {}

    def forward_hook(_module, _inputs, output):
        stored["activation"] = output
        output.register_hook(lambda gradient: stored.__setitem__("gradient", gradient))

    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad()
        with torch.enable_grad():
            logits = model(image.unsqueeze(0).to(device))
            probabilities = logits.softmax(dim=1)[0].detach().cpu().numpy()
            explained = int(logits.argmax(dim=1)) if target_class is None else target_class
            logits[0, explained].backward()
    finally:
        handle.remove()

    weights = stored["gradient"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * stored["activation"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, probabilities, explained


def plot_grad_cam(samples, class_names, yes_index, output_file):
    per_row = 2
    rows = math.ceil(len(samples) / per_row)
    fig, axes = plt.subplots(rows, per_row * 2, figsize=(per_row * 6.4, rows * 3.6 + 0.6))
    axes = np.atleast_2d(axes)
    for axis in axes.flat:
        axis.axis("off")
    for index, sample in enumerate(samples):
        row, column = divmod(index, per_row)
        left, right = axes[row, column * 2], axes[row, column * 2 + 1]
        picture = to_displayable(sample["image"])
        left.imshow(picture)
        right.imshow(picture)
        right.imshow(sample["cam"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        predicted = int(np.argmax(sample["probabilities"]))
        left.set_title(
            f"{sample['name']}\nreal: {class_names[sample['label']]}\n"
            f"predicha: {class_names[predicted]} "
            f"(P sí = {sample['probabilities'][yes_index]:.2f})",
            fontsize=8,
        )
        right.set_title(f"Grad-CAM → {class_names[sample['explained']]}", fontsize=8)
        left.axis("on")
        right.axis("on")
        for axis in (left, right):
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("Zonas que más influyen en la decisión (rojo = más influencia)")
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if args.n_per_class <= 0 or args.channels <= 0:
        raise ValueError("--n-per-class y --channels deben ser positivos.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, class_names, dataset_class, _, architecture = load_model(args.model_file, device)
    yes_index = next(label for label, name in class_names.items() if name.endswith("yes"))
    no_index = next(label for label, name in class_names.items() if name.endswith("no"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Modelo: {args.model_file} ({architecture}) | dispositivo: {device}")

    if args.mode in ("filters", "all"):
        filters_file = args.output_dir / "first_layer_filters.png"
        plot_filters(model, filters_file)
        print(f"Filtros: {filters_file}")
    if args.mode == "filters":
        return

    table = load_table(args.csv)
    rows = select_rows(args, table, model, dataset_class, device)
    dataset = dataset_class(rows)
    target = {"pred": None, "yes": yes_index, "no": no_index}[args.target]
    print(f"Galaxias seleccionadas: {len(rows)}")

    cam_samples = []
    for index in range(len(rows)):
        image, label = dataset[index]
        name = galaxy_name(rows.iloc[index], index)

        if args.mode in ("feature-maps", "all"):
            activations = block_activations(model, image, device)
            output_file = args.output_dir / f"feature_maps_{name}.png"
            plot_feature_maps(
                image,
                activations,
                f"{name} — real: {class_names[int(label)]}",
                output_file,
                args.channels,
            )
            print(f"Mapas de características: {output_file}")

        if args.mode in ("gradcam", "all"):
            cam, probabilities, explained = grad_cam(model, image, device, target)
            cam_samples.append(
                {
                    "name": name,
                    "image": image,
                    "label": int(label),
                    "cam": cam,
                    "probabilities": probabilities,
                    "explained": explained,
                }
            )

    if cam_samples:
        gradcam_file = args.output_dir / "gradcam.png"
        plot_grad_cam(cam_samples, class_names, yes_index, gradcam_file)
        print(f"Grad-CAM: {gradcam_file}")


if __name__ == "__main__":
    main()
