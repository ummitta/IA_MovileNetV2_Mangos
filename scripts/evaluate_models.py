"""Evalúa los mejores checkpoints de las issues #3 y #4 sobre el test común."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

from _bootstrap import setup_src_path

setup_src_path()

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from torch import nn  # noqa: E402
from torchvision.models import mobilenet_v2, resnet18  # noqa: E402

from mangoleaf.config import (  # noqa: E402
    CLASSES,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_DIR,
    SPLIT_TOTALS,
)
from mangoleaf.dataset import sha256_file  # noqa: E402
from mangoleaf.loaders import build_loaders  # noqa: E402
from mangoleaf.manifest import (  # noqa: E402
    class_index_document,
    load_manifest,
    read_json,
    write_json,
)

RUN_NAMES = {
    "dropout_0.5": "MobileNetV2 (Dropout 0,5)",
    "dropout_0.0": "MobileNetV2 (Dropout 0)",
    "resnet18": "ResNet-18",
}
METRICS = ("accuracy_ovr", "sensitivity", "specificity", "precision")
HISTORY_NUMBERS = ("lr", "train_loss", "val_loss")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_run(run, folder, manifest_sha):
    config = read_json(folder / "config.json")
    architecture = "resnet18" if run == "resnet18" else "mobilenet_v2"
    dropout = 0.5 if run == "dropout_0.5" else 0.0
    # Las corridas de #3 anteriores a ResNet-18 no guardaban la clave "model".
    if (
        config.get("model", "mobilenet_v2") != architecture
        or config.get("dropout") != dropout
        or config.get("manifest_sha256") != manifest_sha
        or config.get("smoke") is not False
        or read_json(folder.parent / "class_index.json") != class_index_document()
    ):
        raise ValueError(f"{folder}: se necesita una corrida completa con el manifiesto indicado.")

    history = [
        {
            "phase": row["phase"],
            "epoch": int(row["epoch"]),
            **{key: float(row[key]) for key in HISTORY_NUMBERS},
        }
        for row in read_csv(folder / "history.csv")
    ]
    frozen_epochs = sum(row["phase"] == "frozen" for row in history)
    fine_tune_epochs = len(history) - frozen_epochs
    expected_epochs = [
        (phase, epoch)
        for phase, count in [("frozen", frozen_epochs), ("fine_tune", fine_tune_epochs)]
        for epoch in range(1, count + 1)
    ]
    if (
        not 0 < frozen_epochs <= config["phase_epochs"][0]
        or not 0 < fine_tune_epochs <= config["phase_epochs"][1]
        or [(row["phase"], row["epoch"]) for row in history] != expected_epochs
        or any(not math.isfinite(row[key]) for row in history for key in HISTORY_NUMBERS)
    ):
        raise ValueError(f"{folder}: historial de épocas inválido.")
    # min conserva la primera época en caso de empate, igual que el entrenamiento.
    selected = min(range(len(history)), key=lambda index: history[index]["val_loss"])
    if {"dropout": dropout, **history[selected]} not in read_json(
        folder.parent / "comparison.json"
    ):
        raise ValueError(f"{folder}: la mejor época del historial no coincide con comparison.json.")
    return config, history, frozen_epochs + 1, selected + 1


def predict(run, checkpoint, batches, device):
    if run == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model = mobilenet_v2(
            weights=None, num_classes=len(CLASSES), dropout=float(run.removeprefix("dropout_"))
        )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    with torch.inference_mode():
        for images, labels, paths in batches:
            logits = model(images.to(device))
            if logits.shape != (len(paths), len(CLASSES)) or not logits.isfinite().all():
                raise ValueError(f"{run}: se esperaban ocho logits finitos por imagen.")
            for path, actual, predicted in zip(
                paths, labels.tolist(), logits.argmax(dim=1).tolist(), strict=True
            ):
                yield run, path, CLASSES[actual], CLASSES[predicted]


def confusion_matrix(predictions, expected):
    observed = [(row["image_id"], row["actual"]) for row in predictions]
    if observed != list(expected.items()):
        raise ValueError(
            "Las imágenes y etiquetas del CSV no coinciden con el test del manifiesto."
        )

    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for row in predictions:
        matrix[CLASSES.index(row["actual"]), CLASSES.index(row["predicted"])] += 1
    supports = Counter(expected.values())
    correct = sum(row["actual"] == row["predicted"] for row in predictions)
    if (
        matrix.sum() != SPLIT_TOTALS["test"]
        or matrix.sum(axis=1).tolist() != [supports[name] for name in CLASSES]
        or matrix.trace() != correct
    ):
        raise ValueError("El total, los soportes o los aciertos no coinciden con el CSV.")
    return matrix, correct / len(expected)


def calculate_metrics(matrix):
    total = int(matrix.sum())
    for index in range(len(CLASSES)):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        fn = support - tp
        fp = int(matrix[:, index].sum()) - tp
        tn = total - tp - fn - fp
        ratios = ((tp + tn, total), (tp, tp + fn), (tn, tn + fp), (tp, tp + fp))
        yield (support, tp, fn, fp, tn), tuple(n / d if d else 0.0 for n, d in ratios)


def save_figures(output, histories, matrices):
    losses = Figure(figsize=(12, 4), layout="constrained")
    confusion = Figure(figsize=(14, 5.8), layout="constrained")
    loss_axes = losses.subplots(1, len(histories), sharey=True)
    matrix_axes = confusion.subplots(1, len(matrices), sharey=True)
    scale = max(matrix.sum(axis=1).max() for matrix in matrices.values())
    for run, loss_ax, matrix_ax in zip(histories, loss_axes, matrix_axes, strict=True):
        history, fine_tune, selected = histories[run]
        epochs = range(1, len(history) + 1)
        loss_ax.plot(epochs, [row["train_loss"] for row in history], label="Entrenamiento")
        loss_ax.plot(epochs, [row["val_loss"] for row in history], label="Validación")
        loss_ax.axvline(fine_tune, color="0.45", linestyle="--", label=f"Ajuste fino ({fine_tune})")
        loss_ax.scatter(
            selected,
            history[selected - 1]["val_loss"],
            color="#a52a2a",
            zorder=3,
            label=f"Selección ({selected})",
        )
        loss_ax.set(title=RUN_NAMES[run], xlabel="Época global")
        loss_ax.grid(alpha=0.22)
        loss_ax.legend(fontsize=8)

        matrix = matrices[run]
        matrix_ax.imshow(matrix, cmap="Blues", vmin=0, vmax=scale)
        matrix_ax.set(title=RUN_NAMES[run], xlabel="Clase predicha")
        matrix_ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
        matrix_ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
        for (i, j), count in np.ndenumerate(matrix):
            color = "white" if count > scale / 2 else "black"
            matrix_ax.text(j, i, str(count), color=color, ha="center", va="center", fontsize=9)
    loss_axes[0].set_ylabel("Entropía cruzada")
    matrix_axes[0].set_ylabel("Clase real")
    with matplotlib.rc_context({"svg.hashsalt": "mangoleaf-issue5", "svg.fonttype": "none"}):
        for figure, name in [(losses, "loss_curves.svg"), (confusion, "confusion_matrices.svg")]:
            path = output / name
            figure.savefig(path, metadata={"Date": None})
            # Matplotlib deja espacios al final de las líneas de los trazos SVG.
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")


def evaluate(output, folders, manifest, batches, device):
    histories, matrices, summaries, per_class, provenance = {}, {}, {}, {}, {}
    expected = {row.relative_path: row.class_name for row in manifest.by_split("test")}
    if len(expected) != SPLIT_TOTALS["test"]:
        raise ValueError("El manifiesto debe incluir 150 imágenes de prueba únicas.")

    def predictions():
        for run, folder in folders.items():
            config, history, fine_tune, selected = read_run(run, folder, manifest.fingerprint)
            histories[run] = history, fine_tune, selected
            checkpoint = folder / "best.pt"
            provenance[run] = {
                "run_directory": folder.as_posix(),
                "training_device": config["device"],
                "training_seed": config["seed"],
                "checkpoint_sha256": sha256_file(checkpoint),
                "config_sha256": sha256_file(folder / "config.json"),
                "history_sha256": sha256_file(folder / "history.csv"),
                "epochs_executed": len(history),
                "fine_tuning_global_epoch": fine_tune,
                "selected_global_epoch": selected,
                "selected_val_loss": history[selected - 1]["val_loss"],
            }
            yield from predict(run, checkpoint, batches, device)

    csv_path = output / "predictions.csv"
    write_csv(csv_path, ("run", "image_id", "actual", "predicted"), predictions())
    exported = read_csv(csv_path)
    metric_rows = []
    for run in folders:
        predictions_for_run = [row for row in exported if row["run"] == run]
        matrix, accuracy = confusion_matrix(predictions_for_run, expected)
        matrices[run] = matrix
        write_csv(
            output / f"confusion_{run}.csv",
            ("actual/predicted", *CLASSES),
            ((name, *row) for name, row in zip(CLASSES, matrix, strict=True)),
        )
        class_metrics = []
        for name, (counts, values) in zip(CLASSES, calculate_metrics(matrix), strict=True):
            metric_rows.append((run, name, *counts, *values))
            class_metrics.append(values)
        per_class[run] = class_metrics
        macro = np.mean(class_metrics, axis=0).tolist()
        summaries[run] = (accuracy, *macro)

    write_csv(
        output / "class_metrics.csv",
        ("run", "class", "support", "tp", "fn", "fp", "tn", *METRICS),
        metric_rows,
    )
    summary_columns = ("accuracy_global", *(f"macro_{name}" for name in METRICS))
    write_csv(
        output / "summary.csv",
        ("run", *summary_columns),
        ((run, *values) for run, values in summaries.items()),
    )

    deltas = []
    reference = "dropout_0.5"
    for run in ("dropout_0.0", "resnet18"):
        for name, value, baseline in zip(
            summary_columns, summaries[run], summaries[reference], strict=True
        ):
            deltas.append((run, reference, "all", name, (value - baseline) * 100))
        for name, values, baselines in zip(
            CLASSES, per_class[run], per_class[reference], strict=True
        ):
            for metric, value, baseline in zip(METRICS, values, baselines, strict=True):
                deltas.append((run, reference, name, metric, (value - baseline) * 100))
    write_csv(output / "deltas_pp.csv", ("run", "reference", "class", "metric", "delta_pp"), deltas)
    write_json(
        {
            "manifest_sha256": manifest.fingerprint,
            "test_images_per_run": len(expected),
            "zero_denominator": 0.0,
            "device": str(device),
            "threads": torch.get_num_threads(),
            "python": python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "runs": provenance,
        },
        output / "evaluation.json",
    )
    save_figures(output, histories, matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mobilenet-run", required=True, type=Path, help="raíz de la corrida de #3"
    )
    parser.add_argument("--resnet-run", required=True, type=Path, help="raíz de la corrida de #4")
    parser.add_argument("--dataset-dir", default=DEFAULT_RAW_DIR, type=Path)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST_PATH, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Usa una carpeta de salida nueva: {args.output}")
    if args.threads < 1:
        parser.error("--threads debe ser mayor que cero")
    torch.set_num_threads(args.threads)
    folders = {
        "dropout_0.5": args.mobilenet_run / "dropout_0.5",
        "dropout_0.0": args.mobilenet_run / "dropout_0.0",
        "resnet18": args.resnet_run / "resnet18",
    }
    manifest = load_manifest(args.manifest)
    batches = build_loaders(args.dataset_dir, args.manifest)["test"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        output = Path(directory) / "evaluation"
        output.mkdir()
        evaluate(output, folders, manifest, batches, torch.device(args.device))
        output.rename(args.output)
    print(f"Evaluación verificada de las tres corridas: {args.output}")


if __name__ == "__main__":
    main()
