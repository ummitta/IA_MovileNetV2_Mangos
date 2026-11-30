"""Genera figuras a partir de los resultados y del bloque estudiado en el notebook."""

import argparse
import csv
import hashlib
import json
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image

MODEL_LABELS = {
    "dropout_0.5": "MobileNetV2 (Dropout 0,5)",
    "dropout_0.0": "MobileNetV2 sin Dropout",
    "resnet18": "ResNet-18",
}
BENCHMARK_RUNS = ("dropout_0.5", "resnet18")
INK = "#183048"
TEAL = "#00766b"
BLUE = "#416a99"
NEUTRAL = "#edf2f7"
LIGHT_TEAL = "#d5f0eb"
LIGHT_BLUE = "#dceafa"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def model_comparison(benchmark_dir):
    summary = {row["run"]: row for row in read_csv(benchmark_dir / "summary.csv")}
    benchmark = json.loads((benchmark_dir / "benchmark.json").read_text(encoding="utf-8"))
    protocol = benchmark["protocol"]
    rows = [summary[run] for run in BENCHMARK_RUNS]
    params = [int(row["parameters_total"]) / 1_000_000 for row in rows]
    medians = [float(row["median_ms_per_image"]) for row in rows]
    p25 = [float(row["p25_ms_per_image"]) for row in rows]
    p75 = [float(row["p75_ms_per_image"]) for row in rows]
    accuracy = [decimal(100 * float(row["accuracy_global"]), 2) + " %" for row in rows]

    figure = Figure(figsize=(10.5, 3.5), facecolor="white")
    left, right = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.255, right=0.98, top=0.69, bottom=0.26, wspace=0.24)
    figure.text(0.03, 0.90, "MobileNetV2 y ResNet-18 en CPU", fontsize=18, weight="bold")
    figure.text(
        0.03,
        0.80,
        f"Exactitud observada en la partición  ·  {accuracy[0]} y {accuracy[1]}",
        fontsize=11,
    )
    for axis, values, title, digits in (
        (left, params, "Parámetros totales (millones)", 2),
        (right, medians, "Latencia mediana (ms por imagen)", 3),
    ):
        axis.barh([1, 0], values, color=[TEAL, BLUE], height=0.48, zorder=2)
        axis.set_xlim(0, max(values) * 1.27)
        axis.set_ylim(-0.5, 1.5)
        axis.set_title(title, loc="left", fontsize=11, weight="bold", pad=12)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.grid(axis="x", alpha=0.22, zorder=0)
        axis.tick_params(axis="both", length=0, labelsize=10)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for y, value in zip([1, 0], values, strict=True):
            axis.text(
                value + max(values) * 0.055,
                y,
                decimal(value, digits),
                ha="left",
                va="center",
                fontsize=10,
                weight="bold",
            )
    left.set_yticks([1, 0], [MODEL_LABELS[run] for run in BENCHMARK_RUNS])
    right.set_yticks([])
    right.errorbar(
        medians,
        [1, 0],
        xerr=[
            [m - q for m, q in zip(medians, p25, strict=True)],
            [q - m for m, q in zip(medians, p75, strict=True)],
        ],
        fmt="none",
        ecolor=INK,
        capsize=5,
        linewidth=1.4,
        zorder=3,
    )
    samples = protocol["timed_passes_per_model"]
    warmups = protocol["warmup_passes_per_model"]
    threads = protocol["intraop_threads"]
    batch = protocol["input_shape"][0]
    cpu = benchmark["hardware"]["cpu_model"]
    figure.text(0.03, 0.11, f"{cpu}  ·  FP32  ·  {threads} hilos  ·  lote de {batch}", fontsize=9)
    figure.text(
        0.03,
        0.055,
        f"{warmups} pasadas de calentamiento y {samples} mediciones por modelo. "
        "Segmentos de latencia: P25–P75.",
        fontsize=9,
    )
    return figure


def flow_figure(title, stages, caption, *, residual=False):
    figure = Figure(figsize=(11.8 if residual else 10, 3.15), facecolor="white")
    axis = figure.add_axes([0.035, 0.04, 0.93, 0.90])
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    positions = [(index + 0.5) / len(stages) for index in range(len(stages))]
    axis.text(0, 0.92, title, fontsize=18, weight="bold")
    for x, (label, detail, fill) in zip(positions, stages, strict=True):
        axis.text(
            x,
            0.54,
            f"{label}\n{detail}",
            ha="center",
            va="center",
            fontsize=10.5 if residual else 11,
            linespacing=1.45,
            bbox={"boxstyle": "round,pad=0.65", "facecolor": fill, "edgecolor": "none"},
        )
    arrow = {"arrowstyle": "->", "color": INK, "linewidth": 1.35, "shrinkA": 0, "shrinkB": 0}
    gap = 0.075 if residual else 0.107
    for left, right in pairwise(positions):
        axis.annotate("", (right - gap, 0.54), (left + gap, 0.54), arrowprops=arrow)
    if residual:
        start, _, _, _, add, _ = positions
        axis.plot([start, start, add], [0.42, 0.27, 0.27], color=INK, lw=1.35)
        axis.annotate("", (add, 0.42), (add, 0.27), arrowprops=arrow)
        axis.text(
            (start + add) / 2, 0.17, "Conexión residual (stride 1 y misma forma)", ha="center"
        )
    axis.text(0, 0.01, caption, fontsize=10)
    return figure


def draw_shared_error(dataset, manifest_file, predictions_file):
    runs = tuple(MODEL_LABELS)
    by_image = {}
    for row in read_csv(predictions_file):
        by_image.setdefault(row["image_id"], {})[row["run"]] = row
    for candidate, predictions in by_image.items():
        if all(
            run in predictions and predictions[run]["actual"] != predictions[run]["predicted"]
            for run in runs
        ):
            image_id = candidate
            break
    else:
        raise ValueError("No hay una imagen de prueba mal clasificada por las tres corridas.")

    manifest = {row["relative_path"]: row for row in read_csv(manifest_file)}
    entry = manifest[image_id]
    if entry["split"] != "test" or any(
        predictions[run]["actual"] != entry["class"] for run in runs
    ):
        raise ValueError(f"La etiqueta o partición del ejemplo no coincide: {image_id}")
    dataset = dataset.resolve()
    path = (dataset / image_id).resolve()
    if not path.is_relative_to(dataset):
        raise ValueError(f"La imagen queda fuera del dataset: {image_id}")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 inesperado para {image_id}")

    figure = Figure(figsize=(8.4, 3.8), facecolor="white")
    figure.text(0.04, 0.89, "Una hoja, tres errores de clasificación", fontsize=18, weight="bold")
    axis = figure.add_axes([0.04, 0.20, 0.37, 0.58])
    with Image.open(BytesIO(source)) as image:
        axis.imshow(image.convert("RGB"))
    axis.set_axis_off()
    figure.text(0.45, 0.68, f"Etiqueta real: {entry['class']}", fontsize=13, weight="bold")
    for index, run in enumerate(runs):
        label = MODEL_LABELS[run]
        predicted = predictions[run]["predicted"]
        figure.text(0.45, 0.52 - 0.115 * index, f"{label} → {predicted}", fontsize=11)
    figure.text(
        0.04,
        0.055,
        "Imagen: Ali et al., MangoLeafBD v1 (2022) · doi:10.17632/hxsnvwty3r.1 · CC BY-NC 3.0",
        fontsize=9,
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("results/issue6"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("results/issue5"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/mangoleaf_1000_manifest.csv")
    )
    parser.add_argument("--dataset-dir", type=Path, help="Incluye el ejemplo de prueba con foto.")
    parser.add_argument("--output", type=Path, default=Path("runs/figuras-presentacion"))
    parser.add_argument("--format", choices=("svg", "pdf"), default="svg")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with mpl.rc_context(
        {"font.family": "DejaVu Sans", "text.color": INK, "svg.hashsalt": "mangoleaf"}
    ):
        figures = {
            "model_comparison": model_comparison(args.benchmark_dir),
            "depthwise_separable": flow_figure(
                "Convolución separable en profundidad",
                [
                    ("Entrada", "C mapas de entrada", NEUTRAL),
                    ("Depthwise 3 × 3", "Un filtro por canal", LIGHT_TEAL),
                    ("Pointwise 1 × 1", "Mezcla los canales", LIGHT_BLUE),
                    ("Salida", "N mapas de salida", NEUTRAL),
                ],
                "El filtrado espacial y la mezcla de canales son dos operaciones distintas.",
            ),
            "inverted_residual": flow_figure(
                "Bloque residual invertido de MobileNetV2",
                [
                    ("Entrada", "24 canales", NEUTRAL),
                    ("Expansión", "1 × 1 · 144 canales\nReLU6", LIGHT_BLUE),
                    ("Depthwise", "3 × 3 · 144 canales\nReLU6", LIGHT_TEAL),
                    ("Proyección lineal", "1 × 1 · 24 canales\nSin ReLU", LIGHT_BLUE),
                    ("Suma", "+", LIGHT_TEAL),
                    ("Salida", "24 canales", NEUTRAL),
                ],
                "Bloque features[3] del notebook · 56 × 56 en todas las etapas. BatchNorm omitida.",
                residual=True,
            ),
        }
        if args.dataset_dir:
            figures["shared_error"] = draw_shared_error(
                args.dataset_dir, args.manifest, args.evaluation_dir / "predictions.csv"
            )
        metadata = {"Date": None} if args.format == "svg" else {"CreationDate": None}
        for name, figure in figures.items():
            path = args.output / f"{name}.{args.format}"
            figure.savefig(path, metadata=metadata)
            if args.format == "svg":
                lines = path.read_text(encoding="utf-8").splitlines()
                path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
            print(path)


if __name__ == "__main__":
    main()
