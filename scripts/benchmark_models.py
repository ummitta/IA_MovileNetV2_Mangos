"""Mide MobileNetV2 y ResNet-18 en CPU con el protocolo de la issue #6."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from io import BytesIO
from itertools import islice
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from _bootstrap import setup_src_path

setup_src_path()

import torch  # noqa: E402
import torchvision  # noqa: E402
from PIL import __version__ as pillow_version  # noqa: E402

from mangoleaf.config import CLASSES, DEFAULT_MANIFEST_PATH, DEFAULT_RAW_DIR  # noqa: E402
from mangoleaf.loaders import build_loaders  # noqa: E402
from mangoleaf.manifest import manifest_sha256, read_json, write_json  # noqa: E402
from mangoleaf.models import load_checkpoint_model  # noqa: E402

MODELS = {
    "dropout_0.5": "MobileNetV2 (Dropout 0,5)",
    "dropout_0.0": "MobileNetV2 sin Dropout",
    "resnet18": "ResNet-18",
}
WARMUP = 20
REPETITIONS = 100
THREADS = 4
INPUT_SHAPE = (1, 3, 224, 224)


def hardware():
    details = {
        "architecture": platform.machine(),
        "cpu_model": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
    }
    if shutil.which("lscpu"):
        output = subprocess.check_output(["lscpu", "--json"], env={**os.environ, "LC_ALL": "C"})
        cpu = {item["field"].rstrip(":"): item["data"] for item in json.loads(output)["lscpu"]}
        details.update(
            cpu_model=cpu.get("Model name", details["cpu_model"]),
            cores_per_socket=cpu.get("Core(s) per socket"),
            sockets=cpu.get("Socket(s)"),
        )
    if hasattr(os, "sched_getaffinity"):
        details["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    return details


def load_models(folders, evaluation, manifest_fingerprint):
    models, metadata = {}, {}
    for run, folder in folders.items():
        checkpoint = folder / "best.pt"
        if not checkpoint.is_file():
            raise ValueError(f"{MODELS[run]}: falta el checkpoint {checkpoint}")
        weights = checkpoint.read_bytes()
        digest = hashlib.sha256(weights).hexdigest()
        reference = evaluation["runs"][run]
        expected = reference["checkpoint_sha256"]
        if digest != expected:
            raise ValueError(
                f"{MODELS[run]}: SHA-256 distinto para {checkpoint}. "
                f"Calculado {digest}, esperado en la issue #5 {expected}."
            )

        config_path = folder / "config.json"
        config_bytes = config_path.read_bytes()
        config_digest = hashlib.sha256(config_bytes).hexdigest()
        if config_digest != reference["config_sha256"]:
            raise ValueError(f"{MODELS[run]}: {config_path} difiere de la configuración de #5")
        config = json.loads(config_bytes)
        if config["smoke"] or config["manifest_sha256"] != manifest_fingerprint:
            raise ValueError(f"{config_path}: se esperaba la corrida completa del manifiesto común")

        model = load_checkpoint_model(run, BytesIO(weights)).float()
        # Las issues #3 y #4 descongelan toda la red en la fase fine_tune.
        model.requires_grad_(True)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        recorded_count = config.get("trainable_parameters", {}).get("fine_tune")
        if recorded_count is not None and trainable != recorded_count:
            raise ValueError(f"{config_path}: el conteo de ajuste fino difiere del registrado")
        models[run] = model.eval()
        metadata[run] = {
            "checkpoint": checkpoint.as_posix(),
            "checkpoint_sha256": digest,
            "training_config": config_path.as_posix(),
            "training_config_sha256": config_digest,
            "parameters_total": total,
            "parameters_trainable": trainable,
            "fine_tuning": {
                "scope": "all_parameters",
                "max_epochs": config["phase_epochs"][1],
                "initial_learning_rate": config["phase_lr"][1],
                "optimizer": config["optimizer"],
                "dropout": config["dropout"],
                "first_global_epoch": reference["fine_tuning_global_epoch"],
                "selected_global_epoch": reference["selected_global_epoch"],
            },
        }
    return models, metadata


def load_accuracies(path, runs):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    accuracies = {}
    for run in runs:
        values = [float(row["accuracy_global"]) for row in rows if row["run"] == run]
        if len(values) != 1 or not 0 <= values[0] <= 1:
            raise ValueError(f"{path}: se esperaba una exactitud global válida para {run}")
        accuracies[run] = values[0]
    return accuracies


def prepare_inputs(dataset_dir, manifest):
    batches = build_loaders(dataset_dir, manifest, batch_size=1)["test"]
    count = WARMUP + REPETITIONS
    inputs = [
        (paths[0], images.to(device="cpu", dtype=torch.float32).contiguous())
        for images, _, paths in islice(batches, count)
    ]
    if len(inputs) != count or len({path for path, _ in inputs}) != count:
        raise ValueError(f"El cargador debe proporcionar {count} imágenes de prueba distintas")
    if any(images.shape != INPUT_SHAPE for _, images in inputs):
        raise ValueError(f"Se esperaban entradas RGB con forma {INPUT_SHAPE}")
    return inputs[:WARMUP], inputs[WARMUP:]


@torch.inference_mode()
def measure(model, warmup, inputs):
    for _, image in warmup:
        logits = model(image)
        if logits.shape != (1, len(CLASSES)) or logits.dtype != torch.float32:
            raise ValueError("Se esperaban ocho logits FP32 por imagen")
        if not torch.isfinite(logits).all().item():
            raise ValueError("El modelo produjo logits no finitos durante el calentamiento")

    samples = []
    for index, (path, image) in enumerate(inputs, start=1):
        start = perf_counter_ns()
        logits = model(image)
        elapsed_ns = perf_counter_ns() - start
        del logits
        samples.append((index, path, elapsed_ns / 1_000_000))
    return samples


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def summarize_samples(path, inputs, runs):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(runs) * REPETITIONS:
        raise ValueError(f"{path}: el total de mediciones es incorrecto")
    expected = [(str(index), image_id) for index, (image_id, _) in enumerate(inputs, start=1)]
    for run in runs:
        samples = [row for row in rows if row["run"] == run]
        if [(row["sample"], row["image_id"]) for row in samples] != expected:
            raise ValueError(f"{path}: secuencia de mediciones incorrecta para {run}")
        times = [float(row["latency_ms"]) for row in samples]
        if any(not math.isfinite(value) or value <= 0 for value in times):
            raise ValueError(f"{path}: latencia inválida para {run}")
        p25, _, p75 = quantiles(times, n=4, method="inclusive")
        yield run, median(times), p25, p75


def benchmark(args):
    provenance_path = args.issue5_results / "evaluation.json"
    accuracy_path = args.issue5_results / "summary.csv"
    evaluation = read_json(provenance_path)
    manifest_fingerprint = manifest_sha256(args.manifest)
    if evaluation["manifest_sha256"] != manifest_fingerprint:
        raise ValueError("El SHA-256 del manifiesto no coincide con la evaluación de la issue #5")

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    folders = {
        "dropout_0.5": args.mobilenet_run / "dropout_0.5",
        "resnet18": args.resnet_run / "resnet18",
    }
    if args.only_without_dropout:
        folders = {"dropout_0.0": args.mobilenet_run / "dropout_0.0"}
    runs = list(folders)
    models, model_metadata = load_models(folders, evaluation, manifest_fingerprint)
    accuracies = load_accuracies(accuracy_path, runs)
    warmup, inputs = prepare_inputs(args.dataset_dir, args.manifest)
    system = hardware()
    samples = {run: measure(model, warmup, inputs) for run, model in models.items()}

    config = {
        "hardware": system,
        "software": {
            "os": platform.platform(),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": pillow_version,
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
        },
        "protocol": {
            "device": "cpu",
            "dtype": "float32",
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "intraop_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "input_shape": INPUT_SHAPE,
            "input_color": "RGB",
            "memory_format": "contiguous NCHW",
            "model_mode": "eval",
            "inference_mode": True,
            "logits_per_image": len(CLASSES),
            "parameter_count_phase": "fine_tune",
            "timing": "perf_counter_ns around CPU forward; milliseconds per image",
            "warmup_passes_per_model": WARMUP,
            "timed_passes_per_model": REPETITIONS,
            "percentile_method": "statistics.quantiles(n=4, method='inclusive')",
            "model_order": runs,
        },
        "inputs": {
            "dataset_directory": args.dataset_dir.as_posix(),
            "manifest": args.manifest.as_posix(),
            "manifest_sha256": manifest_fingerprint,
            "preprocess": "Issue #2 test loader, ImageNet1K V1, no random augmentation",
            "selection": "first 120 images of test in manifest order, first 20 for warmup",
            "warmup_image_ids": [image_id for image_id, _ in warmup],
        },
        "accuracy_source": {
            "provenance": provenance_path.as_posix(),
            "summary": accuracy_path.as_posix(),
            "test_images_per_model": evaluation["test_images_per_run"],
        },
        "models": model_metadata,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        output = Path(directory) / "benchmark"
        output.mkdir()
        raw = output / "latencies.csv"
        save_csv(
            raw,
            ("run", "sample", "image_id", "latency_ms"),
            ((run, *row) for run, values in samples.items() for row in values),
        )
        save_csv(
            output / "summary.csv",
            (
                "run",
                "model",
                "accuracy_global",
                "parameters_total",
                "parameters_trainable",
                "median_ms_per_image",
                "p25_ms_per_image",
                "p75_ms_per_image",
            ),
            (
                (
                    run,
                    MODELS[run],
                    accuracies[run],
                    model_metadata[run]["parameters_total"],
                    model_metadata[run]["parameters_trainable"],
                    med,
                    p25,
                    p75,
                )
                for run, med, p25, p75 in summarize_samples(raw, inputs, runs)
            ),
        )
        write_json(config, output / "benchmark.json")
        output.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobilenet-run", type=Path, default=Path("runs/issue3-completa-pc"))
    parser.add_argument("--resnet-run", type=Path, default=Path("runs/issue4-completa-pc"))
    parser.add_argument("--issue5-results", type=Path, default=Path("results/issue5"))
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--only-without-dropout",
        action="store_true",
        help="Mide solo la variante de MobileNetV2 entrenada sin Dropout.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Usa una carpeta de salida nueva: {args.output}")
    try:
        benchmark(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Verificadas {REPETITIONS} mediciones por modelo. Resultados en {args.output}")


if __name__ == "__main__":
    main()
