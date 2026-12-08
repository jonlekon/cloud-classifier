
"""Vergleicht drei eingefrorene Modelle auf vier neuen Aufnahmetagen."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from collect_pairs import download, run_step
from evaluate_models import error_map, load_models, predict
from train_baseline import (
    BANDS, TEST_DAYS, THRESHOLD, TRAIN_DAYS, VALIDATION_DAYS, load_scene, print_metrics, scene_path,
)
from train_cnn import normalize_features
from train_residual_cnn import ResidualCloudCNN, boundary_pixels


FRESH_PRODUCTS = {
    "2020-06-03": (
        "MSG4-SEVI-MSG15-0100-NA-20200603081243.478000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200603080000.000000000Z-NA",
    ),
    "2020-06-10": (
        "MSG4-SEVI-MSG15-0100-NA-20200610081243.591000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200610080000.000000000Z-NA",
    ),
    "2020-06-17": (
        "MSG4-SEVI-MSG15-0100-NA-20200617081243.129000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200617080000.000000000Z-NA",
    ),
    "2020-06-24": (
        "MSG4-SEVI-MSG15-0100-NA-20200624081242.670000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200624080000.000000000Z-NA",
    ),
}


MODEL_NAMES = ("LogReg", "CNN", "Residual-CNN")


def prepare_fresh_scenes(root):
    data = root / "data"
    for day, (image, mask) in FRESH_PRODUCTS.items():
        if scene_path(data, day).is_file():
            print(f"NetCDF vorhanden: {day}", flush=True)
            continue
        folder = data / "raw" / day
        folder.mkdir(parents=True, exist_ok=True)
        download("HRSEVIRI", image, ".nat", folder, 900)
        download("CLM", mask, ".grb", folder, 900)
        run_step([sys.executable, "-u", str(root / "src" / "prepare_pair.py"), "--raw-dir", str(folder)],
                 f"NetCDF erzeugen / {day}", 300)


def load_residual(model_dir):
    bundle = torch.load(model_dir / "residual_cnn.pt", map_location="cpu", weights_only=True)
    expected = {
        "channels": BANDS, "threshold": THRESHOLD, "train_days": TRAIN_DAYS,
        "validation_days": VALIDATION_DAYS, "test_days": TEST_DAYS,
    }
    for key, value in expected.items():
        if bundle[key] != value:
            raise ValueError(f"Das gespeicherte Residual-CNN passt bei {key} nicht zum Projekt.")
    state = bundle["state_dict"]
    coefficients = state["pixel_model.weight"].numpy().reshape(1, len(BANDS))
    intercept = state["pixel_model.bias"].numpy()
    model = ResidualCloudCNN(coefficients, intercept)
    model.load_state_dict(state)
    model.eval()
    return model, bundle["mean"].numpy(), bundle["scale"].numpy()


@torch.inference_mode()
def residual_prediction(features, valid, model, mean, scale):
    standardized = normalize_features(features, mean, scale)
    probability = model(torch.from_numpy(standardized).unsqueeze(0))[0, 0].sigmoid().numpy()
    return np.where(valid, probability, np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fehlende Szenen laden und aufbereiten.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if set(FRESH_PRODUCTS).intersection((*TRAIN_DAYS, *VALIDATION_DAYS, *TEST_DAYS)):
        raise ValueError("Ein neuer Testtag liegt in einem frueher verwendeten Split.")
    if args.download:
        prepare_fresh_scenes(root)
    missing = [day for day in FRESH_PRODUCTS if not scene_path(root / "data", day).is_file()]
    if missing:
        raise SystemExit("Fehlende Testtage (mit --download laden): " + ", ".join(missing))

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    original_models = load_models(root / "models")
    residual_model = load_residual(root / "models")

    label_days, edge_days = [], []
    probabilities_by_model = {name: [] for name in MODEL_NAMES}
    for day in FRESH_PRODUCTS:
        features, labels, valid = load_scene(root / "data", day)
        predictions = (*predict(features, valid, *original_models),
                       residual_prediction(features, valid, *residual_model))

        print(f"\n--- Neuer Testtag {day} ---")
        label_days.append(labels[valid])
        edge_days.append(boundary_pixels(labels, valid))
        for name, probability in zip(MODEL_NAMES, predictions):
            probabilities_by_model[name].append(probability[valid])
            print_metrics(name, labels[valid], probability[valid])
            errors = error_map(labels, probability, valid)
            print(f"  Falsche Wolkenalarme: {np.count_nonzero(errors == 1)} | "
                  f"Uebersehene Wolken: {np.count_nonzero(errors == 2)}")

    print("\n--- Neuer Test gesamt ---")
    labels = np.concatenate(label_days)
    edges = np.concatenate(edge_days)
    for name in MODEL_NAMES:
        probabilities = np.concatenate(probabilities_by_model[name])
        print_metrics(name, labels, probabilities)
        if edges.any():
            print_metrics(f"{name} / nahe der CLM-Klassengrenze", labels[edges], probabilities[edges])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
