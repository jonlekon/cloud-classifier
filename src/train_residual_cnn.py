"""Prueft, ob ein CNN die LogReg-Vorhersage durch raeumlichen Kontext verbessert."""

import argparse
from copy import deepcopy
from pathlib import Path

from joblib import load
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from train_baseline import (
    BANDS, THRESHOLD, TEST_DAYS, TRAINING_DAY_COUNTS, VALIDATION_DAYS, load_scene, print_metrics,
    training_days_for_count, training_model_dir,
)
from train_cnn import CloudCNN, boundary_pixels, scene_tensors, train_epoch, validation_predictions


class ResidualCloudCNN(nn.Module):
    def __init__(self, coefficients, intercept):
        super().__init__()
        self.pixel_model = nn.Conv2d(len(BANDS), 1, kernel_size=1)
        with torch.no_grad():
            self.pixel_model.weight.copy_(torch.as_tensor(coefficients).reshape(1, len(BANDS), 1, 1))
            self.pixel_model.bias.copy_(torch.as_tensor(intercept))
        self.pixel_model.requires_grad_(False)
        self.correction = CloudCNN()
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, features):
        return self.pixel_model(features) + self.correction(features)


def pooled_predictions(pairs):
    labels_by_day, predictions_by_day = zip(*pairs)
    return np.concatenate(labels_by_day), np.concatenate(predictions_by_day)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--training-days", type=int, choices=TRAINING_DAY_COUNTS, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs muss positiv sein.")

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    root = Path(__file__).resolve().parents[1]
    train_days = training_days_for_count(args.training_days)
    model_dir = training_model_dir(root, args.training_days)
    baseline_path = model_dir / "logistic_baseline.joblib"
    if not baseline_path.is_file():
        raise SystemExit(
            f"Zuerst train_baseline.py --training-days {args.training_days} ausfuehren. "
            f"Datei fehlt: {baseline_path}"
        )
    baseline = load(baseline_path)
    expected = {
        "channels": BANDS, "threshold": THRESHOLD, "train_days": train_days,
        "validation_days": VALIDATION_DAYS, "test_days": TEST_DAYS,
    }
    for key, value in expected.items():
        if baseline[key] != value:
            raise ValueError(f"Die gespeicherte Baseline stimmt bei {key} nicht mit dem Projekt ueberein.")
    pipeline = baseline["model"]
    scaler = pipeline.named_steps["standardscaler"]
    logistic = pipeline.named_steps["logisticregression"]

    train_scenes = [load_scene(root / "data", day) for day in train_days]
    val_scenes = [load_scene(root / "data", day) for day in VALIDATION_DAYS]
    print(f"Training: {len(train_days)} Tage", flush=True)
    train = scene_tensors(train_scenes, scaler.mean_, scaler.scale_)
    validation = scene_tensors(val_scenes, scaler.mean_, scaler.scale_)
    batches = DataLoader(train, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))

    model = ResidualCloudCNN(logistic.coef_, logistic.intercept_)
    optimizer = torch.optim.Adam(model.correction.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    labels, baseline_prob = pooled_predictions(validation_predictions(model, validation))
    best_brier = float(np.mean((baseline_prob - labels) ** 2))
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    print(f"Epoche  0 | LogReg-Ausgangspunkt | Validierungs-Brier={best_brier:.4f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, batches, optimizer, loss_fn)
        _, probabilities = pooled_predictions(validation_predictions(model, validation))
        brier = float(np.mean((probabilities - labels) ** 2))
        if not np.isfinite(loss) or not np.isfinite(brier):
            raise RuntimeError(f"Nicht endlicher Loss oder Brier-Score in Epoche {epoch}.")
        if brier < best_brier:
            best_brier, best_epoch = brier, epoch
            best_state = deepcopy(model.state_dict())
        print(f"Epoche {epoch:2d} | Trainings-Loss={loss:.4f} | Validierungs-Brier={brier:.4f}", flush=True)

    model.load_state_dict(best_state)
    pairs = validation_predictions(model, validation)
    _, probabilities = pooled_predictions(pairs)
    edges = np.concatenate([boundary_pixels(y, valid) for _, y, valid in val_scenes])
    print(f"Beste Epoche nach Validierungs-Brier: {best_epoch}")
    for day, (day_labels, day_probabilities) in zip(VALIDATION_DAYS, pairs):
        print_metrics(day, day_labels, day_probabilities)
    print_metrics("LogReg / Validierung gesamt", labels, baseline_prob)
    print_metrics("Residual-CNN / Validierung gesamt", labels, probabilities)
    if edges.any():
        print_metrics("LogReg / nahe der CLM-Klassengrenze", labels[edges], baseline_prob[edges])
        print_metrics("Residual-CNN / nahe der CLM-Klassengrenze", labels[edges], probabilities[edges])

    output = model_dir / "residual_cnn.pt"
    temporary = output.with_suffix(".pt.tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "mean": torch.from_numpy(scaler.mean_),
        "scale": torch.from_numpy(scaler.scale_),
        "best_epoch": best_epoch,
        **expected,
    }, temporary)
    temporary.replace(output)
    print(f"Modell gespeichert: {output}")


if __name__ == "__main__":
    main()
