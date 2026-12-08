"""Trainiert ein kleines CNN fuer Wolkensegmentierung auf den Tagen der Baseline."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_baseline import (
    BANDS, TEST_DAYS, THRESHOLD, TRAINING_DAY_COUNTS, VALIDATION_DAYS, load_scene, print_metrics,
    training_days_for_count, training_model_dir,
)


class CloudCNN(nn.Sequential):
    """Gibt einen Logit pro Pixel aus, ohne die Bildaufloesung zu aendern."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(len(BANDS), 16, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )


def normalize_features(features, mean, scale):
    normalized = (features - mean[:, None, None]) / scale[:, None, None]
    return np.where(np.isfinite(normalized), normalized, 0).astype("float32")


def boundary_pixels(labels, valid):
    # Bis zu zwei Raster-Schritte von Pixeln der jeweils anderen Klasse.
    near_clear = binary_dilation(valid & (labels == 0), iterations=2)
    near_cloud = binary_dilation(valid & (labels == 1), iterations=2)
    return (valid & near_clear & near_cloud)[valid]


def scene_tensors(scenes, mean, scale):
    features = np.stack([normalize_features(x, mean, scale) for x, _, _ in scenes])
    masks = np.stack([valid for _, _, valid in scenes])
    labels = np.stack([np.where(valid, y, 0) for _, y, valid in scenes]).astype("float32")
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(labels), torch.from_numpy(masks))


def train_epoch(model, batches, optimizer, loss_fn):
    model.train()
    loss_total = 0.0
    pixel_count = 0
    for features, labels, valid in batches:
        optimizer.zero_grad()
        logits = model(features).squeeze(1)
        loss = loss_fn(logits[valid], labels[valid])
        loss.backward()
        optimizer.step()
        count = int(valid.sum())
        loss_total += loss.item() * count
        pixel_count += count
    return loss_total / pixel_count


@torch.inference_mode()
def validation_predictions(model, dataset):
    model.eval()
    results = []
    for features, labels, valid in dataset:
        probabilities = model(features.unsqueeze(0))[0, 0].sigmoid()
        results.append((labels[valid].numpy(), probabilities[valid].numpy()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25, help="Epochen (Standard: 25)")
    parser.add_argument("--training-days", type=int, choices=TRAINING_DAY_COUNTS, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs muss positiv sein.")

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    root = Path(__file__).resolve().parents[1]
    train_days = training_days_for_count(args.training_days)
    train_scenes = [load_scene(root / "data", day) for day in train_days]
    val_scenes = [load_scene(root / "data", day) for day in VALIDATION_DAYS]
    print(f"Training: {len(train_days)} Tage", flush=True)

    # Wie bei der logistischen Regression stammen die Statistiken nur vom Training.
    train_pixels = np.concatenate([features[:, valid].T for features, _, valid in train_scenes])
    scaler = StandardScaler().fit(train_pixels)
    train = scene_tensors(train_scenes, scaler.mean_, scaler.scale_)
    validation = scene_tensors(val_scenes, scaler.mean_, scaler.scale_)
    batches = DataLoader(train, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))

    model = CloudCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    best_brier = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, batches, optimizer, loss_fn)
        validation_pairs = validation_predictions(model, validation)
        labels_by_day, probabilities_by_day = zip(*validation_pairs)
        errors = np.concatenate(probabilities_by_day) - np.concatenate(labels_by_day)
        brier = float(np.mean(errors ** 2))
        if not np.isfinite(loss) or not np.isfinite(brier):
            raise RuntimeError(f"Nicht endlicher Loss oder Brier-Score in Epoche {epoch}.")
        if brier < best_brier:
            best_brier, best_epoch = brier, epoch
            best_state = deepcopy(model.state_dict())
        print(f"Epoche {epoch:2d} | Trainings-Loss={loss:.4f} | Validierungs-Brier={brier:.4f}", flush=True)

    model.load_state_dict(best_state)
    print(f"Beste Epoche nach Validierungs-Brier: {best_epoch} | Schwelle={THRESHOLD}")
    validation_pairs = validation_predictions(model, validation)
    for day, (labels, probabilities) in zip(VALIDATION_DAYS, validation_pairs):
        print_metrics(day, labels, probabilities)
    labels_by_day, probabilities_by_day = zip(*validation_pairs)
    labels = np.concatenate(labels_by_day)
    probabilities = np.concatenate(probabilities_by_day)
    print_metrics("Validierung gesamt", labels, probabilities)
    edges = np.concatenate([boundary_pixels(y, valid) for _, y, valid in val_scenes])
    if edges.any():
        print_metrics("CNN / nahe der CLM-Klassengrenze", labels[edges], probabilities[edges])
    print("Testtage zurueckgehalten: " + ", ".join(TEST_DAYS))

    output = training_model_dir(root, args.training_days) / "cloud_cnn.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "mean": torch.from_numpy(scaler.mean_),
        "scale": torch.from_numpy(scaler.scale_),
        "channels": BANDS,
        "threshold": THRESHOLD,
        "train_days": train_days,
        "validation_days": VALIDATION_DAYS,
        "test_days": TEST_DAYS,
        "best_epoch": best_epoch,
    }, temporary)
    temporary.replace(output)
    print(f"Modell gespeichert: {output}")


if __name__ == "__main__":
    main()
