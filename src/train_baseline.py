"""Trainiert eine pixelweise logistische Regression und wertet die Validierungstage aus."""

import argparse
from pathlib import Path

from joblib import dump
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xarray as xr


BANDS = ("VIS006", "VIS008", "IR_108", "IR_120")
TRAIN_DAYS = (
    "2020-03-10", "2020-03-16", "2020-03-24", "2020-04-04",
    "2020-04-10", "2020-04-16", "2020-04-22", "2020-04-28",
)
VALIDATION_DAYS = ("2020-05-04", "2020-05-11")
TEST_DAYS = ("2020-05-18", "2020-05-25")
THRESHOLD = 0.5
MASK_COLLECTION = "EO:EUM:DAT:MSG:CLM"
TRAINING_DAY_COUNTS = (8, 16, 32)


def training_days_for_count(count):
    if count == len(TRAIN_DAYS):
        return TRAIN_DAYS

    from collect_pairs import ADDITIONAL_DAY_COUNTS, ADDITIONAL_TRAINING_PRODUCTS

    additional_days = tuple(ADDITIONAL_TRAINING_PRODUCTS)[:ADDITIONAL_DAY_COUNTS[count]]
    days = (*TRAIN_DAYS, *additional_days)
    if len(set(days)) != count or set(days).intersection((*VALIDATION_DAYS, *TEST_DAYS)):
        raise ValueError(f"Ungueltige Auswahl fuer {count} Trainingstage.")
    return days


def training_model_dir(root, count):
    directory = root / "models"
    return directory if count == len(TRAIN_DAYS) else directory / f"train{count}"


def scene_path(data_dir, day):
    return data_dir / f"meteosat_westdeutschland_{day.replace('-', '')}T0800Z.nc"


def load_scene(data_dir, day):
    with xr.open_dataset(scene_path(data_dir, day)) as scene:
        if scene.attrs.get("mask_collection") != MASK_COLLECTION:
            raise ValueError(f"{day}: Erwartet wird die CLM-Wolkenmaske.")
        if scene.attrs.get("nominal_time_utc") != f"{day}T08:00:00Z":
            raise ValueError(f"{day}: Der Aufnahmeslot stimmt nicht mit dem Dateinamen ueberein.")

        # Eingangsdaten behalten ihre Bildform, damit das CNN dieselben Szenen laden kann.
        features = np.stack([scene[band].transpose("y", "x").values for band in BANDS])
        labels = scene["cma"].transpose("y", "x").values
        valid = scene["valid"].transpose("y", "x").values == 1

    if not valid.any():
        raise ValueError(f"{day}: Keine gueltigen Pixel.")
    if not np.isfinite(features[:, valid]).all() or not np.isin(labels[valid], [0, 1]).all():
        raise ValueError(f"{day}: Ein als gueltig markierter Pixel hat fehlende Werte oder ein ungueltiges Label.")
    return features, labels, valid


def load_pixels(data_dir, day):
    features, labels, valid = load_scene(data_dir, day)
    return features[:, valid].T, labels[valid].astype("uint8")


def print_metrics(name, labels, probabilities):
    predicted_cloud = probabilities >= THRESHOLD
    reference_cloud = labels == 1
    intersection = np.count_nonzero(predicted_cloud & reference_cloud)
    union = np.count_nonzero(predicted_cloud | reference_cloud)
    cloud_iou = f"{intersection / union:.4f}" if union else "n/a"
    brier = np.mean((probabilities - labels) ** 2)
    accuracy = np.mean(predicted_cloud == reference_cloud)
    print(
        f"{name}: Wolkenanteil={labels.mean():.1%} | Wolken-IoU={cloud_iou} | "
        f"Brier={brier:.4f} | Accuracy={accuracy:.1%} | n={labels.size}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-days", type=int, choices=TRAINING_DAY_COUNTS, default=8)
    args = parser.parse_args()
    train_days = training_days_for_count(args.training_days)
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    missing = [
        day for day in (*train_days, *VALIDATION_DAYS, *TEST_DAYS)
        if not scene_path(data_dir, day).is_file()
    ]
    if missing:
        raise SystemExit("Fehlende NetCDF-Tage: " + ", ".join(missing))

    train_scenes = [load_pixels(data_dir, day) for day in train_days]
    train_features = np.concatenate([features for features, _ in train_scenes])
    train_labels = np.concatenate([labels for _, labels in train_scenes])
    if np.unique(train_labels).size != 2:
        raise SystemExit("Das Training braucht wolkenfreie und bewoelkte Referenzpixel.")

    # Der StandardScaler lernt Mittelwerte und Skalen nur aus den Trainingstagen.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train_features, train_labels)
    print(f"Training: {len(train_days)} Tage | n={train_labels.size} | Wolkenanteil={train_labels.mean():.1%}")
    print(f"Validierung bei Schwelle {THRESHOLD}")

    validation_labels = []
    validation_probabilities = []
    for day in VALIDATION_DAYS:
        features, labels = load_pixels(data_dir, day)
        probabilities = model.predict_proba(features)[:, 1]
        print_metrics(day, labels, probabilities)
        validation_labels.append(labels)
        validation_probabilities.append(probabilities)

    print_metrics("Validierung gesamt", np.concatenate(validation_labels),
                  np.concatenate(validation_probabilities))
    print("Testtage zurueckgehalten: " + ", ".join(TEST_DAYS))

    output = training_model_dir(root, args.training_days) / "logistic_baseline.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".joblib.tmp")
    dump({
        "model": model,
        "channels": BANDS,
        "threshold": THRESHOLD,
        "train_days": train_days,
        "validation_days": VALIDATION_DAYS,
        "test_days": TEST_DAYS,
    }, temporary)
    temporary.replace(output)
    print(f"Modell gespeichert: {output}")


if __name__ == "__main__":
    main()
