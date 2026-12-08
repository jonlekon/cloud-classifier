"""Vergleicht zwei gespeicherte Modelle auf den zurueckgehaltenen Aufnahmetagen."""

from pathlib import Path

from joblib import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch

from train_baseline import (
    BANDS, TEST_DAYS, THRESHOLD, TRAIN_DAYS, VALIDATION_DAYS, load_scene, print_metrics,
)
from train_cnn import CloudCNN, normalize_features


MODEL_NAMES = ("Logistische Regression", "CNN")
MASK_COLORS = ("#176078", "#f7f5eb")
ERROR_COLORS = ("#f0f0f0", "#d34b28", "#3b57ba")
MISSING_COLOR = "#747474"


def load_models(model_dir):
    baseline = load(model_dir / "logistic_baseline.joblib")
    cnn = torch.load(model_dir / "cloud_cnn.pt", map_location="cpu", weights_only=True)
    expected = {
        "channels": BANDS, "threshold": THRESHOLD,
        "train_days": TRAIN_DAYS, "validation_days": VALIDATION_DAYS, "test_days": TEST_DAYS,
    }
    for key, value in expected.items():
        if baseline[key] != value or cnn[key] != value:
            raise ValueError(f"Die gespeicherten Modelle stimmen bei {key} nicht mit dem Projekt ueberein.")

    model = CloudCNN()
    model.load_state_dict(cnn["state_dict"])
    model.eval()
    return baseline["model"], model, cnn["mean"].numpy(), cnn["scale"].numpy()


@torch.inference_mode()
def predict(features, valid, baseline, cnn, mean, scale):
    logistic = np.full(valid.shape, np.nan)
    logistic[valid] = baseline.predict_proba(features[:, valid].T)[:, 1]
    standardized = normalize_features(features, mean, scale)
    neural = cnn(torch.from_numpy(standardized).unsqueeze(0))[0, 0].sigmoid().numpy()
    return logistic, np.where(valid, neural, np.nan)


def error_map(labels, probability, valid):
    cloud = probability >= THRESHOLD
    errors = np.where(valid, 0.0, np.nan)
    errors[valid & (labels == 0) & cloud] = 1
    errors[valid & (labels == 1) & ~cloud] = 2
    return errors


def print_error_example(features, labels, probabilities, errors):
    # Beispiel aus dem haeufigeren CNN-Fehlertyp, gewaehlt nach Vorhersagesicherheit.
    counts = [np.count_nonzero(errors == code) for code in (1, 2)]
    if not any(counts):
        print("CNN: kein Fehlpixel gegenueber der CLM-Referenz.")
        return None

    code = int(np.argmax(counts)) + 1
    confidence = probabilities[1] if code == 1 else 1 - probabilities[1]
    row, col = np.unravel_index(np.argmax(np.where(errors == code, confidence, -np.inf)), errors.shape)
    print(
        f"Markiertes CNN-Fehlpixel (0-basiert): Zeile={row}, Spalte={col} | "
        f"CLM={int(labels[row, col])} | p(LogReg)={probabilities[0][row, col]:.3f} | "
        f"p(CNN)={probabilities[1][row, col]:.3f}"
    )
    print(f"  VIS006={features[0, row, col]:.1f} % | IR_108={features[2, row, col]:.1f} K")
    return row, col


def plot_day(day, features, labels, valid, probabilities, errors, example, path):
    mask_cmap = ListedColormap(MASK_COLORS).with_extremes(bad=MISSING_COLOR)
    error_cmap = ListedColormap(ERROR_COLORS).with_extremes(bad=MISSING_COLOR)
    probability_cmap = matplotlib.colormaps["viridis"].with_extremes(bad=MISSING_COLOR)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.8), layout="constrained")
    fig.suptitle(f"Wolkensegmentierung · Westdeutschland · {day} · 08:00 UTC", fontweight="bold")
    visible = axes[0, 0].imshow(features[0], cmap="gray", interpolation="nearest")
    infrared = axes[0, 1].imshow(features[2], cmap="gray_r", interpolation="nearest")
    fig.colorbar(visible, ax=axes[0, 0], label="Reflexion (%)", shrink=0.74)
    fig.colorbar(infrared, ax=axes[0, 1], label="Helligkeitstemperatur (K)", shrink=0.74)
    axes[0, 0].set_title("SEVIRI VIS006")
    axes[0, 1].set_title("SEVIRI IR 10,8 µm")
    axes[0, 2].imshow(np.where(valid, labels, np.nan), cmap=mask_cmap,
                      vmin=0, vmax=1, interpolation="nearest")
    axes[0, 2].set_title("CLM-Referenz")

    for row, name, probability, differences in zip(axes[1:], MODEL_NAMES, probabilities, errors):
        row[0].imshow(np.where(valid, probability >= THRESHOLD, np.nan), cmap=mask_cmap,
                      vmin=0, vmax=1, interpolation="nearest")
        probability_image = row[1].imshow(probability, cmap=probability_cmap, vmin=0, vmax=1,
                                          interpolation="nearest")
        row[2].imshow(differences, cmap=error_cmap, vmin=0, vmax=2, interpolation="nearest")
        row[0].set_title(f"{name} · Maske")
        row[1].set_title(f"{name} · P(Wolke)")
        row[2].set_title(f"{name} · Fehler")
    fig.colorbar(probability_image, ax=axes[1:, 1], ticks=[0, 0.5, 1], shrink=0.8)

    for ax in axes.flat:
        ax.set_axis_off()
        if example is not None:
            row, col = example
            ax.scatter(col, row, s=90, facecolors="none", edgecolors="#131313", linewidths=2.2)
            ax.scatter(col, row, s=90, facecolors="none", edgecolors="white", linewidths=1)

    legend = [
        Patch(facecolor=MASK_COLORS[0], label="Wolkenfrei"),
        Patch(facecolor=MASK_COLORS[1], edgecolor="#bbbbbb", label="Bewölkt"),
        Patch(facecolor=ERROR_COLORS[1], label="Falscher Wolkenalarm"),
        Patch(facecolor=ERROR_COLORS[2], label="Übersehene Wolke"),
    ]
    if not valid.all():
        legend.append(Patch(facecolor=MISSING_COLOR, label="Ungültig"))
    fig.legend(handles=legend, ncol=len(legend), loc="outside lower center", frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    root = Path(__file__).resolve().parents[1]
    models = load_models(root / "models")
    output_dir = root / "results"
    output_dir.mkdir(exist_ok=True)
    all_labels = []
    all_probabilities = {name: [] for name in MODEL_NAMES}

    for day in TEST_DAYS:
        features, labels, valid = load_scene(root / "data", day)
        probabilities = predict(features, valid, *models)
        errors = [error_map(labels, probability, valid) for probability in probabilities]
        print(f"\n--- Testtag {day} ---")
        all_labels.append(labels[valid])
        for name, probability, differences in zip(MODEL_NAMES, probabilities, errors):
            print_metrics(name, labels[valid], probability[valid])
            false_alarms = np.count_nonzero(differences == 1)
            missed_clouds = np.count_nonzero(differences == 2)
            print(f"  Falsche Wolkenalarme: {false_alarms} | Uebersehene Wolken: {missed_clouds}")
            all_probabilities[name].append(probability[valid])

        example = print_error_example(features, labels, probabilities, errors[1])
        plot_path = output_dir / f"test_{day}.png"
        plot_day(day, features, labels, valid, probabilities, errors, example, plot_path)
        print(f"Grafik: {plot_path}")

    print("\n--- Test gesamt ---")
    labels = np.concatenate(all_labels)
    print_metrics("Immer bewoelkt (p=1)", labels, np.ones(labels.shape))
    for name in MODEL_NAMES:
        print_metrics(name, labels, np.concatenate(all_probabilities[name]))


if __name__ == "__main__":
    main()
