from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.colors import ListedColormap

root = Path(__file__).resolve().parents[1]
path = root / "data" / "meteosat_westdeutschland_20200324T0800Z.nc"

with xr.open_dataset(path) as scene:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    image = axes[0].imshow(scene["VIS006"].values, cmap="gray")
    axes[0].set_title("SEVIRI VIS006")
    fig.colorbar(image, ax=axes[0], label="Reflexion (%)")

    mask = scene["cma"].where(scene["valid"] == 1)
    colors = ListedColormap(["#176078", "#f7f5eb"]).with_extremes(bad="#a4596b")
    axes[1].imshow(mask.values, cmap=colors, vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("CLM: Blau = frei, Hell = bewölkt")

    for ax in axes:
        ax.set_axis_off()
    plt.show()