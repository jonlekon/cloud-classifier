from pathlib import Path

import numpy as np
import xarray as xr

project_root = Path(__file__).resolve().parents[1]
path = project_root / "data" / "meteosat_westdeutschland.nc"
channels = ["VIS006", "VIS008", "IR_108", "IR_120"] #sichtbare Kanäle und Infrarotkanäle

with xr.open_dataset(path) as scene:
    X = np.stack([scene[channel].values for channel in channels])
    y = scene["cma"].values
    valid = scene["valid"].values.astype(bool)

    assert X.shape[1:] == y.shape == valid.shape
    print("Eingabe (Kanäle, Zeilen, Spalten):", X.shape) # (#Kanäre, #Zeilen, #Spalten) Bilde haben 86 x 121 Pixel 
    print("Referenzmaske (Zeilen, Spalten):", y.shape)
    print("Wolkenfrei:", np.count_nonzero(valid & (y == 0))) # Anzahl der wolkenfreien Pixel
    print("Bewölkt:   ", np.count_nonzero(valid & (y == 1))) # Anzahl der bewölkten Pixel