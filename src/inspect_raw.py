from pathlib import Path

import numpy as np
from satpy import Scene

root = Path(__file__).resolve().parents[1]
folder = root / "data" / "raw" / "2020-03-10"

image_file = folder / "MSG4-SEVI-MSG15-0100-NA-20200310081244.089000000Z-NA.nat"
mask_file = folder / "MSG4-SEVI-MSGCLMK-0100-0100-20200310080000.000000000Z-NA.grb"

for path in (image_file, mask_file):
    if not path.is_file():
        raise FileNotFoundError(path)

image = Scene(reader="seviri_l1b_native", filenames=[str(image_file)])
reference = Scene(reader="seviri_l2_grib", filenames=[str(mask_file)])

bands = ["VIS006", "VIS008", "IR_108", "IR_120"]
image.load(bands)
reference.load(["cloud_mask"])

for name in bands:
    band = image[name]
    print(f"{name}: {band.shape}, Einheit {band.attrs.get('units')}")

mask = reference["cloud_mask"]
print("Wolkenmaske:", mask.shape)
print("SEVIRI-Raster:", image["VIS006"].attrs["area"].area_extent)
print("Maskenraster:", mask.attrs["area"].area_extent)

values, counts = np.unique(mask.values, return_counts=True)
print("Rohwert | Pixelanzahl")
for value, count in zip(values, counts):
    print(f"  {value:g} | {count}")