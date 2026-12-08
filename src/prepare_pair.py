"""Bringt eine Meteosat-Szene und ihre CLM-Maske auf das bestehende Projektraster."""

import argparse
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from satpy import Scene
import xarray as xr


BANDS = ("VIS006", "VIS008", "IR_108", "IR_120")
MISSING = np.uint8(255)


def find_input(folder, pattern):
    matches = sorted(folder.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(f"{folder}: Genau eine Datei {pattern} erwartet, {len(matches)} gefunden.")
    return str(matches[0])


def nearest_indices(axis, positions):
    """Findet den naechsten Rastermittelpunkt, auch auf fallenden Achsen."""
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    if not np.allclose(np.diff(axis), step, rtol=0, atol=1.0):
        raise ValueError("Die Quellachse hat keinen gleichmaessigen Pixelabstand.")
    indices = np.rint((positions - axis[0]) / step).astype(int)
    if np.any((indices < 0) | (indices >= len(axis))):
        raise ValueError("Der Zielausschnitt liegt teilweise ausserhalb des Quellrasters.")
    return indices


def sample_grid(data, target_crs, grid_x, grid_y):
    area = data.attrs["area"]
    transform = Transformer.from_crs(target_crs, area.crs, always_xy=True)
    source_x, source_y = transform.transform(grid_x, grid_y)
    if not (np.isfinite(source_x).all() and np.isfinite(source_y).all()):
        raise ValueError("Der Zielausschnitt ist im Quellraster nicht vollstaendig sichtbar.")

    x_axis, y_axis = area.get_proj_vectors()
    cols = nearest_indices(x_axis, source_x)
    rows = nearest_indices(y_axis, source_y)
    c0, r0 = int(cols.min()), int(rows.min())
    window = data.isel(x=slice(c0, int(cols.max()) + 1), y=slice(r0, int(rows.max()) + 1))
    values = window.transpose("y", "x").values[rows - r0, cols - c0]
    distance = np.hypot(source_x - x_axis[cols], source_y - y_axis[rows])
    return values, float(distance.max())


def binary_cloud_mask(raw):
    finite = np.isfinite(raw)
    if not np.isin(raw[finite], [0, 1, 2, 3]).all():
        raise ValueError("Unerwartete CLM-Rohwerte. Erwartet sind die Codes 0 bis 3.")
    labels = np.full(raw.shape, MISSING, dtype="uint8")
    labels[(raw == 0) | (raw == 1)] = 0
    labels[raw == 2] = 1
    return labels


def prepare_pair(image, reference, template_path):
    image.load(list(BANDS))
    reference.load(["cloud_mask"])
    platform = image[BANDS[0]].attrs["platform_name"]
    if image.start_time != reference.start_time or platform != reference["cloud_mask"].attrs["platform_name"]:
        raise ValueError("Aufnahmeslot oder Satellit der beiden Dateien stimmt nicht ueberein.")

    # Das erste NetCDF legt die Pixelzentren fuer alle spaeteren Szenen fest.
    with xr.open_dataset(template_path) as template:
        result = template[["crs"]].assign_coords(
            longitude=template["longitude"], latitude=template["latitude"]
        ).load()
    target_crs = CRS.from_cf(result["crs"].attrs)
    grid_x, grid_y = np.meshgrid(result.x.values, result.y.values)
    result.attrs = {
        "Conventions": "CF-1.10",
        "nominal_time_utc": image.start_time.isoformat() + "Z",
        "platform_name": platform,
        "image_collection": "EO:EUM:DAT:MSG:HRSEVIRI",
        "mask_collection": "EO:EUM:DAT:MSG:CLM",
    }

    valid = np.ones(grid_x.shape, dtype=bool)
    band_distances = []
    for name in BANDS:
        band = image[name]
        values, distance = sample_grid(band, target_crs, grid_x, grid_y)
        result[name] = (
            ("y", "x"), values.astype("float32"),
            {"units": band.attrs["units"], "grid_mapping": "crs"},
        )
        valid &= np.isfinite(values)
        band_distances.append(distance)

    raw, distance = sample_grid(reference["cloud_mask"], target_crs, grid_x, grid_y)
    labels = binary_cloud_mask(raw)
    valid &= labels != MISSING
    if not valid.any():
        raise ValueError("Der Ausschnitt enthaelt keine gueltigen Bild-Masken-Paare.")
    result["cma"] = (
        ("y", "x"), labels,
        {"standard_name": "cloud_binary_mask", "flag_values": np.array([0, 1], dtype="uint8"),
         "flag_meanings": "cloud_free cloudy", "grid_mapping": "crs"},
    )
    result["valid"] = (("y", "x"), valid.astype("uint8"), {"grid_mapping": "crs"})
    result.attrs["max_seviri_pixel_center_distance_m_in_projection"] = max(band_distances)
    result.attrs["max_clm_pixel_center_distance_m_in_projection"] = distance
    return result


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=data / "raw" / "2020-03-10")
    args = parser.parse_args()
    image_path = find_input(args.raw_dir, "*MSG15*.nat")
    mask_path = find_input(args.raw_dir, "*MSGCLMK*.grb")
    image = Scene(reader="seviri_l1b_native", filenames=[image_path])
    reference = Scene(reader="seviri_l2_grib", filenames=[mask_path])
    result = prepare_pair(image, reference, data / "meteosat_westdeutschland.nc")
    result.attrs.update(source_image=Path(image_path).name, source_mask=Path(mask_path).name)

    stamp = image.start_time.strftime("%Y%m%dT%H%MZ")
    output = data / f"meteosat_westdeutschland_{stamp}.nc"
    temporary = output.with_suffix(".nc.tmp")
    encoding = {name: {"zlib": True} for name in (*BANDS, "cma", "valid")}
    encoding["cma"]["_FillValue"] = MISSING
    result.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(output)

    valid = result["valid"].values.astype(bool)
    labels = result["cma"].values
    print(f"Datei: {output}")
    print(f"Raster: {result.sizes['y']} Zeilen x {result.sizes['x']} Spalten")
    print(f"Wolkenfrei: {np.count_nonzero(valid & (labels == 0))}")
    print(f"Bewoelkt:   {np.count_nonzero(valid & (labels == 1))}")
    print(f"Ungueltig:  {np.count_nonzero(~valid)}")
    print(f"Maximaler Zuordnungsabstand CLM (Projektion): "
          f"{result.attrs['max_clm_pixel_center_distance_m_in_projection']:.2f} m")


if __name__ == "__main__":
    main()
