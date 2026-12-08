"""Laedt CLM/SEVIRI-Paare und ruft prepare_pair.py fuer jeden Tag auf."""

import argparse
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile


EUMDAC_COMMAND = (sys.executable, "-u", "-c", "from eumdac.cli import cli; raise SystemExit(cli())")


PRODUCTS = {
    "2020-04-10": (
        "MSG4-SEVI-MSG15-0100-NA-20200410081242.925000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200410080000.000000000Z-NA",
    ),
    "2020-04-16": (
        "MSG4-SEVI-MSG15-0100-NA-20200416081242.915000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200416080000.000000000Z-NA",
    ),
    "2020-04-22": (
        "MSG4-SEVI-MSG15-0100-NA-20200422081242.922000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200422080000.000000000Z-NA",
    ),
    "2020-04-28": (
        "MSG4-SEVI-MSG15-0100-NA-20200428081243.693000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200428080000.000000000Z-NA",
    ),
    "2020-05-04": (
        "MSG4-SEVI-MSG15-0100-NA-20200504081243.652000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200504080000.000000000Z-NA",
    ),
    "2020-05-11": (
        "MSG4-SEVI-MSG15-0100-NA-20200511081242.729000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200511080000.000000000Z-NA",
    ),
    "2020-05-18": (
        "MSG4-SEVI-MSG15-0100-NA-20200518081242.380000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200518080000.000000000Z-NA",
    ),
    "2020-05-25": (
        "MSG4-SEVI-MSG15-0100-NA-20200525081243.145000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200525080000.000000000Z-NA",
    ),
}


ADDITIONAL_TRAINING_PRODUCTS = {
    # Erste acht zusaetzliche Trainingstage (8 -> 16).
    "2020-03-13": (
        "MSG4-SEVI-MSG15-0100-NA-20200313081243.289000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200313080000.000000000Z-NA",
    ),
    "2020-03-27": (
        "MSG4-SEVI-MSG15-0100-NA-20200327081242.200000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200327080000.000000000Z-NA",
    ),
    "2020-04-13": (
        "MSG4-SEVI-MSG15-0100-NA-20200413081242.556000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200413080000.000000000Z-NA",
    ),
    "2020-04-25": (
        "MSG4-SEVI-MSG15-0100-NA-20200425081242.844000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200425080000.000000000Z-NA",
    ),
    "2020-05-07": (
        "MSG4-SEVI-MSG15-0100-NA-20200507081242.338000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200507080000.000000000Z-NA",
    ),
    "2020-05-28": (
        "MSG4-SEVI-MSG15-0100-NA-20200528081242.263000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200528080000.000000000Z-NA",
    ),
    "2020-06-06": (
        "MSG4-SEVI-MSG15-0100-NA-20200606081243.081000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200606080000.000000000Z-NA",
    ),
    "2020-06-20": (
        "MSG4-SEVI-MSG15-0100-NA-20200620081243.195000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200620080000.000000000Z-NA",
    ),
    # Zweite Etappe mit 16 weiteren Trainingstagen (16 -> 32).
    "2020-03-12": (
        "MSG4-SEVI-MSG15-0100-NA-20200312081244.240000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200312080000.000000000Z-NA",
    ),
    "2020-03-19": (
        "MSG4-SEVI-MSG15-0100-NA-20200319081242.758000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200319080000.000000000Z-NA",
    ),
    "2020-03-21": (
        "MSG4-SEVI-MSG15-0100-NA-20200321081243.080000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200321080000.000000000Z-NA",
    ),
    "2020-03-30": (
        "MSG4-SEVI-MSG15-0100-NA-20200330081242.966000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200330080000.000000000Z-NA",
    ),
    "2020-04-02": (
        "MSG4-SEVI-MSG15-0100-NA-20200402081242.938000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200402080000.000000000Z-NA",
    ),
    "2020-04-07": (
        "MSG4-SEVI-MSG15-0100-NA-20200407081243.187000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200407080000.000000000Z-NA",
    ),
    "2020-04-19": (
        "MSG4-SEVI-MSG15-0100-NA-20200419081243.119000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200419080000.000000000Z-NA",
    ),
    "2020-04-30": (
        "MSG4-SEVI-MSG15-0100-NA-20200430081243.387000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200430080000.000000000Z-NA",
    ),
    "2020-05-02": (
        "MSG4-SEVI-MSG15-0100-NA-20200502081243.645000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200502080000.000000000Z-NA",
    ),
    "2020-05-09": (
        "MSG4-SEVI-MSG15-0100-NA-20200509081243.555000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200509080000.000000000Z-NA",
    ),
    "2020-05-15": (
        "MSG4-SEVI-MSG15-0100-NA-20200515081243.325000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200515080000.000000000Z-NA",
    ),
    "2020-05-30": (
        "MSG4-SEVI-MSG15-0100-NA-20200530081243.021000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200530080000.000000000Z-NA",
    ),
    "2020-06-01": (
        "MSG4-SEVI-MSG15-0100-NA-20200601081243.264000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200601080000.000000000Z-NA",
    ),
    "2020-06-12": (
        "MSG4-SEVI-MSG15-0100-NA-20200612081243.096000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200612080000.000000000Z-NA",
    ),
    "2020-06-15": (
        "MSG4-SEVI-MSG15-0100-NA-20200615081243.298000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200615080000.000000000Z-NA",
    ),
    "2020-06-27": (
        "MSG4-SEVI-MSG15-0100-NA-20200627081242.336000000Z-NA",
        "MSG4-SEVI-MSGCLMK-0100-0100-20200627080000.000000000Z-NA",
    ),
}

ADDITIONAL_DAY_COUNTS = {16: 8, 32: 24}


def run_step(command, label, timeout, *, interactive=False):
    print(f"{label} (maximal {timeout} s)", flush=True)
    try:
        stdin = None if interactive else subprocess.DEVNULL
        subprocess.run(command, stdin=stdin, check=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Zeitlimit nach {timeout} s erreicht: {label}") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{label}: fehlgeschlagen (Exitcode {exc.returncode}).") from exc


def download(collection, product, suffix, folder, timeout):
    filename = product + suffix
    existing = [path for path in folder.rglob(filename) if path.is_file() and path.stat().st_size]
    if existing:
        print(f"Vorhanden: {filename}", flush=True)
        return

    # Die Datei erst nach einem erfolgreichen Download in den Tagesordner verschieben.
    with tempfile.TemporaryDirectory(prefix=".download-", dir=folder.parent) as directory:
        run_step(
            [
                *EUMDAC_COMMAND,
                "download", "--yes", "-c", f"EO:EUM:DAT:MSG:{collection}",
                "-p", product, "--entry", filename, "-o", directory,
            ],
            f"Download {folder.name} / {collection} / {filename}",
            timeout,
        )
        matches = list(Path(directory).rglob(filename))
        if len(matches) != 1 or matches[0].stat().st_size == 0:
            raise RuntimeError(f"Datei nach dem Download nicht gefunden oder leer: {filename}")
        size = matches[0].stat().st_size
        matches[0].replace(folder / filename)
        print(f"Gespeichert: {filename} ({size / 1_000_000:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    products_by_day = {**PRODUCTS, **ADDITIONAL_TRAINING_PRODUCTS}
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--day", choices=sorted(products_by_day), help="Nur diesen Tag verarbeiten.")
    scope.add_argument("--training-days", type=int, choices=ADDITIONAL_DAY_COUNTS,
                       help="Fehlende Paare fuer insgesamt 16 oder 32 Trainingstage sammeln.")
    parser.add_argument("--login", action="store_true", help="Vor dem Download bei EUMETSAT anmelden.")
    parser.add_argument("--download-timeout", type=int, default=900, metavar="SEKUNDEN",
                        help="Zeitlimit pro Rohdatei (Standard: 900 Sekunden).")
    args = parser.parse_args()
    if args.download_timeout <= 0:
        parser.error("--download-timeout muss positiv sein.")
    src = Path(__file__).resolve().parent
    data = src.parent / "data"
    if find_spec("eumdac") is None:
        parser.exit(1, "EUMDAC fehlt. Installiere es mit: python -m pip install eumdac==4.0.0\n")
    if args.login:
        if not sys.stdin.isatty():
            parser.error("--login bitte direkt in einem interaktiven Terminal starten.")
        run_step([*EUMDAC_COMMAND, "auth", "--interactive"], "EUMETSAT-Anmeldung", 300,
                 interactive=True)

    if args.day:
        days = [args.day]
    elif args.training_days:
        days = list(ADDITIONAL_TRAINING_PRODUCTS)[:ADDITIONAL_DAY_COUNTS[args.training_days]]
        print(f"Erweiterung auf {args.training_days} Trainingstage: {len(days)} zusaetzliche Paare.", flush=True)
    else:
        days = list(PRODUCTS)
    for day in days:
        print(f"\n--- {day} ---", flush=True)
        folder = data / "raw" / day
        folder.mkdir(parents=True, exist_ok=True)
        image, mask = products_by_day[day]
        download("HRSEVIRI", image, ".nat", folder, args.download_timeout)
        download("CLM", mask, ".grb", folder, args.download_timeout)
        run_step(
            [sys.executable, "-u", str(src / "prepare_pair.py"), "--raw-dir", str(folder)],
            f"NetCDF erzeugen / {day}",
            300,
        )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc

