# cloud-classifier

`cloud-classifier` segmentiert Wolken auf Meteosat‑11-Aufnahmen über Westdeutschland. Aus vier Satellitenkanälen schätzt das Modell für jeden Pixel eine Wolkenwahrscheinlichkeit und erzeugt daraus eine binäre Maske. Das Projekt untersucht, ob ein CNN mit räumlichem Kontext Wolken besser erkennt als eine logistische Regression, die jeden Pixel einzeln bewertet.[^ki]

![Wolkensegmentierung über Westdeutschland am 18. Mai 2020](docs/classifier_2020_05_18.png)

*Vergleich der logistischen Regression und des CNN. Contains modified EUMETSAT Meteosat data and products (2026).*

Auf vier zusätzlichen Testtagen erreicht die logistische Regression **0,9484 Wolken-IoU** und einen **Brier-Score von 0,0270**. Sie erzielt damit in dieser Versuchsreihe bessere Ergebnisse als beide CNN-Varianten.

## Daten und Aufbereitung

Jedes Bildpaar besteht aus einer SEVIRI-Aufnahme und der CLM-Wolkenmaske von **EUMETSAT** für denselben Aufnahmeslot um **08:00 UTC**. Die Eingangsdaten sind die sichtbaren Kanäle `VIS006` und `VIS008` mit Reflexion in Prozent sowie die Infrarotkanäle `IR_108` und `IR_120` mit Helligkeitstemperatur in Kelvin.

`prepare_pair.py` prüft Satellit und Aufnahmeslot und ordnet die Pixel per Nearest Neighbor einem gemeinsamen Raster mit **86 Zeilen und 121 Spalten** zu. Die beiden CLM-Klassen für wolkenfreien Himmel über Wasser und Land werden zu Klasse `0` zusammengefasst. Ein bewölkter Pixel erhält Klasse `1`. Das NetCDF-Feld `valid` markiert Pixel mit gültigen Messwerten und gültiger Referenzklasse. Training und Auswertung berücksichtigen diese Pixel. [EUMETSAT CLM Product Guide](https://user.eumetsat.int/s3/eup-strapi-media/pdf_clm_pg_6b00d53e6b.pdf)

## Modelle

| Modell | Funktionsweise |
| --- | --- |
| **Logistische Regression** | Standardisiert die vier Kanalwerte und berechnet aus ihrer gewichteten Summe und einem Achsenabschnitt einen Logit. Die Sigmoidfunktion macht daraus die Wolkenwahrscheinlichkeit. Die Vorhersage für einen Pixel verwendet ausschließlich dessen vier Messwerte. Das Modell trainiert mit L2-Regularisierung. |
| **Kleines PyTorch-CNN** | Zwei Faltungen mit `3 × 3`-Kernen und je 16 Filtern sowie ReLU-Aktivierungen erfassen die Umgebung eines Pixels. Eine abschließende `1 × 1`-Faltung gibt einen Logit pro Pixel aus. Das Modell sieht ein `5 × 5`-Umfeld und behält die Rasterauflösung bei. |
| **Residual-CNN** | Addiert zum festgehaltenen Logit der logistischen Regression eine Korrektur aus einem kleinen CNN. Die Korrektur startet bei null. Epoche 0 entspricht dadurch der Regression und ist ein Kandidat bei der Modellauswahl. |

Die Kanalstandardisierung verwendet die Statistiken der Trainingstage. Für die CNNs kommt binäre Kreuzentropie auf gültigen Pixeln zum Einsatz. Die Epoche mit dem niedrigsten Brier-Score auf der Validierung bestimmt den gespeicherten Stand. Ab einer Wolkenwahrscheinlichkeit von 0,5 gilt der Pixel in der binären Maske als bewölkt.

## Auswertung

Die Aufteilung erfolgt nach ganzen Aufnahmetagen. Der Modellvergleich im Juni verwendet acht Trainingstage vom 10. März bis 28. April 2020 und validiert auf dem 4. und 11. Mai. Die ersten Testtage am 18. und 25. Mai dienten anschließend der Fehleranalyse und motivierten das Residual-CNN. Für den Juni-Test wurden vier zusätzliche Tage vom **3., 10., 17. und 24. Juni** vorab nach Kalenderdatum ausgewählt. Die zugehörigen Modelle waren bereits trainiert.

| Modell | Wolken-IoU ↑ | Brier-Score ↓ | Accuracy ↑ | Wolken-IoU nahe der CLM-Grenze ↑ |
| --- | ---: | ---: | ---: | ---: |
| Logistische Regression | **0,9484** | **0,0270** | **96,5 %** | **0,6429** |
| CNN | 0,8827 | 0,0541 | 92,2 % | 0,3231 |
| Residual-CNN | 0,9226 | 0,0420 | 94,8 % | 0,5025 |

Die **Wolken-IoU** misst die Überlappung der vorhergesagten und der CLM-Wolkenfläche. Der **Brier-Score** misst den mittleren quadratischen Fehler der Wahrscheinlichkeiten. Die **Accuracy** zählt alle korrekt klassifizierten Pixel. Für die Rand-IoU werden gültige Pixel innerhalb von zwei Rasterschritten zur jeweils anderen CLM-Klasse ausgewertet.

### Lernkurve auf dem 4. und 11. Mai

Alle drei Modelle wurden mit 8, 16 und 32 Trainingstagen verglichen. Jede größere Trainingsmenge enthält die Tage der vorherigen Stufe. Die beiden Validierungsszenen umfassen zusammen 20.812 gültige Pixel mit einem CLM-Wolkenanteil von 92,6 %.

| Trainingstage | Brier ↓ LogReg | Brier ↓ CNN | Brier ↓ Residual-CNN | Wolken-IoU ↑ LogReg | Wolken-IoU ↑ CNN | Wolken-IoU ↑ Residual-CNN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0,0195 | 0,0245 | 0,0111 | 0,9730 | 0,9646 | 0,9835 |
| 16 | 0,0144 | 0,0192 | 0,0144 | 0,9787 | 0,9721 | 0,9787 |
| 32 | 0,0139 | 0,0163 | 0,0135 | 0,9791 | 0,9768 | 0,9795 |

Beim einfachen CNN sinkt der Brier-Score von 8 auf 32 Tage um rund ein Drittel. Der Abstand zur Regression schrumpft auf **0,0024**. Mit 32 Tagen liegt das Residual-CNN auf diesen beiden Validierungstagen knapp vor der Regression. An der CLM-Grenze erreicht es **0,8041 IoU** gegenüber **0,8013** für die Regression und **0,7585** für das einfache CNN. Die Generalisierung der 32-Tage-Modelle ist noch offen.

### Fehlerbild

Am **18. Mai** zeigt die Wahrscheinlichkeitskarte des CNN breitere Übergänge entlang der Wolkenränder. Bei Schwelle 0,5 verschwinden mehrere schmale Streifen aus seiner Maske. Gegenüber CLM übersieht das CNN an diesem Tag **1.257 Wolkenpixel**, die Regression **268**. Das Ergebnisbild mit Eingabekanälen, Masken, Wahrscheinlichkeiten und Fehlerkarten erzeugt `evaluate_models.py` unter `results/test_2020-05-18.png`.

Der fast wolkenfreie **24. Juni** zeigt, warum Accuracy allein wenig über kleine Wolkenflächen aussagt. Alle Modelle erreichen **99,8 % Accuracy**, obwohl sie sämtliche **19 bewölkten Referenzpixel** übersehen. Die Wolken-IoU beträgt an diesem Tag **0**. Die Kennzahlen messen die Übereinstimmung mit der CLM-Referenz zur Aufnahmezeit.

## Lokal ausführen

Satelliten-Rohdateien, aufbereitete NetCDF-Dateien und Modellgewichte werden für die Experimente lokal erzeugt oder heruntergeladen. Das Repository stellt den Quellcode und die Anleitung zur Reproduktion bereit.

### Daten beziehen

Für das Grundexperiment brauchst du das Zielraster und **zwölf SEVIRI/CLM-Bildpaare**. Vier Paare kommen aus dem EUMETSAT Data Store. Die übrigen acht lädt `collect_pairs.py`. Der separate Juni-Test lädt seine vier Paare selbst über `evaluate_fresh_holdout.py --download`.

Die Befehle sind für **PowerShell** im Projektordner geschrieben. Benötigt werden Python 3.12 oder 3.13, die Skripte unter `src/` und für den Archivdownload ein EUMETSAT-Konto mit Zugriff auf die genannten Produkte. Die CPU-Version von PyTorch reicht für die Experimente. [EUMETSAT Data Store](https://data.eumetsat.int/) · [PyTorch-Installation](https://pytorch.org/get-started/locally/)

```powershell
python -m pip install "eumdac==4.0.0" "satpy==0.60.0" eccodes netCDF4 scikit-learn "matplotlib>=3.8"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

1. **Zielraster bereitstellen.** Lege die vorbereitete Datei `meteosat_westdeutschland.nc` in `data/` ab. Sie stammt aus dem separaten Beispielpaar vom 9. März. Falls du dieses Beispiel neu aufbereitest, verwende das Skript `bildpaar.py` aus dem Beispielpaket. Liegt es unter `src/`, lautet der Aufruf `python .\src\bildpaar.py --raw data/raw/zenodo --output data`. Die CMA-Labels aus dieser Datei dienen der Demonstration. Für Training und Auswertung liefern die datierten CLM-Dateien die Labels.
2. **Erste vier Tage vorbereiten.** Lade die SEVIRI-`.nat` und CLM-`.grb` vom **10., 16., 24. März und 4. April 2020** für den Slot **08:00 UTC** in jeweils einen Ordner unter `data/raw/JJJJ-MM-TT/`. Der SEVIRI-Dateiname enthält das Scanende gegen 08:12 UTC. Bei der Suche im Data Store liegt der passende Treffer im Fenster 08:00 bis vor 08:15 UTC. [SEVIRI-Aufnahmen](https://data.eumetsat.int/product/EO:EUM:DAT:MSG:HRSEVIRI) · [CLM-Wolkenmasken](https://data.eumetsat.int/product/EO:EUM:DAT:MSG:CLM)

```powershell
foreach ($tag in @("2020-03-10", "2020-03-16", "2020-03-24", "2020-04-04")) {
    python .\src\prepare_pair.py --raw-dir ".\data\raw\$tag"
    if ($LASTEXITCODE -ne 0) { break }
}
python .\src\collect_pairs.py --login
```

Der letzte Befehl lädt und verarbeitet die restlichen acht Tage für den ursprünglichen Split. Die Rohdateien landen unter `data/raw/`, die aufbereiteten NetCDF-Dateien unter `data/`.

### Modelle trainieren und auswerten

Trainiere und evaluiere die drei Modelle in dieser Reihenfolge.

```powershell
python .\src\train_baseline.py
python .\src\train_cnn.py
python .\src\train_residual_cnn.py
python .\src\evaluate_models.py
python .\src\evaluate_fresh_holdout.py --download
```

Für die Lernkurve kann `collect_pairs.py --training-days 16` oder `--training-days 32` weitere Trainingsszenen sammeln. Die drei Trainingsskripte akzeptieren dieselben Optionen und speichern die erweiterten Modelle unter `models/train16/` bzw. `models/train32/`. Die oben dokumentierte Juni-Auswertung bezieht sich auf die Modelle aus dem ursprünglichen Acht-Tage-Lauf.

## Lizenz

Die MIT-Lizenz in `LICENSE` gilt für den Python-Code in `src/`. Für die Satellitendaten, Referenzmasken und Abbildungen mit EUMETSAT-Material gelten die Bedingungen der jeweiligen EUMETSAT-Produkte. Das Verzeichnis `data/` wird über `.gitignore` von der Veröffentlichung im Repository ausgenommen. [MIT-Lizenz](https://choosealicense.com/licenses/mit/) · [Datenquellen und Nutzungsbedingungen](#datenquellen-und-nutzungsbedingungen)

## Datenquellen und Nutzungsbedingungen

| Verwendung | Anbieter und Produkt | Quelle |
| --- | --- | --- |
| Satellitenmesswerte | EUMETSAT. *High Rate SEVIRI Level 1.5 Image Data – MSG – 0 degree*. Meteosat‑11 (MSG4), Aufnahmen aus 2020. Collection-ID `EO:EUM:DAT:MSG:HRSEVIRI`. | [EUMETSAT-Katalog](https://data.eumetsat.int/product/EO:EUM:DAT:MSG:HRSEVIRI) |
| Referenzlabels | EUMETSAT. *Cloud Mask – MSG – 0 degree* (CLM). Meteosat‑11, Aufnahmen aus 2020. Collection-ID `EO:EUM:DAT:MSG:CLM`. | [EUMETSAT-Katalog](https://data.eumetsat.int/product/EO:EUM:DAT:MSG:CLM) · [Produktdokumentation](https://user.eumetsat.int/s3/eup-strapi-media/pdf_clm_pg_6b00d53e6b.pdf) |
| Erstes Beispielpaar und Zielraster | Dybbroe, A. (2020). *Meteosat SEVIRI level-1 files and NWCSAF/Geo cloud products (v2013 and v2016)* (Version 1.0.0) [Datensatz]. Zenodo. Das verwendete CMA-v2016-Produkt stammt von EUMETSAT/NWCSAF. | [doi:10.5281/zenodo.3706415](https://doi.org/10.5281/zenodo.3706415) |

Die Quellenangabe für die Vergleichsgrafik vom 18. Mai 2020 gehört direkt unter die Abbildung. Für eine Veröffentlichung im Jahr 2026 lautet sie wie folgt.

> Contains modified EUMETSAT Meteosat data and products (2026). Meteosat‑11/SEVIRI and CLM, 18 May 2020, nominal slot 08:00 UTC. Data cropped and aligned to the project grid. CLM classes recoded to a binary cloud mask.

CLM ist unter **CC BY 4.0** ausgewiesen. Gib beim Teilen EUMETSAT als Quelle, einen Lizenzlink und die Änderungen an. Hier sind das der Zuschnitt, der räumliche Abgleich und die binäre Kodierung der Maske. Für SEVIRI-Dateien gelten die Bedingungen der konkret bezogenen Produkte. EUMETSAT unterscheidet zwischen frei weitergebbaren *Core Data* und *Recommended Data* mit Einschränkungen bei der Weitergabe numerischer Originaldaten. Die Datenquellen sind hier verlinkt, damit sich die Szenen über den ursprünglichen Zugang beziehen lassen. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [EUMETSAT Data Policy, Artikel 4–6](https://www-cdn.eumetsat.int/files/2026-02/44253%20-%20Basic%20Documents.pdf#page=210)

Beim Zenodo-Beispiel weist der Datensatzeintrag CC BY 4.0 aus. Die CMA-Datei verweist in ihren Metadaten auf die EUMETSAT-Nutzungsbedingungen. [Zenodo-Datensatz](https://doi.org/10.5281/zenodo.3706415)

[^ki]: Dieses Projekt entstand mit Unterstützung von ChatGPT bei der Implementierung, Fehlersuche und Dokumentation. Ich habe die Experimente lokal ausgeführt, die Ergebnisse geprüft und die Vorhersagefehler anhand der Satellitenbilder untersucht.
