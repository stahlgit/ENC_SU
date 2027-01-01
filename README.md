# Predikcia nájmu bytov v Juhomoravskom kraji

Semestrálny projekt z predmetu ENC-SU (Strojové učenie). Z inzerátov zo Sreality, iDNES a Bezrealitky odhadujeme mesačný nájom bytu. Celý postup je v jednom notebooku: [src/notebooks/02_projekt.ipynb](src/notebooks/02_projekt.ipynb).

## Spustenie

```sh
uv sync                                                 # prostredie v .venv
python src/utils/pull.py --data src/data/bids-data      # dáta zo servera, vypýta si tímové heslo
uv run pytest                                           # kontrola pravidiel čistenia a modelov
```

Potom otvor notebook vo VS Code, vyber kernel `.venv/bin/python` a spusti všetky bunky. Trvá to asi minútu a pol, najdlhšie ladenie.

## Štruktúra

Každý krok notebooku je jedna funkcia:

| Funkcia | Modul | Čo robí |
| --- | --- | --- |
| `load_data` | [data.py](src/enc_su/data.py) | načíta inzeráty z SQLite a cenovú mapu MF |
| `clean` | [cleaning.py](src/enc_su/cleaning.py) | skryté chýbajúce hodnoty, neplatné riadky, duplicity, poloha |
| `split_data` | [dataset.py](src/enc_su/dataset.py) | tréning a test po celých budovách, predspracovanie príznakov |
| `explore` | [explore.py](src/enc_su/explore.py) | štatistiky a grafy trénovacích dát |
| `find_segments` | [segments.py](src/enc_su/segments.py) | K-means, hierarchické zhlukovanie, DBSCAN, PCA |
| `compare_regressors`, `tune`, `evaluate`, `predict_rent` | [regression.py](src/enc_su/regression.py) | porovnanie, ladenie, test a použitie regresných modelov |
| `compare_classifiers` | [classification.py](src/enc_su/classification.py) | lacný / bežný / drahý byt |

Spoločné nastavenia sú v [config.py](src/enc_su/config.py), vzhľad grafov a tabuliek v [plots.py](src/enc_su/plots.py). Podrobný prieskum surových dát je v [01_nacitanie_a_prieskum.ipynb](src/notebooks/01_nacitanie_a_prieskum.ipynb).

## Dáta

Priečinok `src/data` nie je v gite, má stovky MB. Výsledky v notebooku sú zo snímky databázy z 18. 11. 2026; po stiahnutí novších dát sa čísla zmenia a slovné závery v notebooku treba skontrolovať.
