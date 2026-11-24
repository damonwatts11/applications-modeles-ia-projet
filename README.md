# Projet Usine 4.0

Inspection industrielle par apprentissage automatique, pour le module **Applications et Modèles en IA**
(ING3 option IA, CY Tech). Le projet se découpe en quatre **briques** indépendantes, chacune un notebook
[marimo](https://marimo.io) (un simple fichier `.py`) dans `projet/` :

| Brique | Fichier | Question métier | Données |
|---|---|---|---|
| 1 — Classification | `projet/brique1_classification.py` | Quel type de défaut sur cette tôle ? | NEU-DET (6 classes) |
| 2 — Localisation | `projet/brique2_localisation.py` | Où sont les défauts (boîtes englobantes) ? | NEU-DET + annotations `.xml` |
| 3 — Anomalies | `projet/brique3_anomalies.py` | La pompe fonctionne-t-elle normalement ? | SKAB (capteurs) |
| 4 — Défauts rares | `projet/brique4_defauts_rares.py` | Repérer un défaut vu très rarement | NEU-DET (déséquilibré) |

Chaque brique suit la même trame : (1) la question et les données, (2) une baseline classique,
(3) l'approche par deep learning, (4) résultats et analyse, (5) fiche de décision. Partez de
`projet/brique_modele.py` pour en créer de nouvelles.

## Installation

L'environnement est géré par **[uv](https://docs.astral.sh/uv/)**, qui installe aussi la bonne version de
Python. Une seule fois :

```bash
# Installer uv (Windows, PowerShell) :
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/damonwatts11/applications-modeles-ia-projet
cd applications-modeles-ia-projet
uv sync
```

`uv sync` crée `.venv/` avec les versions exactes de `uv.lock` (PyTorch en version CPU, suffisante ici).

## Lancer une brique

```bash
uv run marimo edit projet/brique1_classification.py
```

Le notebook s'ouvre dans le navigateur ; vos modifications sont enregistrées dans le `.py`. Les fonctions
fournies (chargement des données, affichage, cache, YOLO/SAM…) sont dans `outils/tp_utils.py` et accessibles
par `tp.` dans chaque brique.

## Données

| Données | Briques | Comment les obtenir |
|---|---|---|
| **NEU-DET** (défauts de surface d'acier) | 1, 2, 4 | Chercher « NEU-DET » sur Kaggle (compte gratuit) : prendre une version avec les images **et** les annotations `.xml`, décompresser le tout dans `donnees/NEU/` |
| **SKAB** (capteurs d'une pompe) | 3 | Téléchargé automatiquement au premier appel |

Les dossiers `donnees/`, `cache/`, `sorties/` et les poids téléchargés dans `modeles/` ne sont pas versionnés
(voir `.gitignore`).

## Rendu

Un notebook marimo ne stocke pas ses résultats (figures, tableaux) : marimo en enregistre une copie HTML dans
`projet/__marimo__/` (p. ex. `projet/__marimo__/brique1_classification.html`). **Ajoutez ces `.html` à vos
commits** — ce sont eux qui montrent ce que vous avez obtenu. Faites des commits réguliers : l'historique Git
fait partie de l'évaluation.

## Organisation

```
projet/                 les quatre briques (+ brique_modele.py, le gabarit)
outils/tp_utils.py      code fourni : chargement des données, affichage, cache, modèles (ne pas modifier)
modeles/                poids fournis et téléchargés
donnees/ cache/ sorties/   non versionnés
pyproject.toml, uv.lock, .python-version   environnement reproductible (uv)
```
