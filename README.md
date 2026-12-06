# Projet Usine 4.0

Application au deep learning, ING3 option IA, CY Tech. Le sujet est dans [`projet/SUJET.md`](projet/SUJET.md).

L'étude porte sur deux besoins d'une aciérie :

1. **Inspection des tôles** (NEU-DET) : reconnaître le type d'un défaut de surface et le localiser, y compris
   pour un type de défaut rare (15 images d'entraînement).
2. **Maintenance des pompes** (SKAB) : détecter les anomalies de fonctionnement à partir des capteurs, assez tôt
   pour intervenir.

## Membres du groupe

| Membre | Dossier des TD |
|---|---|
| Alexandre Huet | `alexandre_huet/` |
| Daniel Mon Watts | `daniel_mon_watts/` |

## Installation

L'environnement est géré par [uv](https://docs.astral.sh/uv/), qui installe aussi la bonne version de Python.

```bash
# Installer uv (Windows, PowerShell), puis fermer et rouvrir le terminal :
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/damonwatts11/applications-modeles-ia-projet
cd applications-modeles-ia-projet
uv sync
```

Données :

- **NEU-DET** : à télécharger sur Kaggle (images et annotations `.xml`) et à placer dans `donnees/NEU/`.
- **SKAB** : téléchargé automatiquement au premier lancement (`tp.charger_skab()`).

## Lancer le pipeline

À compléter : la commande unique qui relance tout, des données jusqu'aux résultats sur le test, et sa durée
mesurée sur une machine de l'école (moins de 15 minutes à partir des poids sauvegardés).

```bash
uv run python projet/lancer.py
```

## Où sont les résultats

À compléter : poids des modèles retenus dans `projet/modeles/`, résultats dans `sorties/`, rapport dans
`projet/rapport.pdf`.

## Organisation du dépôt

```
README.md          ce fichier
projet/            le code du pipeline et rapport.pdf
prenom_nom/        les TD d'un membre (.py complétés et __marimo__/*.html)
outils/, cours/, corrige/, tp*.py, pyproject.toml, uv.lock   viennent du dépôt du cours (non modifiés)
```

Le dépôt est relié au dépôt du cours par le remote `prof` : `git pull prof main` récupère ses mises à jour.

## Usage des outils d'IA

À compléter avant le rendu (exigé par le sujet).
