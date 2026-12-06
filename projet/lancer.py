"""Commande unique du projet : relance tout, des données jusqu'aux résultats sur le test.

    uv run python projet/lancer.py                          # repart des poids sauvegardés dans projet/modeles/
    uv run python projet/lancer.py --entrainer              # refait aussi les entraînements (long)
    uv run python projet/lancer.py --seulement pompes       # une seule partie, pendant la mise au point
"""
import argparse
import json
import time

import classification
import config
import defauts_rares
import localisation
import pompes

# Ordre d'exécution : les défauts rares viennent après l'inspection, dont ils reprennent les modèles.
PARTIES = {
    "classification": classification,
    "localisation": localisation,
    "defauts_rares": defauts_rares,
    "pompes": pompes,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--entrainer", action="store_true", help="refaire les entraînements au lieu de recharger les poids")
    parser.add_argument("--seulement", choices=list(PARTIES), nargs="+", help="ne lancer que ces parties")
    args = parser.parse_args()

    config.SORTIES.mkdir(exist_ok=True)
    resultats = {}
    debut = time.perf_counter()
    for nom, partie in PARTIES.items():
        if args.seulement and nom not in args.seulement:
            continue
        print(f"== {nom}")
        t0 = time.perf_counter()
        resultats[nom] = partie.lancer(entrainer=args.entrainer)
        print(f"   {time.perf_counter() - t0:.0f} s")

    # Tous les résultats dans un seul fichier, pour le rapport et pour vérifier qu'ils viennent d'une exécution.
    fichier = config.SORTIES / "resultats.json"
    fichier.write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Terminé en {(time.perf_counter() - debut) / 60:.1f} min. Résultats : {fichier}")


if __name__ == "__main__":
    main()
