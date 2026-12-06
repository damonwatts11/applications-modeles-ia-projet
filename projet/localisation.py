"""Partie 1b : localiser les défauts sur la tôle (NEU-DET). Responsable : Alexandre Huet.

À faire : une référence sans deep learning réglée sur la validation, un détecteur (YOLO), des résultats type par
type, un seuil de confiance issu des coûts de config.py, et une seule mesure sur le test, à la fin.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

import donnees


# --- Étape 1 : les boîtes annotées --------------------------------------------------------------------

def boites_neu() -> pd.DataFrame:
    """Une ligne par boîte annotée de NEU-DET, avec la partie (train, val, test) du découpage commun.

    Colonnes : image, partie, classe, x1, y1, x2, y2 (en pixels), largeur_image, hauteur_image.
    C'est la vérité terrain dont partent la référence, le détecteur et leur évaluation.
    """
    parties = donnees.decoupage_neu()
    lignes, vues = [], set()
    for fichier in sorted((donnees.tp.DONNEES / "NEU").rglob("*.xml")):
        racine = ET.parse(fichier).getroot()
        image = Path(racine.findtext("filename") or fichier.stem).stem
        # Une image hors du découpage (ou déjà lue, si l'archive contient des doublons) est ignorée.
        if image not in parties or image in vues:
            continue
        vues.add(image)
        largeur, hauteur = float(racine.findtext("size/width")), float(racine.findtext("size/height"))
        for objet in racine.iter("object"):
            bb = objet.find("bndbox")
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            lignes.append({"image": image, "partie": parties[image], "classe": objet.findtext("name").strip(),
                           "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                           "largeur_image": largeur, "hauteur_image": hauteur})
    return pd.DataFrame(lignes)


def decrire_boites(boites: pd.DataFrame) -> pd.DataFrame:
    """Résumé par type de défaut : nombre de boîtes par image, taille et forme des boîtes.

    À appeler sur l'entraînement seulement : les choix de la référence (tailles de fenêtres, etc.) ne doivent
    rien devoir à la validation ni au test.
    """
    b = boites.assign(
        surface=(boites.x2 - boites.x1) * (boites.y2 - boites.y1)
        / (boites.largeur_image * boites.hauteur_image),  # part de l'image couverte par la boîte
        allongement=(boites.x2 - boites.x1) / (boites.y2 - boites.y1),  # > 1 : boîte plus large que haute
    )
    par_image = b.groupby(["classe", "image"]).size()
    resume = pd.DataFrame({
        "images": par_image.groupby("classe").size(),
        "boites": b.groupby("classe").size(),
        "boites_par_image_moy": par_image.groupby("classe").mean().round(2),
        "boites_par_image_max": par_image.groupby("classe").max(),
        "surface_mediane_%": (b.groupby("classe").surface.median() * 100).round(1),
        "boites_sur_plus_de_la_moitie_%": (b.groupby("classe").surface.apply(lambda s: (s > 0.5).mean()) * 100).round(0),
        "allongement_median": b.groupby("classe").allongement.median().round(2),
    })
    return resume


def lancer(entrainer: bool) -> dict:
    """Recharge les poids de projet/modeles/ (ou réentraîne si entrainer) et renvoie les résultats sur le test."""
    print("   pas encore faite")
    return {}
