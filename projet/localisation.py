"""Partie 1b : localiser les défauts sur la tôle (NEU-DET). Responsable : Alexandre Huet.

À faire : une référence sans deep learning réglée sur la validation, un détecteur (YOLO), des résultats type par
type, un seuil de confiance issu des coûts de config.py, et une seule mesure sur le test, à la fin.
"""

#lit les fichiers d'annotations .xml
import xml.etree.ElementTree as ET

#gère les chemins de fichiers
from pathlib import Path

#calculs rapides sur des tableaux de nombres
import numpy as np

#tableaux de données (lignes et colonnes, comme un tableur)
import pandas as pd

#regroupement k-means, pour trouver les formes typiques des boîtes
from sklearn.cluster import KMeans

#réglages communs (graine)
import config

#accès aux données sur le découpage commun
import donnees


#--- Étape 1 : les boîtes annotées ---

def boites_neu() -> pd.DataFrame:
    """Une ligne par boîte annotée de NEU-DET, avec la partie (train, val, test) du découpage commun.

    Colonnes : image, partie, classe, x1, y1, x2, y2 (en pixels), largeur_image, hauteur_image.
    C'est la vérité terrain dont partent la référence, le détecteur et leur évaluation.
    """

    #{nom d'image : "train", "val" ou "test"}
    parties = donnees.decoupage_neu()
    lignes, vues = [], set()

    #tous les .xml de donnees/NEU/, sous-dossiers compris, dans un ordre fixe
    for fichier in sorted((donnees.tp.DONNEES / "NEU").rglob("*.xml")):
        racine = ET.parse(fichier).getroot()

        #nom de l'image sans extension : "crazing_1.jpg" devient "crazing_1"
        image = Path(racine.findtext("filename") or fichier.stem).stem

        #une image hors du découpage (ou déjà lue, si l'archive contient des doublons) est ignorée
        if image not in parties or image in vues:
            continue
        vues.add(image)
        largeur, hauteur = float(racine.findtext("size/width")), float(racine.findtext("size/height"))

        #une image peut contenir plusieurs défauts : un <object> par défaut
        for objet in racine.iter("object"):
            bb = objet.find("bndbox")

            #coins de la boîte : (x1, y1) en haut à gauche, (x2, y2) en bas à droite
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

        #part de l'image couverte par la boîte
        surface=(boites.x2 - boites.x1) * (boites.y2 - boites.y1) / (boites.largeur_image * boites.hauteur_image),

        #largeur / hauteur : > 1 boîte plus large que haute, < 1 plus haute que large
        allongement=(boites.x2 - boites.x1) / (boites.y2 - boites.y1),
    )

    #nombre de boîtes de chaque image, par type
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


#--- Étape 2 : les formes des fenêtres glissantes (référence sans deep learning) ---

def tailles_boites(boites: pd.DataFrame) -> np.ndarray:
    """Tableau (n, 2) des largeurs et hauteurs des boîtes, en pixels."""

    #np.c_ colle les deux colonnes côte à côte : une ligne (largeur, hauteur) par boîte
    return np.c_[boites.x2 - boites.x1, boites.y2 - boites.y1]


def formes_fenetres(boites_train: pd.DataFrame, n_formes: int) -> np.ndarray:
    """Les n_formes formes (largeur, hauteur) typiques des boîtes d'entraînement, trouvées par k-means.

    Les formes sont triées de la plus petite à la plus grande.
    """

    #n_init=10 : k-means part d'un tirage au hasard, on le relance 10 fois et on garde le meilleur
    #random_state : la graine fixe, pour retrouver les mêmes formes à chaque lancement
    kmeans = KMeans(n_clusters=n_formes, n_init=10, random_state=config.GRAINE)

    #sur le logarithme des tailles : on compare les tailles par rapport (deux fois plus grand), pas par différence,
    #sinon un écart de 10 pixels pèserait autant pour une boîte de 20 pixels que pour une boîte de 150 pixels
    kmeans.fit(np.log(tailles_boites(boites_train)))

    #le centre de chaque groupe est une forme typique ; exp annule le logarithme, puis on arrondit au pixel
    formes = np.exp(kmeans.cluster_centers_).round().astype(int)

    #tri par surface (largeur x hauteur), de la plus petite à la plus grande
    return formes[np.argsort(formes.prod(axis=1))]


def iou_formes(tailles: np.ndarray, formes: np.ndarray) -> np.ndarray:
    """IoU entre chaque boîte et chaque forme, les deux étant centrées au même endroit : tableau (n_boites, n_formes).

    Mesure seulement si la forme convient (taille et allongement), pas si elle est bien placée.
    """

    #[:, None] et [None, :] : toutes les boîtes contre toutes les formes d'un coup, sans boucle
    #surface commune des deux rectangles centrés au même point
    inter = (np.minimum(tailles[:, None, 0], formes[None, :, 0])
             * np.minimum(tailles[:, None, 1], formes[None, :, 1]))

    #surface couverte par l'un ou l'autre
    union = tailles.prod(axis=1)[:, None] + formes.prod(axis=1)[None, :] - inter
    return inter / union


def couverture_formes(boites: pd.DataFrame, formes: np.ndarray) -> dict:
    """Dans quelle mesure les formes couvrent les boîtes : pour chaque boîte, on garde la forme qui lui va le mieux."""

    #meilleure IoU de chaque boîte parmi toutes les formes
    meilleure = iou_formes(tailles_boites(boites), formes).max(axis=1)

    #IoU >= 0.5 : le seuil habituel pour dire qu'une boîte est trouvée
    return {"iou_moyenne": round(float(meilleure.mean()), 3),
            "boites_bien_couvertes_%": round(float((meilleure >= 0.5).mean() * 100), 1)}


def lancer(entrainer: bool) -> dict:
    """Recharge les poids de projet/modeles/ (ou réentraîne si entrainer) et renvoie les résultats sur le test."""
    print("   pas encore faite")
    return {}
