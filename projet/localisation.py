"""Partie 1b : localiser les défauts sur la tôle (NEU-DET). Responsable : Alexandre Huet.

À faire : une référence sans deep learning réglée sur la validation, un détecteur (YOLO), des résultats type par
type, un seuil de confiance issu des coûts de config.py, et une seule mesure sur le test, à la fin.
"""

#lit les fichiers d'annotations .xml
import xml.etree.ElementTree as ET

#mesure la durée des calculs
import time

#garde en mémoire le résultat d'une fonction, pour ne pas le recalculer à chaque appel
from functools import lru_cache

#toutes les combinaisons de plusieurs listes de réglages
from itertools import product

#sauvegarde et rechargement du modèle retenu
import joblib

#gère les chemins de fichiers
from pathlib import Path

#redimensionnement rapide des images (OpenCV)
import cv2

#calculs rapides sur des tableaux de nombres
import numpy as np

#tableaux de données (lignes et colonnes, comme un tableur)
import pandas as pd

#ouverture des images
from PIL import Image

#descripteurs de texture : HOG (directions des contours) et LBP (motifs de texture)
from skimage.feature import hog, local_binary_pattern

#regroupement k-means, pour trouver les formes typiques des boîtes
from sklearn.cluster import KMeans

#enchaîne plusieurs traitements en un seul modèle (mise à l'échelle puis SVM)
from sklearn.pipeline import make_pipeline

#met chaque nombre de l'empreinte à la même échelle (moyenne 0, écart-type 1)
from sklearn.preprocessing import StandardScaler

#SVM linéaire : le classifieur de la référence
from sklearn.svm import LinearSVC

#réglages communs (graine)
import config

#accès aux données sur le découpage commun
import donnees


#Étape 1 : les boîtes annotées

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


#Étape 2 : les formes des fenêtres glissantes (référence sans deep learning)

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


#Étape 3 : l'empreinte de chaque fenêtre (HOG + LBP)

#chaque morceau d'image est ramené à ce carré avant le HOG, pour que toutes les empreintes aient la même longueur
TAILLE_HOG = 64

#LBP à deux échelles : (voisins, rayon). 8 voisins à 1 pixel pour le grain fin, 16 voisins à 2 pixels pour le grain plus large
ECHELLES_LBP = ((8, 1), (16, 2))


@lru_cache(maxsize=1)
def chemins_images() -> dict:
    """{nom d'image : chemin du fichier}, calculé une seule fois."""

    #rglob cherche dans tous les sous-dossiers de donnees/NEU/
    return {p.stem: p for p in (donnees.tp.DONNEES / "NEU").rglob("*.jpg")}


def lire_image(image: str) -> np.ndarray:
    """Image NEU-DET en niveaux de gris : tableau (hauteur, largeur) d'entiers de 0 (noir) à 255 (blanc)."""

    #convert("L") : niveaux de gris, une seule valeur par pixel
    return np.asarray(Image.open(chemins_images()[image]).convert("L"))


def empreintes(image: np.ndarray, boites: np.ndarray) -> np.ndarray:
    """Empreinte de chaque boîte (x1, y1, x2, y2) d'une image : tableau (n_boites, longueur de l'empreinte).

    L'empreinte met bout à bout :
    - le HOG du morceau ramené à TAILLE_HOG x TAILLE_HOG : dans quelles directions vont les contours ;
    - un histogramme LBP par échelle, calculé sur le morceau à sa taille réelle : quels motifs de texture il contient ;
    - la luminosité moyenne et le contraste du morceau ;
    - la largeur et la hauteur du morceau (en logarithme), car le redimensionnement du HOG les fait disparaître.
    """

    #le LBP est calculé une seule fois sur toute l'image, puis découpé pour chaque boîte : bien plus rapide
    #method="uniform" regroupe les motifs rares : P + 2 valeurs possibles par pixel
    cartes_lbp = [(local_binary_pattern(image, p, r, method="uniform").astype(int), p + 2) for p, r in ECHELLES_LBP]
    hauteur, largeur = image.shape
    sortie = []
    for x1, y1, x2, y2 in np.asarray(boites, dtype=float).round().astype(int):

        #on reste dans l'image et on garde au moins 2 pixels dans chaque sens
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(max(x2, x1 + 2), largeur), min(max(y2, y1 + 2), hauteur)
        morceau = image[y1:y2, x1:x2]

        #HOG : 9 directions, cellules de 16 x 16 pixels, normalisées par blocs de 2 x 2 cellules
        carre = cv2.resize(morceau, (TAILLE_HOG, TAILLE_HOG), interpolation=cv2.INTER_AREA)
        partie_hog = hog(carre, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

        #LBP : proportion de chaque motif dans le morceau (la somme vaut 1, quelle que soit la taille du morceau)
        parties_lbp = [np.bincount(carte[y1:y2, x1:x2].ravel(), minlength=n) / morceau.size for carte, n in cartes_lbp]

        #luminosité moyenne et contraste, ramenés entre 0 et 1
        intensite = [morceau.mean() / 255, morceau.std() / 255]

        #taille du morceau en logarithme, comme pour les formes de l'étape 2
        taille = [np.log(x2 - x1), np.log(y2 - y1)]
        sortie.append(np.concatenate([partie_hog, *parties_lbp, intensite, taille]))
    return np.array(sortie, dtype=np.float32)


#Étape 4 : les exemples d'entraînement (défauts et fond)

#une fenêtre avance d'un quart de sa largeur (ou de sa hauteur) à chaque pas
PAS_RELATIF = 0.25

#IoU minimale avec une vraie boîte pour qu'une fenêtre serve d'exemple de ce défaut
SEUIL_DEFAUT = 0.5

#part maximale de la fenêtre couverte par les vraies boîtes pour qu'elle serve d'exemple de fond (tôle saine)
#(pas l'IoU : une petite fenêtre posée au milieu d'un grand défaut a une IoU faible, mais ce n'est pas du fond)
COUVERTURE_MAX_FOND = 0.1

#nombre de fenêtres de fond tirées au hasard dans chaque image
N_FOND_PAR_IMAGE = 20

#nombre maximal de fenêtres gardées autour de chaque vraie boîte, en plus de la boîte elle-même
N_DEFAUT_PAR_BOITE = 10

#étiquette des fenêtres sans défaut
FOND = "fond"


def fenetres(formes: np.ndarray, largeur: int = 200, hauteur: int = 200, pas_relatif: float = PAS_RELATIF) -> np.ndarray:
    """Toutes les positions de chaque forme sur une image : tableau (n_fenetres, 4) de boîtes (x1, y1, x2, y2)."""
    liste = []
    for w, h in formes:

        #une forme plus grande que l'image est ramenée à la taille de l'image
        w, h = min(w, largeur), min(h, hauteur)

        #le pas dépend de la forme : petit pour les petites fenêtres, grand pour les grandes
        pas_x, pas_y = max(1, round(w * pas_relatif)), max(1, round(h * pas_relatif))
        xs = np.arange(0, largeur - w + 1, pas_x)
        ys = np.arange(0, hauteur - h + 1, pas_y)

        #on ajoute la dernière position, collée au bord droit ou bas, pour couvrir toute l'image
        xs = np.unique(np.append(xs, largeur - w))
        ys = np.unique(np.append(ys, hauteur - h))

        #toutes les combinaisons (x, y) : une fenêtre par position
        gx, gy = np.meshgrid(xs, ys)
        liste.append(np.c_[gx.ravel(), gy.ravel(), gx.ravel() + w, gy.ravel() + h])
    return np.vstack(liste).astype(float)


def aire(boites: np.ndarray) -> np.ndarray:
    """Surface de chaque boîte (x1, y1, x2, y2), en pixels."""
    return (boites[:, 2] - boites[:, 0]) * (boites[:, 3] - boites[:, 1])


def intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Surface commune entre chaque boîte de a (n, 4) et chaque boîte de b (m, 4) : tableau (n, m)."""

    #coins du rectangle commun : le plus à droite des bords gauches, le plus à gauche des bords droits, etc.
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    #si les boîtes ne se touchent pas, la largeur ou la hauteur commune est négative : on la ramène à 0
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre chaque boîte de a (n, 4) et chaque boîte de b (m, 4), à leur vraie place : tableau (n, m)."""
    inter = intersection(a, b)

    #surface commune / surface couverte par l'une ou l'autre
    return inter / (aire(a)[:, None] + aire(b)[None, :] - inter)


def part_dans(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Part de chaque boîte de a qui se trouve à l'intérieur de chaque boîte de b : tableau (n, m), de 0 à 1."""
    return intersection(a, b) / aire(a)[:, None]


def part_couverte(boites: np.ndarray, vraies: np.ndarray, largeur: int, hauteur: int) -> np.ndarray:
    """Part (de 0 à 1) de la surface de chaque boîte qui se trouve dans au moins une vraie boîte."""

    #masque de l'image : 1 sur les pixels qui sont dans une vraie boîte, 0 ailleurs
    masque = np.zeros((hauteur, largeur))
    for x1, y1, x2, y2 in np.asarray(vraies).round().astype(int):
        masque[y1:y2, x1:x2] = 1

    #image intégrale : chaque case contient la somme du masque au-dessus et à gauche d'elle
    #(une ligne et une colonne de zéros en plus, pour que la formule marche aussi au bord)
    integrale = np.pad(masque.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    #somme du masque dans chaque boîte en 4 lectures, quelle que soit sa taille
    x1, y1, x2, y2 = np.asarray(boites).round().astype(int).T
    somme = integrale[y2, x2] - integrale[y1, x2] - integrale[y2, x1] + integrale[y1, x1]
    return somme / ((x2 - x1) * (y2 - y1))


def choisir_exemples(vraies: np.ndarray, classes: list, candidates: np.ndarray, largeur: int, hauteur: int,
                     rng) -> tuple:
    """Choisit, dans une image, les fenêtres d'exemple et leur étiquette.

    - Défaut : chaque vraie boîte, plus au plus N_DEFAUT_PAR_BOITE fenêtres qui la recouvrent avec une IoU d'au
      moins SEUIL_DEFAUT (et dont c'est la vraie boîte la plus proche), avec le type de cette boîte.
    - Fond : au plus N_FOND_PAR_IMAGE fenêtres dont au plus COUVERTURE_MAX_FOND de la surface est dans une vraie boîte.
    - Les autres fenêtres sont ambiguës (à cheval sur un défaut) : elles ne servent pas d'exemple.
    Renvoie (boîtes choisies (n, 4), étiquettes).
    """

    #recouvrement de chaque fenêtre avec chaque vraie boîte, puis la vraie boîte la plus proche de chaque fenêtre
    recouvrement = iou(candidates, vraies)
    plus_proche = recouvrement.argmax(axis=1)
    meilleure = recouvrement.max(axis=1)
    choisies, etiquettes = [], []
    for j, classe in enumerate(classes):

        #les fenêtres bien placées sur cette boîte, dans un ordre tiré au hasard, puis les N premières
        proches = np.flatnonzero((plus_proche == j) & (meilleure >= SEUIL_DEFAUT))
        proches = rng.permutation(proches)[:N_DEFAUT_PAR_BOITE]
        choisies += [vraies[j], *candidates[proches]]
        etiquettes += [classe] * (1 + len(proches))

    #fond : des fenêtres presque entièrement hors des vraies boîtes, tirées au hasard
    #(une image entièrement couverte de défauts n'en donne aucune)
    fond = np.flatnonzero(part_couverte(candidates, vraies, largeur, hauteur) <= COUVERTURE_MAX_FOND)
    fond = rng.choice(fond, size=min(N_FOND_PAR_IMAGE, len(fond)), replace=False)
    choisies += list(candidates[fond])
    etiquettes += [FOND] * len(fond)
    return np.array(choisies, dtype=float), etiquettes


def exemples(boites: pd.DataFrame, partie: str, formes: np.ndarray) -> tuple:
    """Empreintes et étiquettes de toutes les fenêtres d'exemple des images d'une partie ("train" pour l'entraînement).

    Renvoie (X, y) : X tableau (n, longueur de l'empreinte), y tableau des étiquettes (un type de défaut ou FOND).
    """

    #un seul générateur de hasard, avec la graine fixe : les mêmes fenêtres sont tirées à chaque lancement
    rng = np.random.default_rng(config.GRAINE)
    X, y = [], []

    #groupby trie les images par nom : l'ordre, donc le tirage, est toujours le même
    for nom, groupe in boites[boites.partie == partie].groupby("image"):
        image = lire_image(nom)
        hauteur, largeur = image.shape
        candidates = fenetres(formes, largeur, hauteur)
        choisies, etiquettes = choisir_exemples(groupe[["x1", "y1", "x2", "y2"]].values, list(groupe.classe),
                                                candidates, largeur, hauteur, rng)
        X.append(empreintes(image, choisies))
        y += etiquettes
    return np.vstack(X), np.array(y)


#Étape 5 : le SVM

#force du SVM : un petit C donne une règle plus simple, qui colle moins aux exemples d'entraînement
C_SVM = 0.01


def entrainer_svm(X: np.ndarray, y: np.ndarray, C: float = C_SVM):
    """SVM linéaire entraîné sur les empreintes X et leurs étiquettes y (6 types de défaut + FOND).

    La mise à l'échelle fait partie du modèle : ses moyennes et écarts-types sont appris sur l'entraînement
    seulement, puis appliqués tels quels à la validation et au test.
    """

    #un SVM « un contre tous » par étiquette : chacun apprend à séparer son étiquette de toutes les autres
    #max_iter : assez d'itérations pour que l'apprentissage aille au bout
    modele = make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=5000, random_state=config.GRAINE))
    return modele.fit(X, y)


def scores_svm(modele, X: np.ndarray) -> tuple:
    """Pour chaque empreinte : (étiquette prédite, score de chaque type de défaut).

    Renvoie (etiquettes (n,), scores (n, 6)) : les colonnes de scores suivent l'ordre des types de défaut du
    modèle, sans le fond. Plus un score est grand, plus le SVM est sûr que la fenêtre contient ce défaut.
    """

    #decision_function : la distance de chaque empreinte à la frontière de chaque SVM « un contre tous »
    tous = modele.decision_function(X)
    etiquettes = modele.classes_[tous.argmax(axis=1)]

    #on garde les colonnes des défauts : le fond n'a pas besoin de score, ce n'est pas une boîte à signaler
    garder = modele.classes_ != FOND
    return etiquettes, tous[:, garder]


#Étape 6 : la détection sur une image entière

#score minimal pour qu'une fenêtre devienne une boîte candidate
#volontairement bas : l'AP se calcule sur toute la liste triée par score, une boîte peu sûre en fin de liste ne la
#fait jamais baisser ; le vrai seuil de décision (signaler ou non) sera choisi à partir des coûts
SCORE_MIN = -0.5

#au-delà de cette IoU, deux boîtes du même type sont considérées comme le même défaut : on garde la meilleure
SEUIL_NMS = 0.4

#une boîte dont plus de cette part de la surface est dans une boîte meilleure du même type est aussi supprimée
#(une petite fenêtre au milieu d'une grande détection a une IoU faible avec elle, mais c'est le même défaut)
SEUIL_INCLUSION = 0.7

#colonnes du tableau des détections
COLONNES_DETECTIONS = ["image", "classe", "score", "x1", "y1", "x2", "y2"]


def nms(boites: np.ndarray, scores: np.ndarray, seuil: float = SEUIL_NMS,
        seuil_inclusion: float = SEUIL_INCLUSION) -> np.ndarray:
    """Suppression des non-maxima : indices des boîtes gardées, de la plus sûre à la moins sûre.

    On garde la boîte au meilleur score, on supprime celles qui la recouvrent à plus de seuil (IoU) ou dont plus de
    seuil_inclusion de la surface est à l'intérieur d'elle, et on recommence avec la meilleure des boîtes restantes.
    """

    #indices des boîtes, du meilleur score au moins bon
    restantes = np.argsort(-scores)
    gardees = []
    while len(restantes):
        meilleure = restantes[0]
        gardees.append(meilleure)
        autres = boites[restantes[1:]]

        #recouvrement de la meilleure avec toutes les autres
        recouvrement = iou(boites[[meilleure]], autres)[0]

        #part de chaque autre boîte qui se trouve à l'intérieur de la meilleure
        dedans = part_dans(autres, boites[[meilleure]])[:, 0]

        #on ne garde que les boîtes qui touchent peu la meilleure et ne sont pas presque entièrement dedans
        restantes = restantes[1:][(recouvrement <= seuil) & (dedans <= seuil_inclusion)]
    return np.array(gardees, dtype=int)


def scores_image(image: np.ndarray, modele, formes: np.ndarray) -> tuple:
    """Fait glisser toutes les fenêtres sur l'image et renvoie (fenêtres (n, 4), scores des 6 types (n, 6)).

    C'est la partie lente (les empreintes) : elle ne dépend ni de SCORE_MIN ni de SEUIL_NMS, ce qui permet de
    régler ces deux seuils sans la refaire.
    """
    hauteur, largeur = image.shape
    candidates = fenetres(formes, largeur, hauteur)
    _, scores = scores_svm(modele, empreintes(image, candidates))
    return candidates, scores


def boites_finales(candidates: np.ndarray, scores: np.ndarray, types: np.ndarray, score_min: float = SCORE_MIN,
                   seuil_nms: float = SEUIL_NMS, seuil_inclusion: float = SEUIL_INCLUSION) -> pd.DataFrame:
    """Transforme les scores des fenêtres en boîtes détectées : un type par fenêtre, un seuil, puis la NMS par type."""

    #chaque fenêtre prend le type de défaut au meilleur score, et ce score devient sa confiance
    meilleur_type = scores.argmax(axis=1)
    confiance = scores.max(axis=1)
    lignes = []
    for k, classe in enumerate(types):

        #les fenêtres de ce type assez sûres, puis la NMS entre elles seulement
        #(deux défauts de types différents peuvent se chevaucher, ils ne s'effacent pas l'un l'autre)
        indices = np.flatnonzero((meilleur_type == k) & (confiance > score_min))
        for i in indices[nms(candidates[indices], confiance[indices], seuil_nms, seuil_inclusion)]:
            x1, y1, x2, y2 = candidates[i]
            lignes.append({"classe": classe, "score": float(confiance[i]), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return pd.DataFrame(lignes, columns=COLONNES_DETECTIONS[1:])


def detecter(boites: pd.DataFrame, partie: str, modele, formes: np.ndarray, score_min: float = SCORE_MIN,
             seuil_nms: float = SEUIL_NMS, seuil_inclusion: float = SEUIL_INCLUSION) -> pd.DataFrame:
    """Détections de la référence sur toutes les images d'une partie : une ligne par boîte détectée."""

    #les types de défaut, dans l'ordre des colonnes de scores_svm
    types = modele.classes_[modele.classes_ != FOND]
    resultats = []
    for nom in sorted(boites[boites.partie == partie].image.unique()):
        candidates, scores = scores_image(lire_image(nom), modele, formes)
        detections = boites_finales(candidates, scores, types, score_min, seuil_nms, seuil_inclusion)
        resultats.append(detections.assign(image=nom))
    return pd.concat(resultats, ignore_index=True)[COLONNES_DETECTIONS]


#Étape 7 : la mesure (AP par type et mAP à IoU 0,5)

#IoU minimale entre une détection et une vraie boîte du même type pour que la détection compte comme juste
SEUIL_IOU_JUSTE = 0.5

#les quatre colonnes des coordonnées d'une boîte
COORDS = ["x1", "y1", "x2", "y2"]


def apparier(detections: pd.DataFrame, vraies: pd.DataFrame, classe: str, seuil: float = SEUIL_IOU_JUSTE) -> tuple:
    """Pour un type de défaut : (juste ou non pour chaque détection, de la plus sûre à la moins sûre ; nombre de vraies boîtes).

    Une détection est juste si sa meilleure vraie boîte du même type, dans la même image, la recouvre avec une IoU
    d'au moins seuil et n'a pas déjà été trouvée par une détection plus sûre. Un doublon compte donc comme une erreur.
    """

    #détections de ce type, de la plus sûre à la moins sûre (kind="stable" : en cas d'égalité, l'ordre ne change pas)
    d = detections[detections.classe == classe].sort_values("score", ascending=False, kind="stable")
    v = vraies[vraies.classe == classe]

    #vraies boîtes de chaque image, et pour chacune un drapeau « déjà trouvée »
    par_image = {nom: g[COORDS].values for nom, g in v.groupby("image")}
    deja_trouvee = {nom: np.zeros(len(b), dtype=bool) for nom, b in par_image.items()}
    justes = np.zeros(len(d), dtype=bool)
    for k, (nom, boite) in enumerate(zip(d.image, d[COORDS].values)):

        #une détection dans une image sans vraie boîte de ce type est forcément fausse
        if nom not in par_image:
            continue
        recouvrement = iou(boite[None, :], par_image[nom])[0]
        j = recouvrement.argmax()
        if recouvrement[j] >= seuil and not deja_trouvee[nom][j]:
            justes[k] = True
            deja_trouvee[nom][j] = True
    return justes, len(v)


def precision_rappel(justes: np.ndarray, n_vraies: int) -> tuple:
    """Précision et rappel après chaque détection, en les prenant de la plus sûre à la moins sûre."""

    #nombre de détections justes (vrais positifs) et fausses (faux positifs) cumulé au fil de la liste
    vrais_positifs = np.cumsum(justes)
    faux_positifs = np.cumsum(~justes)

    #rappel : part des vraies boîtes trouvées ; précision : part des détections qui sont justes
    rappel = vrais_positifs / max(n_vraies, 1)
    precision = vrais_positifs / np.maximum(vrais_positifs + faux_positifs, 1)
    return precision, rappel


def aire_sous_courbe(precision: np.ndarray, rappel: np.ndarray) -> float:
    """AP : aire sous la courbe précision-rappel (méthode Pascal VOC, tous les points), entre 0 et 1."""

    #on ajoute les deux bouts de la courbe : rappel 0 au début, rappel 1 (précision 0) à la fin
    r = np.concatenate([[0.0], rappel, [1.0]])
    p = np.concatenate([[0.0], precision, [0.0]])

    #précision rendue décroissante : à chaque rappel, la meilleure précision atteignable en allant plus loin
    p = np.flip(np.maximum.accumulate(np.flip(p)))

    #somme des rectangles là où le rappel augmente
    i = np.flatnonzero(r[1:] != r[:-1])
    return float(np.sum((r[i + 1] - r[i]) * p[i + 1]))


def evaluer(detections: pd.DataFrame, vraies: pd.DataFrame) -> pd.DataFrame:
    """Tableau type par type : vraies boîtes, détections, détections justes, rappel maximal et AP à IoU 0,5.

    La moyenne de la colonne AP50 est le mAP50. La même fonction sert pour la référence et pour YOLO.
    """
    lignes = []
    for classe in sorted(vraies.classe.unique()):
        justes, n_vraies = apparier(detections, vraies, classe)
        precision, rappel = precision_rappel(justes, n_vraies)
        lignes.append({"classe": classe, "vraies": n_vraies, "detections": len(justes), "justes": int(justes.sum()),
                       "rappel_max": float(rappel[-1]) if len(rappel) else 0.0,
                       "AP50": aire_sous_courbe(precision, rappel)})
    return pd.DataFrame(lignes)


#Étape 8 : le réglage de la référence sur la validation

#valeurs essayées pour chaque réglage : toutes les combinaisons sont mesurées sur la validation
GRILLE = {
    "n_formes": (6, 8, 10),
    "C": (0.001, 0.01, 0.1),
    "seuil_nms": (0.3, 0.4, 0.5),
    "seuil_inclusion": (0.5, 0.7, 1.0),
}


def regler_reference(boites: pd.DataFrame) -> tuple:
    """Essaie toutes les combinaisons de GRILLE et garde celle qui a le meilleur mAP50 sur la validation.

    Le test n'est jamais utilisé ici. Renvoie (meilleurs réglages, tableau de tous les essais trié du meilleur au pire).
    """
    train = boites[boites.partie == "train"]
    val = boites[boites.partie == "val"]
    noms_val = sorted(val.image.unique())
    essais = []
    for n_formes in GRILLE["n_formes"]:
        debut = time.perf_counter()
        formes = formes_fenetres(train, n_formes)

        #les exemples d'entraînement dépendent des formes : on les refait pour chaque nombre de formes
        X, y = exemples(boites, "train", formes)

        #fenêtres et empreintes de chaque image de validation : la partie lente, faite une seule fois par nombre de
        #formes, puis réutilisée pour toutes les valeurs de C et des seuils
        fenetres_val, empreintes_val = {}, {}
        for nom in noms_val:
            image = lire_image(nom)
            fenetres_val[nom] = fenetres(formes, image.shape[1], image.shape[0])
            empreintes_val[nom] = empreintes(image, fenetres_val[nom])
        for C in GRILLE["C"]:
            modele = entrainer_svm(X, y, C)
            types = modele.classes_[modele.classes_ != FOND]
            scores_val = {nom: scores_svm(modele, empreintes_val[nom])[1] for nom in noms_val}
            for seuil_nms, seuil_inclusion in product(GRILLE["seuil_nms"], GRILLE["seuil_inclusion"]):
                detections = pd.concat([boites_finales(fenetres_val[nom], scores_val[nom], types, SCORE_MIN, seuil_nms,
                                                       seuil_inclusion).assign(image=nom) for nom in noms_val],
                                       ignore_index=True)
                tableau = evaluer(detections, val)
                essais.append({"n_formes": n_formes, "C": C, "seuil_nms": seuil_nms, "seuil_inclusion": seuil_inclusion,
                               "mAP50": tableau.AP50.mean(), "boites_par_image": len(detections) / len(noms_val),
                               **{f"AP50_{c}": ap for c, ap in zip(tableau.classe, tableau.AP50)}})
        print(f"   réglage : {n_formes} formes essayées en {time.perf_counter() - debut:.0f} s")
    essais = pd.DataFrame(essais).sort_values("mAP50", ascending=False, ignore_index=True)

    #la meilleure ligne, avec des types Python simples (int, float) pour pouvoir l'écrire en JSON
    meilleure = essais.iloc[0]
    reglages = {"n_formes": int(meilleure.n_formes), "C": float(meilleure.C),
                "seuil_nms": float(meilleure.seuil_nms), "seuil_inclusion": float(meilleure.seuil_inclusion)}
    return reglages, essais


#Étape 9 : la sauvegarde du modèle retenu et la commande du pipeline

#modèle retenu : versionné, pour que le pipeline reparte de là sans réentraîner
FICHIER_REFERENCE = config.MODELES / "localisation_reference.joblib"

#tous les essais du réglage sur la validation : versionné, il sert au rapport
FICHIER_REGLAGE = config.MODELES / "localisation_reglage_reference.csv"


def entrainer_reference(boites: pd.DataFrame) -> dict:
    """Règle la référence sur la validation, l'entraîne avec les meilleurs réglages et la sauvegarde."""
    reglages, essais = regler_reference(boites)

    #le modèle final : les meilleurs réglages, entraîné sur l'entraînement seulement
    formes = formes_fenetres(boites[boites.partie == "train"], reglages["n_formes"])
    X, y = exemples(boites, "train", formes)
    reference = {"modele": entrainer_svm(X, y, reglages["C"]), "formes": formes, "reglages": reglages}

    #sauvegarde du modèle et du tableau des essais dans projet/modeles/
    config.MODELES.mkdir(exist_ok=True)
    joblib.dump(reference, FICHIER_REFERENCE)
    essais.to_csv(FICHIER_REGLAGE, index=False)
    return reference


def lancer(entrainer: bool) -> dict:
    """Recharge la référence de projet/modeles/ (ou la règle et la réentraîne si entrainer) et renvoie ses résultats.

    Pour l'instant, seulement sur la validation : le test ne sera mesuré qu'une fois, à la fin, quand la référence et
    YOLO auront été comparés et le seuil de décision choisi.
    """
    boites = boites_neu()
    if entrainer or not FICHIER_REFERENCE.exists():
        print("   réglage et entraînement de la référence (plusieurs minutes)")
        reference = entrainer_reference(boites)
    else:
        reference = joblib.load(FICHIER_REFERENCE)
    reglages = reference["reglages"]

    #détections de la référence sur la validation, avec ses réglages retenus, puis la mesure
    detections = detecter(boites, "val", reference["modele"], reference["formes"], SCORE_MIN, reglages["seuil_nms"],
                          reglages["seuil_inclusion"])
    tableau = evaluer(detections, boites[boites.partie == "val"])
    print(f"   référence, validation : mAP50 = {tableau.AP50.mean():.3f}")

    #résultats sous forme de types Python simples, pour le fichier sorties/resultats.json
    return {"reference": {"reglages": reglages,
                          "validation": {"mAP50": round(float(tableau.AP50.mean()), 4),
                                         "AP50_par_type": {c: round(float(a), 4) for c, a in zip(tableau.classe, tableau.AP50)}}}}
