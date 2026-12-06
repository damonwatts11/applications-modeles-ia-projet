"""Accès aux données, partagé par toutes les parties.

Le découpage de NEU-DET est défini une seule fois ici (tp.decoupage_neu), pour que la classification, la
détection et les défauts rares soient mesurées sur les mêmes images de validation et de test.
"""

#permet d'ajouter un dossier à ceux où Python cherche les modules
import sys

#gère les chemins de fichiers
from pathlib import Path

#réglages communs (graine, tailles du découpage)
import config

#outils/tp_utils.py (fourni par le cours, à ne pas modifier) est à la racine du dépôt : on l'ajoute au chemin
sys.path.insert(0, str(config.RACINE / "outils"))

#fonctions fournies par l'enseignant, accessibles par tp.
import tp_utils as tp


def decoupage_neu() -> dict:
    """{nom d'image : "train", "val" ou "test"}, le même pour tout le projet."""

    #toujours les réglages de config.py, pour que chacun obtienne exactement le même découpage
    return tp.decoupage_neu(n_test_par_classe=config.NEU_N_TEST_PAR_CLASSE,
                            n_val_par_classe=config.NEU_N_VAL_PAR_CLASSE, graine=config.GRAINE)


def images_neu(n_train_par_classe: int = 180):
    """Images pour la classification, sur le découpage commun.

    Renvoie (images_train, y_train, images_val, y_val, images_test, y_test, noms_classes).
    Avec 300 images par classe, 100 en test et 20 en validation, 180 par classe = tout l'entraînement.
    """

    #mêmes réglages que decoupage_neu : la validation et le test sont les mêmes images que pour la détection
    return tp.charger_neu(n_train_par_classe=n_train_par_classe, n_test_par_classe=config.NEU_N_TEST_PAR_CLASSE,
                          n_val_par_classe=config.NEU_N_VAL_PAR_CLASSE, graine=config.GRAINE)


def jeu_yolo_neu(dossier_cible: Path) -> Path:
    """Jeu de détection au format YOLO, sur le découpage commun. Renvoie le fichier de configuration.

    dossier_cible doit être vide, pour ne pas mélanger avec un ancien jeu.
    """

    #parties=decoupage_neu() : chaque image va dans la partie du découpage commun, pas dans une partie tirée au hasard
    return tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier_cible, list(tp.NEU_CLASSES), graine=config.GRAINE,
                            parties=decoupage_neu())


def capteurs_skab() -> dict:
    """SKAB, téléchargé au premier appel : {"anomaly-free": df, "valve1": [df, ...], "valve2": [...], "other": [...]}."""
    return tp.charger_skab()
