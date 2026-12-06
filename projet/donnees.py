"""Accès aux données, partagé par toutes les parties.

Le découpage de NEU-DET est défini une seule fois ici (tp.decoupage_neu), pour que la classification, la
détection et les défauts rares soient mesurées sur les mêmes images de validation et de test.
"""
import sys
from pathlib import Path

import config

# outils/tp_utils.py (fourni par le cours, à ne pas modifier) est à la racine du dépôt.
sys.path.insert(0, str(config.RACINE / "outils"))
import tp_utils as tp  # noqa: E402


def decoupage_neu() -> dict:
    """{nom d'image : "train", "val" ou "test"}, le même pour tout le projet."""
    return tp.decoupage_neu(n_test_par_classe=config.NEU_N_TEST_PAR_CLASSE,
                            n_val_par_classe=config.NEU_N_VAL_PAR_CLASSE, graine=config.GRAINE)


def images_neu(n_train_par_classe: int = 180):
    """Images pour la classification, sur le découpage commun.

    Renvoie (images_train, y_train, images_val, y_val, images_test, y_test, noms_classes).
    Avec 300 images par classe, 100 en test et 20 en validation, 180 par classe = tout l'entraînement.
    """
    return tp.charger_neu(n_train_par_classe=n_train_par_classe, n_test_par_classe=config.NEU_N_TEST_PAR_CLASSE,
                          n_val_par_classe=config.NEU_N_VAL_PAR_CLASSE, graine=config.GRAINE)


def jeu_yolo_neu(dossier_cible: Path) -> Path:
    """Jeu de détection au format YOLO, sur le découpage commun. Renvoie le fichier de configuration.

    dossier_cible doit être vide, pour ne pas mélanger avec un ancien jeu.
    """
    return tp.voc_vers_yolo(tp.DONNEES / "NEU", dossier_cible, list(tp.NEU_CLASSES), graine=config.GRAINE,
                            parties=decoupage_neu())


def capteurs_skab() -> dict:
    """SKAB, téléchargé au premier appel : {"anomaly-free": df, "valve1": [df, ...], "valve2": [...], "other": [...]}."""
    return tp.charger_skab()
