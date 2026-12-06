"""Réglages communs du pipeline : chemins, graine, découpage des données et hypothèses de coût.

Toutes les parties lisent leurs réglages ici, pour qu'un seul fichier décrive les choix de l'étude.
"""
from pathlib import Path

# --- Chemins ---------------------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parent.parent  # racine du dépôt
PROJET = RACINE / "projet"
MODELES = PROJET / "modeles"  # poids des modèles retenus : versionnés, le pipeline repart de là
SORTIES = RACINE / "sorties"  # résultats : non versionnés, régénérés à chaque lancement

# --- Reproductibilité ------------------------------------------------------------------------------
GRAINE = 0

# --- Découpage commun de NEU-DET (tp.decoupage_neu) --------------------------------------------------
# Les mêmes valeurs partout : classification, détection et défauts rares sont mesurées sur le même test.
NEU_N_TEST_PAR_CLASSE = 100
NEU_N_VAL_PAR_CLASSE = 20

# --- Défauts rares -----------------------------------------------------------------------------------
# Un seul type est réduit, et seulement dans l'entraînement : la validation et le test gardent toutes leurs images.
DEFAUT_RARE = None  # à choisir parmi tp.NEU_CLASSES, par exemple "crazing"
N_IMAGES_DEFAUT_RARE = 15

# --- Hypothèses de coût ------------------------------------------------------------------------------
# À fixer ensemble et à justifier dans le rapport : les seuils de décision en découlent.
COUT_DEFAUT_NON_VU = None  # en euros : une tôle défectueuse livrée au client
COUT_FAUSSE_ALERTE_TOLE = None  # en euros : une tôle saine écartée ou revérifiée à la main
COUT_PANNE_NON_VUE = None  # en euros : une panne de pompe non anticipée (arrêt, réparation)
COUT_FAUSSE_ALERTE_POMPE = None  # en euros : une intervention inutile sur une pompe
