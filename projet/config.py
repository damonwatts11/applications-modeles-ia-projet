"""Réglages communs du pipeline : chemins, graine, découpage des données et hypothèses de coût.

Toutes les parties lisent leurs réglages ici, pour qu'un seul fichier décrive les choix de l'étude.
"""

#gère les chemins de fichiers
from pathlib import Path

#--- Chemins ---
#racine du dépôt : le dossier au-dessus de projet/
RACINE = Path(__file__).resolve().parent.parent

#dossier du projet : le code du pipeline et le rapport
PROJET = RACINE / "projet"

#poids des modèles retenus : versionnés, le pipeline repart de là
MODELES = PROJET / "modeles"

#résultats : non versionnés, régénérés à chaque lancement
SORTIES = RACINE / "sorties"

#--- Reproductibilité ---
#graine du hasard : les mêmes tirages, donc les mêmes résultats, à chaque lancement
GRAINE = 0

#--- Découpage commun de NEU-DET (tp.decoupage_neu) ---
#les mêmes valeurs partout : classification, détection et défauts rares sont mesurées sur le même test
#images de test par type de défaut
NEU_N_TEST_PAR_CLASSE = 100

#images de validation par type de défaut
NEU_N_VAL_PAR_CLASSE = 20

#--- Défauts rares ---
#un seul type est réduit, et seulement dans l'entraînement : la validation et le test gardent toutes leurs images
#type à réduire, à choisir parmi tp.NEU_CLASSES, par exemple "crazing"
DEFAUT_RARE = None

#nombre d'images d'entraînement gardées pour ce type
N_IMAGES_DEFAUT_RARE = 15

#--- Hypothèses de coût ---
#à fixer ensemble et à justifier dans le rapport : les seuils de décision en découlent
#en euros : une tôle défectueuse livrée au client
COUT_DEFAUT_NON_VU = None

#en euros : une tôle saine écartée ou revérifiée à la main
COUT_FAUSSE_ALERTE_TOLE = None

#en euros : une panne de pompe non anticipée (arrêt, réparation)
COUT_PANNE_NON_VUE = None

#en euros : une intervention inutile sur une pompe
COUT_FAUSSE_ALERTE_POMPE = None
