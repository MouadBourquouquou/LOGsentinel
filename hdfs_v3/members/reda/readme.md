# Étape 2, membre 6 : Reda

## Fichiers communs (fait)

- Préparer et pousser les fichiers décrits dans `hdfs_v3/data/readme.md`, les fonctions de chargement et
  `evaluate.py` adapté au F1 macro.
- `hdfs_v3/README.md` complété avec le contenu réel des fichiers.

## Random Forest

- Idée : beaucoup d'arbres entraînés chacun sur une partie des données, qui votent ensemble.
- Entraînement : RandomForestClassifier, `class_weight="balanced"`.
- Réglage sur val : nombre d'arbres, profondeur maximale.
- À rendre en plus : l'importance de chaque caractéristique.

## Chaîne finale

- Un notebook qui fait tourner toute la chaîne : modèle de détection de l'étape 1 et son seuil, lien
  trace_id simulé, diagnostic de l'étape 2, résultat affiché.
- Au début, le diagnostic utilise le Random Forest comme modèle provisoire ; à la fin, le meilleur modèle
  du classement de l'étape 2 le remplace.
- Un petit test fait à la main : quelques blocs anormaux reliés à des traces connues, avec la réponse attendue.
- Ce notebook est un test de bout en bout, pas encore le moteur temps réel de l'application.

## Fichiers de ce dossier

| Fichier | Rôle |
|---|---|
| `random_forest.ipynb` | Random Forest : réglages sur val, modèle final, importances, prédictions sur test |
| `chaine_finale.ipynb` | chaîne complète sur des exemples : détection (PCA de l'étape 1), lien trace_id simulé, diagnostic, alerte, 6 tests |
| `random_forest_hdfs_v3.joblib` | le modèle entraîné, créé par le premier notebook (ignoré par Git) |
| `reglages_val.csv`, `importances.csv`, `mesures_random_forest.json`, `figures/` | résultats du premier notebook |
| `lien_simule.csv`, `demo_chaine.csv` | table du lien simulé et résultats de la démonstration |

## Ordre pour lancer

1. `random_forest.ipynb` en entier (environ 2 minutes). Il écrit `results/random_forest_test.csv` et affiche
   la commande evaluate.py à lancer depuis le dossier hdfs_v3.
2. `chaine_finale.ipynb` en entier. Il recharge le modèle enregistré ; la dernière cellule de test doit
   afficher « Les 6 tests passent. ».

## Avant de commencer

Lire `hdfs_v3/README.md` : comment démarrer, contenu des fichiers communs, exemple de code, règles
(découpage fourni, graine 42, réglages sur val, un seul passage sur test, score avec `evaluate.py`, F1 macro).

## Ce que je rends

- un notebook par modèle dans ce dossier ;
- les prédictions sur test de chaque modèle, notées avec `evaluate.py` ;
- ce readme complété : réglages retenus, scores, temps, machine, difficultés.
