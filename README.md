# Prédiction du churn client — Telco

Prédire quels clients d'un opérateur télécom vont résilier, comprendre pourquoi, et en tirer une campagne de rétention rentable.

**Données :** [Telco Customer Churn (IBM)](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7 043 clients, 26,5 % de churn.

## Contenu

| Fichier | Rôle |
|---|---|
| `churn_analysis.ipynb` | Notebook complet, exécuté : EDA → modèles → seuil métier → interprétation → recommandations |
| `churn_analysis.html` | Le même, lisible dans un navigateur sans Python |
| `figures/` | Les 14 graphiques en PNG |
| `models/` | Le modèle retenu (pipeline scikit-learn, `joblib`) |
| `build_notebook.py` | Script qui génère le notebook (`python build_notebook.py churn_analysis.ipynb`) |
| `data/Telco-Customer-Churn.csv` | Données brutes |

## Résultats

### Modèles (jeu de test, 1 409 clients)

| Modèle | ROC-AUC | PR-AUC | Rappel* | Précision* |
|---|---|---|---|---|
| Baseline (classe majoritaire) | 0,500 | 0,265 | 0 % | — |
| **Régression logistique** | **0,846** | 0,654 | 79 % | 51 % |
| Random Forest | 0,842 | 0,650 | 76 % | 53 % |
| LightGBM | 0,845 | 0,662 | 79 % | 53 % |

\* au seuil 0,5. Les trois modèles sont équivalents (écart < écart-type en validation croisée). **La régression logistique est retenue** : même performance, plus simple, directement interprétable.

- **Courbe de gain :** contacter les 20 % de clients les plus à risque permet de toucher **50 % des futurs partants** (66 % avec le top 30 %).
- **Seuil métier** (hypothèses : action à 60 €, 35 % de succès, client sauvé = 12 mois de facture) : seuil optimal ≈ 0,46, gain net ≈ **60 k€** sur l'échantillon test, contre 30 k€ si on contacte tout le monde, avec 2,3 fois moins d'appels. Rappel 83 %, précision 50 %.

### Ce qui fait partir les clients

1. **Contrat sans engagement** : 43 % de churn, contre 11 % (1 an) et 3 % (2 ans).
2. **Faible ancienneté** : 55 % de churn chez les clients mensuels de moins de 6 mois ; le risque s'effondre après la première année.
3. **Fibre optique** : 42 % de churn (contre 19 % en DSL), même à prix comparable, ce qui laisse soupçonner un problème de prix perçu ou de qualité.
4. **Paiement par chèque électronique** : 45 % de churn, contre 15-17 % en paiement automatique.
5. **Pas de sécurité en ligne ni de support technique** : risque environ doublé.
6. Sans effet : genre, ligne téléphonique.

### Segment prioritaire

Les **clients mensuels de moins d'un an en fibre** représentent 13 % de la base, mais **un tiers des partants** (66 % de churn, ~81 €/mois).

## Recommandations

1. **Onboarding des 12 premiers mois** : appel à J+30, contrôle qualité, offre de passage en contrat 1 an à M+3.
2. **Migration vers des contrats engagés** : remise ciblée sur les clients mensuels à score élevé.
3. **Audit de l'offre fibre** : prix par rapport à la concurrence, incidents réseau, réclamations.
4. **Inciter au paiement automatique** (petite remise mensuelle).
5. **Offrir sécurité et support technique 3 à 6 mois** aux clients à risque.
6. **Industrialiser** : scoring mensuel, liste triée par risque × valeur avec les raisons principales (SHAP) pour le service client, et mesure de l'effet réel par **test A/B** avec un groupe témoin.

## Limites

- Données en coupe, sans historique, sans interactions service client ni incidents réseau.
- Hypothèses de coût illustratives, à valider avec le métier.
- Les associations ne sont pas causales (les clients fidèles choisissent peut-être le contrat 2 ans, plutôt que l'inverse).

## Reproduire

Python 3.11, puis :

```
pip install pandas==2.2.3 scikit-learn==1.6.1 numpy matplotlib seaborn lightgbm shap scipy joblib nbformat nbconvert ipykernel
python -m nbconvert --to notebook --execute --inplace churn_analysis.ipynb
```

Sur ce PC, pandas et scikit-learn sont épinglés sur ces versions parce que Smart App Control (Windows) bloque les DLL des toutes dernières versions.
