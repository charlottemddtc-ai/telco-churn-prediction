"""Construit churn_analysis.ipynb à partir de cellules définies ici."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Prédiction du churn client — Telco

**Objectif :** identifier les clients qui vont résilier leur abonnement, comprendre *pourquoi*, et en déduire une action de rétention rentable.

**Données :** *Telco Customer Churn* (IBM) — 7 043 clients d'un opérateur télécom, 21 colonnes : profil démographique, services souscrits, contrat, facturation, et la cible `Churn` (le client est parti dans le mois).

**Plan**
1. Chargement et nettoyage
2. Analyse exploratoire (EDA)
3. Feature engineering
4. Modélisation : baseline, régression logistique, random forest, LightGBM
5. Choix du seuil selon le coût métier
6. Interprétation : coefficients, importance par permutation, SHAP
7. Segments à risque et recommandations
""")

code("""
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_curve, precision_recall_curve, confusion_matrix,
                             brier_score_loss)
from lightgbm import LGBMClassifier
import shap

SEED = 42
FIG = Path("figures"); FIG.mkdir(exist_ok=True)

# Palette (validée daltonisme) : bleu = clients restés, orange = churn
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe7",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})
def save(name):
    plt.savefig(FIG / f"{name}.png")
""")

md("## 1. Chargement et nettoyage")

code("""
df = pd.read_csv("data/Telco-Customer-Churn.csv")
print(df.shape)
df.head()
""")

code("""
df.info()
""")

md("""
`TotalCharges` est lu comme texte : certaines valeurs sont des espaces vides. Vérifions qui sont ces clients.
""")

code("""
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("TotalCharges manquants :", df["TotalCharges"].isna().sum())
df.loc[df["TotalCharges"].isna(), ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
""")

md("""
Les 11 valeurs manquantes correspondent toutes à des clients avec `tenure = 0` : ils viennent de s'abonner et n'ont encore rien payé. On impute donc **0** (valeur logique, pas statistique).
""")

code("""
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df["Churn"] = (df["Churn"] == "Yes").astype(int)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df = df.drop(columns="customerID")
print("Doublons :", df.duplicated().sum())
df.describe().T
""")

md("""
Les 22 lignes « dupliquées » sont conservées : une fois l'identifiant retiré, deux clients distincts peuvent avoir exactement le même profil (ex. clients récents sans internet au tarif minimum).
""")

md("## 2. Analyse exploratoire")

md("### 2.1 La cible : déséquilibre des classes")

code("""
rate = df["Churn"].mean()
counts = df["Churn"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 2.2))
ax.barh(["Restés", "Partis"], counts.values, color=[BLUE, ORANGE], height=0.55)
for i, v in enumerate(counts.values):
    ax.text(v + 60, i, f"{v:,} ({v/len(df):.1%})".replace(",", " "), va="center", color=INK)
ax.set_xlim(0, counts.max() * 1.25); ax.grid(axis="y", visible=False)
ax.set_title(f"Taux de churn : {rate:.1%}")
save("01_cible"); plt.show()
""")

md("""
**26,5 % de churn** : un client sur quatre part. Le déséquilibre est modéré ; l'*accuracy* serait trompeuse (un modèle qui prédit « personne ne part » ferait 73 %). On évaluera donc avec **ROC-AUC**, **PR-AUC**, rappel et précision, et on choisira le seuil selon un coût métier.
""")

md("### 2.2 Variables catégorielles : taux de churn par modalité")

code("""
cat_cols = [c for c in df.columns if df[c].dtype == "object"]
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

def churn_by(col):
    g = df.groupby(col)["Churn"].agg(["mean", "size"]).sort_values("mean")
    return g

fig, axes = plt.subplots(4, 4, figsize=(15, 13))
for ax, col in zip(axes.flat, cat_cols):
    g = churn_by(col)
    colors = [ORANGE if m > rate else BLUE for m in g["mean"]]
    ax.barh(g.index.astype(str), g["mean"], color=colors, height=0.6)
    ax.axvline(rate, color=GREY, lw=1, ls="--")
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m + 0.01, i, f"{m:.0%}  (n={n})", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 0.75); ax.xaxis.set_major_formatter(mtick.PercentFormatter(1))
    ax.set_title(col, fontsize=10); ax.grid(axis="y", visible=False)
for ax in axes.flat[len(cat_cols):]:
    ax.axis("off")
fig.suptitle("Taux de churn par modalité (pointillé = moyenne 26,5 % ; orange = au-dessus)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(); save("02_categorielles"); plt.show()
""")

md("""
**Lecture :**
- **Contrat** : c'est la variable la plus discriminante. *Month-to-month* ≈ 43 % de churn, contre ≈ 11 % (1 an) et ≈ 3 % (2 ans).
- **Internet fibre** : ≈ 42 % de churn, deux fois plus que le DSL. Les clients sans internet partent très peu.
- **Paiement par chèque électronique** : ≈ 45 %, contre ≈ 15-19 % pour les paiements automatiques.
- **Services de protection** (`OnlineSecurity`, `TechSupport`, `OnlineBackup`, `DeviceProtection`) : ne pas les avoir double le risque.
- **Seniors**, **sans conjoint**, **sans personne à charge**, **facture dématérialisée** : risque plus élevé.
- **Genre** et `PhoneService` : aucun effet. On pourra les retirer sans perte.
""")

md("### 2.3 Variables numériques")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, col in zip(axes, num_cols):
    for val, c, lab in [(0, BLUE, "Restés"), (1, ORANGE, "Partis")]:
        sns.kdeplot(df.loc[df.Churn == val, col], ax=ax, color=c, fill=True, alpha=0.15,
                    lw=2, label=lab, common_norm=False, clip=(0, None))
    ax.set_title(col); ax.set_ylabel(""); ax.set_yticks([])
axes[0].legend()
plt.tight_layout(); save("03_numeriques"); plt.show()
df.groupby("Churn")[num_cols].median().rename(index={0: "Restés", 1: "Partis"})
""")

md("""
- **Ancienneté (`tenure`)** : les partants sont massivement des clients récents (médiane ≈ 10 mois contre ≈ 38). Le risque est concentré sur la **première année**.
- **Facture mensuelle** : les partants paient plus cher (médiane ≈ 80 € vs ≈ 64 €) ; le pic de churn est entre 70 et 110 €, c'est-à-dire les forfaits fibre.
- **`TotalCharges`** ≈ `tenure × MonthlyCharges` : il est surtout redondant avec l'ancienneté.
""")

code("""
df["tenure_bin"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 36, 48, 60, 72],
                          labels=["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61-72"])
pivot = df.pivot_table(index="tenure_bin", columns="Contract", values="Churn", aggfunc="mean", observed=True)
fig, ax = plt.subplots(figsize=(8, 4))
for col, c in zip(pivot.columns, [ORANGE, BLUE, AQUA]):
    ax.plot(pivot.index.astype(str), pivot[col], marker="o", ms=7, lw=2, color=c, label=col)
    ax.text(len(pivot) - 0.85, pivot[col].iloc[-1], col, va="center", color=INK2, fontsize=9)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlabel("Ancienneté (mois)"); ax.set_ylabel("Taux de churn"); ax.set_xlim(-0.3, len(pivot) + 0.6)
ax.legend(loc="upper center")
ax.set_title("Churn selon l'ancienneté et le type de contrat")
save("04_tenure_contrat"); plt.show()
df = df.drop(columns="tenure_bin")
""")

md("""
Le croisement est éclairant : un client *month-to-month* de moins de 6 mois part **plus d'une fois sur deux**. Même à ancienneté égale, le contrat mensuel reste beaucoup plus risqué. Les deux effets se cumulent.
""")

code("""
fig, ax = plt.subplots(figsize=(8, 4))
sub = df.groupby(["InternetService", "PaymentMethod"])["Churn"].mean().unstack()
sns.heatmap(sub, annot=True, fmt=".0%", cmap="Blues", cbar=False, ax=ax, linewidths=2, linecolor="#fcfcfb")
ax.set_title("Churn : type d'internet × moyen de paiement"); ax.set_xlabel(""); ax.set_ylabel("")
plt.xticks(rotation=15); save("05_internet_paiement"); plt.show()
""")

md("### 2.4 Force d'association avec la cible")

code("""
from scipy.stats import chi2_contingency
def cramers_v(x, y):
    t = pd.crosstab(x, y); chi2 = chi2_contingency(t)[0]
    return np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))

assoc = pd.Series({c: cramers_v(df[c], df["Churn"]) for c in cat_cols})
for c in num_cols:  # corrélation point-bisériale pour les numériques
    assoc[c] = abs(df[c].corr(df["Churn"]))
assoc = assoc.sort_values()
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh(assoc.index, assoc.values, color=BLUE, height=0.6)
for i, v in enumerate(assoc.values):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8, color=INK2)
ax.grid(axis="y", visible=False)
ax.set_title("Association avec le churn (V de Cramér / |corrélation|)")
save("06_association"); plt.show()
""")

md("## 3. Feature engineering")

md("""
On ajoute quelques variables métier interprétables :
- `n_services` : nombre de services additionnels souscrits (plus un client est « équipé », plus il est captif) ;
- `has_protection` : au moins un service de sécurité / support ;
- `auto_pay` : paiement automatique (carte ou prélèvement) ;
- `new_customer` : ancienneté ≤ 6 mois ;
- `charge_per_service` : prix payé rapporté au nombre de services (sensibilité au prix).

On retire `gender` et `PhoneService` (aucune association) et `TotalCharges` (redondant avec `tenure × MonthlyCharges`).
""")

code("""
services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
X = df.copy()
X["n_services"] = (X[services] == "Yes").sum(axis=1)
X["has_protection"] = (X[["OnlineSecurity", "TechSupport"]] == "Yes").any(axis=1).map({True: "Yes", False: "No"})
X["auto_pay"] = X["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
X["new_customer"] = (X["tenure"] <= 6).map({True: "Yes", False: "No"})
X["charge_per_service"] = X["MonthlyCharges"] / (X["n_services"] + 1)
y = X.pop("Churn")
X = X.drop(columns=["gender", "PhoneService", "TotalCharges"])

num_feats = ["tenure", "MonthlyCharges", "n_services", "charge_per_service"]
cat_feats = [c for c in X.columns if c not in num_feats]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train : {X_train.shape}, churn {y_train.mean():.1%} | Test : {X_test.shape}, churn {y_test.mean():.1%}")
""")

md("## 4. Modélisation")

md("""
Démarche :
- **Split stratifié 80/20** ; le jeu de test n'est touché qu'à la fin.
- **Validation croisée 5 folds** sur le train pour comparer les modèles.
- Prétraitement dans un `Pipeline` (pas de fuite de données) : one-hot pour les catégorielles, standardisation pour les numériques (utile pour la logistique).
- Déséquilibre géré par `class_weight="balanced"` plutôt que par sur-échantillonnage.
""")

code("""
pre = ColumnTransformer([
    ("num", StandardScaler(), num_feats),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_feats),
])

models = {
    "Baseline (majoritaire)": DummyClassifier(strategy="prior"),
    "Régression logistique": LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=10, max_features="sqrt",
                                            class_weight="balanced", n_jobs=-1, random_state=SEED),
    "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                               class_weight="balanced", random_state=SEED, verbose=-1),
}
pipes = {name: Pipeline([("pre", pre), ("clf", m)]) for name, m in models.items()}

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = {"ROC-AUC": "roc_auc", "PR-AUC": "average_precision", "F1": "f1", "Rappel": "recall", "Précision": "precision"}
rows = {}
for name, p in pipes.items():
    r = cross_validate(p, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    rows[name] = {k: f"{r['test_'+k].mean():.3f} ± {r['test_'+k].std():.3f}" for k in scoring}
cv_table = pd.DataFrame(rows).T
cv_table
""")

md("""
La régression logistique, le random forest et LightGBM sont **au coude à coude** (ROC-AUC ≈ 0,84-0,85). C'est typique de ce jeu : les relations sont presque monotones et bien capturées par un modèle linéaire. La logistique a l'avantage d'être directement interprétable ; LightGBM capte les interactions (contrat × ancienneté). On évalue les trois sur le test.
""")

code("""
for p in pipes.values():
    p.fit(X_train, y_train)

probas = {n: p.predict_proba(X_test)[:, 1] for n, p in pipes.items()}
test_rows = {}
for n, pr in probas.items():
    pred = (pr >= 0.5).astype(int)
    test_rows[n] = {"ROC-AUC": roc_auc_score(y_test, pr), "PR-AUC": average_precision_score(y_test, pr),
                    "F1": f1_score(y_test, pred, zero_division=0), "Rappel": recall_score(y_test, pred),
                    "Précision": precision_score(y_test, pred, zero_division=0),
                    "Brier": brier_score_loss(y_test, pr)}
test_table = pd.DataFrame(test_rows).T.round(3)
test_table
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
palette = {"Régression logistique": BLUE, "Random Forest": AQUA, "LightGBM": ORANGE}
for n, c in palette.items():
    fpr, tpr, _ = roc_curve(y_test, probas[n])
    axes[0].plot(fpr, tpr, color=c, lw=2, label=f"{n} (AUC {roc_auc_score(y_test, probas[n]):.3f})")
    pr_, rc_, _ = precision_recall_curve(y_test, probas[n])
    axes[1].plot(rc_, pr_, color=c, lw=2, label=f"{n} (AP {average_precision_score(y_test, probas[n]):.3f})")
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
axes[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs (rappel)"); axes[0].set_title("Courbe ROC")
axes[1].axhline(y_test.mean(), color=GREY, ls="--", lw=1)
axes[1].set(xlabel="Rappel", ylabel="Précision"); axes[1].set_title("Courbe précision-rappel")
for ax in axes: ax.legend(loc="lower right" if ax is axes[0] else "upper right")
plt.tight_layout(); save("07_roc_pr"); plt.show()
""")

md("""
### Courbe de gain : à qui téléphoner en priorité ?

Plus parlant pour un responsable marketing : si l'on trie les clients par score de risque décroissant, quelle part des futurs partants capte-t-on en contactant les *x* % premiers ?
""")

code("""
best = "LightGBM" if test_table.loc["LightGBM", "ROC-AUC"] >= test_table.loc["Régression logistique", "ROC-AUC"] else "Régression logistique"
fig, ax = plt.subplots(figsize=(7, 4.6))
for n, c in palette.items():
    order = np.argsort(-probas[n])
    gain = np.cumsum(y_test.values[order]) / y_test.sum()
    ax.plot(np.arange(1, len(gain) + 1) / len(gain), gain, color=c, lw=2, label=n)
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Ciblage aléatoire")
order = np.argsort(-probas[best]); gain = np.cumsum(y_test.values[order]) / y_test.sum()
for q in (0.2, 0.3):
    g = gain[int(q * len(gain)) - 1]
    ax.plot(q, g, "o", color=INK, ms=8, mec="#fcfcfb", mew=2)
    ax.annotate(f"top {q:.0%} → {g:.0%} des partants", (q, g), xytext=(q + 0.05, g - 0.08), color=INK, fontsize=9)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set(xlabel="Part des clients contactés (par risque décroissant)", ylabel="Part des partants captés")
ax.set_title(f"Courbe de gain ({best} annoté)"); ax.legend(loc="lower right")
save("08_gain"); plt.show()
gain_20 = gain[int(0.2 * len(gain)) - 1]; gain_30 = gain[int(0.3 * len(gain)) - 1]
print(f"{best} : top 20 % → {gain_20:.1%} des partants ; top 30 % → {gain_30:.1%}")
""")

md("""
## 5. Choisir le seuil selon le coût métier

Le seuil de 0,5 n'a aucune justification économique. On le fixe en **maximisant le gain net d'une campagne de rétention**, sous des hypothèses explicites (à ajuster avec le métier) :

| Hypothèse | Valeur |
|---|---|
| Coût d'une action de rétention (appel + remise) | **60 €** par client contacté |
| Taux de succès de l'action sur un vrai partant | **35 %** |
| Valeur d'un client sauvé | **12 mois × sa facture mensuelle** |

Gain net = Σ (clients partants contactés × 35 % × 12 × facture) − 60 € × nombre de clients contactés.
""")

code("""
COST, SUCCESS, HORIZON = 60, 0.35, 12

def campaign_profit(y_true, proba, monthly, thr):
    target = proba >= thr
    saved_value = (y_true & target) * SUCCESS * HORIZON * monthly
    return saved_value.sum() - COST * target.sum(), target.sum()

monthly = X_test["MonthlyCharges"].values
yt = y_test.values.astype(bool)
thresholds = np.linspace(0.05, 0.95, 91)
fig, ax = plt.subplots(figsize=(8, 4.2))
best_thr = {}
for n, c in palette.items():
    prof = [campaign_profit(yt, probas[n], monthly, t)[0] for t in thresholds]
    ax.plot(thresholds, prof, color=c, lw=2, label=n)
    i = int(np.argmax(prof)); best_thr[n] = (thresholds[i], prof[i])
t_opt, p_opt = best_thr[best]
ax.plot(t_opt, p_opt, "o", color=INK, ms=8, mec="#fcfcfb", mew=2)
ax.annotate(f"seuil optimal {t_opt:.2f}\\n{p_opt:,.0f} €".replace(",", " "), (t_opt, p_opt),
            xytext=(t_opt + 0.15, p_opt * 0.72), fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1})
ax.axhline(0, color=GREY, lw=1)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:.0f} k€"))
ax.set(xlabel="Seuil de décision", ylabel="Gain net de la campagne (jeu de test)")
ax.set_title("Gain net selon le seuil"); ax.legend()
save("09_profit_seuil"); plt.show()

prof_05, n_05 = campaign_profit(yt, probas[best], monthly, 0.5)
prof_opt, n_opt = campaign_profit(yt, probas[best], monthly, t_opt)
prof_all, n_all = campaign_profit(yt, np.ones_like(probas[best]), monthly, 0.5)
summary = pd.DataFrame({
    "Clients contactés": [n_all, n_05, n_opt],
    "Gain net (€)": [prof_all, prof_05, prof_opt],
}, index=["Contacter tout le monde", "Seuil 0,5", f"Seuil optimal ({t_opt:.2f})"]).round(0)
summary
""")

code("""
pred_opt = (probas[best] >= t_opt).astype(int)
cm = confusion_matrix(y_test, pred_opt)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=2, linecolor="#fcfcfb",
            xticklabels=["Prédit : reste", "Prédit : part"], yticklabels=["Reste", "Part"], ax=ax)
ax.set_title(f"{best} — seuil {t_opt:.2f}")
save("10_confusion"); plt.show()
print(f"Rappel {recall_score(y_test, pred_opt):.1%} | Précision {precision_score(y_test, pred_opt):.1%}")
""")

md("""
**Lecture :** le seuil optimal est proche de 0,5 parce que `class_weight="balanced"` a déjà décalé les probabilités vers le churn ; avec un modèle non pondéré, l'optimum tomberait bien plus bas. Le vrai gain est ailleurs : cibler avec le modèle rapporte **deux fois plus** que contacter toute la base, avec moins de la moitié des appels. La courbe est plate entre 0,3 et 0,55 : le résultat est robuste au choix exact du seuil.

À ce seuil, le modèle détecte la grande majorité des partants au prix de beaucoup de faux positifs. C'est **rationnel** : rater un partant coûte bien plus cher (≈ 12 × 75 € de chiffre d'affaires) que contacter inutilement un client fidèle (60 €). Si le budget est plafonné, on utilise plutôt la courbe de gain (contacter les N plus risqués).
""")

md("## 6. Interprétation")

md("### 6.1 Régression logistique : odds ratios")

code("""
lr = pipes["Régression logistique"]
names = lr.named_steps["pre"].get_feature_names_out()
names = [n.split("__", 1)[1] for n in names]
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names)
top = pd.concat([coefs.nsmallest(8), coefs.nlargest(8)]).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
ors = np.exp(top.values)
ax.barh(top.index, ors - 1, left=1, color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.6)
ax.axvline(1, color=INK2, lw=1)
ax.set_xscale("log")
ticks = [0.3, 0.5, 0.7, 1, 1.5, 2, 3]
ax.set_xticks(ticks); ax.xaxis.set_minor_locator(mtick.NullLocator())
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"×{v:g}"))
ax.set_xlim(0.28, 3.2); ax.grid(axis="y", visible=False)
for i, v in enumerate(ors):
    ax.text(v * (1.04 if v > 1 else 0.96), i, f"×{v:.2f}", va="center", ha="left" if v > 1 else "right", fontsize=8, color=INK2)
ax.set_title("Odds ratios (orange = augmente le risque, bleu = protège)")
save("11_odds_ratios"); plt.show()
""")

md("""
Les numériques sont standardisés : l'odds ratio de `tenure` s'interprète « pour +1 écart-type d'ancienneté (≈ 24 mois) ». Les variables catégorielles s'interprètent par rapport à la modalité de référence. Attention : plusieurs variables sont corrélées (ex. `InternetService` et `MonthlyCharges`), donc un coefficient isolé ne doit pas être lu comme un effet causal.
""")

md("### 6.2 Importance par permutation (sur le test)")

code("""
perm = permutation_importance(pipes[best], X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
err = pd.Series(perm.importances_std, index=X_test.columns)[imp.index]
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(imp.index, imp.values, xerr=err.values, color=BLUE, height=0.6, error_kw={"ecolor": INK2, "lw": 1})
ax.grid(axis="y", visible=False)
ax.set(xlabel="Perte de ROC-AUC quand la variable est mélangée")
ax.set_title(f"Importance par permutation — {best}")
save("12_permutation"); plt.show()
""")

md("### 6.3 SHAP : l'effet de chaque variable, client par client")

code("""
lgb_pipe = pipes["LightGBM"]
Xt = lgb_pipe.named_steps["pre"].transform(X_test)
feat_names = [n.split("__", 1)[1] for n in lgb_pipe.named_steps["pre"].get_feature_names_out()]
Xt_df = pd.DataFrame(Xt.toarray() if hasattr(Xt, "toarray") else Xt, columns=feat_names)
# valeurs numériques remises à l'échelle d'origine pour la lisibilité des graphes
scaler = lgb_pipe.named_steps["pre"].named_transformers_["num"]
Xt_plot = Xt_df.copy(); Xt_plot[num_feats] = scaler.inverse_transform(Xt_df[num_feats])

explainer = shap.TreeExplainer(lgb_pipe.named_steps["clf"])
sv = explainer.shap_values(Xt_df)
sv = sv[1] if isinstance(sv, list) else sv
shap.summary_plot(sv, Xt_plot, max_display=15, show=False, plot_size=(9, 6.5))
plt.title("SHAP — impact sur le log-odds de churn (LightGBM)", loc="left", fontweight="bold")
save("13_shap_summary"); plt.show()
""")

md("""
**Lecture du graphe SHAP :** chaque point est un client ; à droite = pousse vers le churn ; la couleur = valeur de la variable (rouge = élevée).
- `Contract_Month-to-month` = 1 → risque : c'est le premier facteur ; à l'inverse, le contrat 2 ans protège fortement.
- `tenure` faible (bleu) → fortement vers le churn ; c'est le deuxième facteur, avec l'effet individuel le plus large.
- `InternetService_Fiber optic` = 1 → risque, au-delà de l'effet du prix.
- `PaymentMethod_Electronic check` et l'absence de `TechSupport` / `OnlineSecurity` → risque.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, f in zip(axes, ["tenure", "MonthlyCharges"]):
    mtm = Xt_df["Contract_Month-to-month"].values == 1
    ax.scatter(Xt_plot[f][~mtm], sv[~mtm, feat_names.index(f)], s=10, alpha=0.5, color=BLUE, label="Contrat 1-2 ans")
    ax.scatter(Xt_plot[f][mtm], sv[mtm, feat_names.index(f)], s=10, alpha=0.5, color=ORANGE, label="Month-to-month")
    ax.axhline(0, color=GREY, lw=1); ax.set(xlabel=f, ylabel="Valeur SHAP"); ax.set_title(f"Effet de {f}")
axes[0].legend()
plt.tight_layout(); save("14_shap_dependence"); plt.show()
""")

md("""
- **Ancienneté** : l'effet est très fort sur les 12-18 premiers mois puis s'aplatit. Le moment critique est le **début de la relation client**.
- **Facture mensuelle** : le risque augmente nettement au-delà de ≈ 70 € (forfaits fibre), sans croissance au-delà ; c'est un effet « palier » plutôt que linéaire.
""")

md("### 6.4 Exemple : expliquer un client précis")

code("""
i = int(np.argmax(probas["LightGBM"]))
print(f"Client du test n°{i} — probabilité de churn : {probas['LightGBM'][i]:.1%}")
contrib = pd.Series(sv[i], index=feat_names).sort_values(key=abs, ascending=False).head(8)
display(pd.DataFrame({"valeur": Xt_plot.iloc[i][contrib.index].round(2), "contribution SHAP": contrib.round(3)}))
""")

md("## 7. Segments à risque et recommandations")

code("""
seg = X_test.assign(churn=y_test.values, score=probas[best])
seg["segment"] = np.select(
    [(seg.Contract == "Month-to-month") & (seg.tenure <= 12) & (seg.InternetService == "Fiber optic"),
     (seg.Contract == "Month-to-month") & (seg.tenure <= 12),
     (seg.Contract == "Month-to-month") & (seg.PaymentMethod == "Electronic check"),
     (seg.Contract == "Month-to-month"),
     (seg.Contract != "Month-to-month")],
    ["A. Mensuel, < 1 an, fibre", "B. Mensuel, < 1 an, autre", "C. Mensuel, chèque électr.",
     "D. Mensuel, autre", "E. Engagé 1-2 ans"], default="?")
tab = seg.groupby("segment").agg(clients=("churn", "size"), churn_reel=("churn", "mean"),
                                  score_moyen=("score", "mean"), facture_moy=("MonthlyCharges", "mean"))
tab["part_des_partants"] = seg.groupby("segment")["churn"].sum() / seg["churn"].sum()
tab["CA_mensuel_a_risque"] = seg[seg.churn == 1].groupby("segment")["MonthlyCharges"].sum()
tab.style.format({"churn_reel": "{:.0%}", "score_moyen": "{:.0%}", "facture_moy": "{:.0f} €",
                  "part_des_partants": "{:.0%}", "CA_mensuel_a_risque": "{:,.0f} €"})
""")

md("""
### Recommandations métier

1. **Sécuriser les 12 premiers mois (onboarding).** Le risque est maximal au début. Mettre en place un parcours d'accueil : appel à J+30, vérification de la qualité de service, et une offre de passage à un contrat 1 an à M+3 (remise sur 2-3 mois).

2. **Convertir les contrats mensuels en contrats engagés.** Le contrat est le levier n°1 (43 % → 11 % → 3 %). Proposer une remise ciblée aux clients mensuels à score élevé, financée par le gain calculé en section 5.

3. **Traiter le problème de la fibre.** Les clients fibre partent deux fois plus, même à prix comparable : piste prix (forfait perçu comme cher) *et* piste qualité (incidents, débit). À investiger avec les données de réclamations et la concurrence locale.

4. **Pousser le paiement automatique.** Le chèque électronique est associé à 45 % de churn. Une petite incitation (ex. 2 €/mois) pour basculer vers le prélèvement réduit la friction et le risque.

5. **Inclure sécurité et support technique dans les offres.** Les clients sans `TechSupport` / `OnlineSecurity` partent beaucoup plus. Les offrir 3-6 mois gratuitement aux clients à risque augmente l'attachement.

6. **Industrialiser le score.** Scorer la base chaque mois, transmettre au service client la liste triée par risque × valeur, avec les 3 raisons principales de chaque client (SHAP) pour personnaliser l'argumentaire. Mesurer l'effet réel par un **test A/B** (groupe témoin non contacté) : le modèle prédit le risque, pas l'effet de l'action.

### Limites
- Données en coupe (une photo), pas d'historique : on ne connaît pas la date de départ, ni les interactions (appels au service client, incidents réseau), qui sont souvent les meilleurs prédicteurs.
- Les hypothèses de coût (60 €, 35 %, 12 mois) sont illustratives et doivent être validées avec le métier.
- Corrélation ≠ causalité : « le contrat 2 ans protège » peut refléter que les clients déjà fidèles choisissent ce contrat.
""")

code("""
import joblib
Path("models").mkdir(exist_ok=True)
joblib.dump(pipes[best], f"models/churn_{best.replace(' ', '_').lower()}.joblib")
print("Modèle sauvegardé :", best, "| seuil recommandé :", round(t_opt, 2))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("ok", len(cells), "cellules")
