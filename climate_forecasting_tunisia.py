# -*- coding: utf-8 -*-
"""ML_Weather_Prediction_Tunisia_2027.ipynb

Importation et exploration des données
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    from google.colab import files

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    uploaded = files.upload()
    fichier_entree = list(uploaded.keys())[0]
else:
    fichier_entree = "donnees_meteo.xlsx"  # À adapter si exécuté hors Colab

print("Fichier importe :", fichier_entree)

df = pd.read_excel(fichier_entree, sheet_name="Données")
df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
df = df.dropna(subset=["date"]).copy()

print("Dimensions de df (lignes, colonnes) :", df.shape)
print("\nTypes de colonnes :")
print(df.dtypes)

print("\n5 premieres lignes :")
print(df.head())

print("\n10 dernieres lignes :")
print(df.tail(10))

print("\nValeurs manquantes par colonne :")
print(df.isnull().sum())

nb_doublons = df.duplicated().sum()
print("\nNombre de lignes dupliquees :", nb_doublons)

print("\nStatistiques descriptives :")
print(df.describe().round(2))

"""Filtrage journalier (< 0.2 mm ignoré) et agrégation mensuelle"""

seuil_min = 0.2

# 1. Garder uniquement les colonnes utiles dès le début
colonnes_utiles = [
    "date",
    "ville",
    "latitude",
    "longitude",
    "temp_moy_c",
    "precipitation_mm",
]

colonnes_presentes = [col for col in colonnes_utiles if col in df.columns]
colonnes_supprimees = [col for col in df.columns if col not in colonnes_presentes]

df_filtre = df[colonnes_presentes].copy()

print("\nColonnes supprimees des le debut :", colonnes_supprimees)
print("Colonnes conservees :", list(df_filtre.columns))
print("Nouvelles dimensions apres suppression :", df_filtre.shape)

# 2. Ajouter les colonnes annee et mois
df_filtre["annee"] = df_filtre["date"].dt.year
df_filtre["mois"] = df_filtre["date"].dt.month

# Garder uniquement les mois complets (novembre 2026 incomplet exclu)
df_propre = df_filtre[
    ~((df_filtre["annee"] == 2026) & (df_filtre["mois"] == 11))
].copy()

# 3. Ignorer la pluie journalière < 0.2 mm
df_propre["pluie_utile"] = df_propre["precipitation_mm"].where(
    df_propre["precipitation_mm"] >= seuil_min, 0.0
)
df_propre["jour_pluie"] = (df_propre["precipitation_mm"] >= seuil_min).astype(int)

# 4. Agreger par ville, annee et mois
df_mensuel = (
    df_propre.groupby(["ville", "annee", "mois"], as_index=False)
    .agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        temp_moy=("temp_moy_c", "mean"),
        pluie_totale=("pluie_utile", "sum"),
        nb_jours_pluie=("jour_pluie", "sum"),
    )
    .sort_values(["ville", "annee", "mois"])
    .reset_index(drop=True)
)

print("\nDimensions de df_mensuel :", df_mensuel.shape)
print("\nValeurs manquantes dans df_mensuel :")
print(df_mensuel.isnull().sum())
print("\nDoublons dans df_mensuel :", df_mensuel.duplicated().sum())
print("\nStatistiques descriptives de df_mensuel :")
print(df_mensuel.describe().round(2))

"""Encodage et séparation Train / Test"""

data = df_mensuel.copy()

encodeur_ville = LabelEncoder()
data["ville_code"] = encodeur_ville.fit_transform(data["ville"])

features_reg = ["ville_code", "latitude", "longitude", "annee", "mois"]
X = data[features_reg]
y = data["temp_moy"]

print("\nApercu de X :")
print(X.head())

print("\nApercu de y :")
print(y.head())

train = data[data["annee"] <= 2024].copy()
test = data[data["annee"] >= 2025].copy()

X_train = train[features_reg]
y_train = train["temp_moy"]

X_test = test[features_reg]
y_test = test["temp_moy"]

print("\nTaille X_train :", X_train.shape, "| Taille X_test :", X_test.shape)

"""Régression de la température (Random Forest)"""

rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg.fit(X_train, y_train)
pred_rf_reg = rf_reg.predict(X_test)

print(
    "\nRandom Forest -> MAE:",
    round(mean_absolute_error(y_test, pred_rf_reg), 2),
    "| RMSE:",
    round(root_mean_squared_error(y_test, pred_rf_reg), 2),
    "| R2:",
    round(r2_score(y_test, pred_rf_reg), 3),
)

"""Classification de la pluie (KNN k=23) + matrice de confusion"""

train_c = train.copy()
test_c = test.copy()

train_c["a_plu"] = (train_c["pluie_totale"] > 0).astype(int)
test_c["a_plu"] = (test_c["pluie_totale"] > 0).astype(int)

features_clf = [
    "ville_code",
    "latitude",
    "longitude",
    "mois",
    "annee",
    "temp_moy",
]

X_train_c = train_c[features_clf]
y_train_c = train_c["a_plu"]

X_test_c = test_c[features_clf]
y_test_c = test_c["a_plu"]

print("\nDistribution des classes dans test (0 = non, 1 = oui) :")
print(y_test_c.value_counts())
print(y_test_c.value_counts(normalize=True).round(3))
print("-" * 55)

scaler_clf = StandardScaler()
X_train_c_norm = scaler_clf.fit_transform(X_train_c)
X_test_c_norm = scaler_clf.transform(X_test_c)

k_clf = min(23, len(X_train_c_norm)) if len(X_train_c_norm) > 0 else 1
knn_c = KNeighborsClassifier(n_neighbors=k_clf)
knn_c.fit(X_train_c_norm, y_train_c)
pred_knn_c = knn_c.predict(X_test_c_norm)

print(
    f"KNN k={k_clf} (normalise) -> Accuracy:",
    round(accuracy_score(y_test_c, pred_knn_c), 3),
    "| Precision:",
    round(precision_score(y_test_c, pred_knn_c, zero_division=0), 3),
    "| Recall:",
    round(recall_score(y_test_c, pred_knn_c, zero_division=0), 3),
    "| F1:",
    round(f1_score(y_test_c, pred_knn_c, zero_division=0), 3),
)

cm_knn = confusion_matrix(y_test_c, pred_knn_c, labels=[0, 1])
print(f"\nMatrice de confusion KNN k={k_clf} (lignes = reel, colonnes = predit) :")
print(cm_knn)

tn, fp, fn, tp = cm_knn.ravel()
print("Vrais Negatifs (0 predit 0) :", tn)
print("Faux Positifs (0 predit 1)  :", fp)
print("Faux Negatifs (1 predit 0)  :", fn)
print("Vrais Positifs (1 predit 1) :", tp)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_knn, display_labels=["Pas de pluie (0)", "Pluie (1)"]
)
disp.plot(cmap="Greens")
plt.title(f"Matrice de confusion - KNN k={k_clf} (Test 2025-2026)")
plt.show()

"""Entraînement final sur tout l'historique, prédictions 2027 et graphiques"""

# 1. Modele final de temperature (Random Forest sur tout l'historique)
X_tout = data[features_reg]
y_tout_temp = data["temp_moy"]

modele_temp = RandomForestRegressor(n_estimators=100, random_state=42)
modele_temp.fit(X_tout, y_tout_temp)

# 2. Creation du tableau 2027 (toutes les villes, mois 1 a 12)
villes = data["ville"].unique()
lignes_2027 = []

for ville in villes:
    code = encodeur_ville.transform([ville])[0]
    donnees_ville = data[data["ville"] == ville]
    lat = donnees_ville["latitude"].iloc[0]
    lon = donnees_ville["longitude"].iloc[0]

    for mois in range(1, 13):
        lignes_2027.append({
            "ville": ville,
            "ville_code": code,
            "latitude": lat,
            "longitude": lon,
            "annee": 2027,
            "mois": mois,
        })

df_2027_final = pd.DataFrame(lignes_2027)

# 3. Prediction de la temperature 2027
predictions_temp_2027 = modele_temp.predict(df_2027_final[features_reg])
df_2027_final["temp_moy_pred"] = predictions_temp_2027
df_2027_final["temp_moy"] = df_2027_final["temp_moy_pred"]

# 4. Modele final de pluie (KNN k=23 normalise sur tout l'historique)
data_clf = data.copy()
data_clf["a_plu"] = (data_clf["pluie_totale"] > 0).astype(int)

X_hist_clf = data_clf[features_clf]
y_hist_clf = data_clf["a_plu"]

scaler_2027 = StandardScaler()
X_hist_clf_norm = scaler_2027.fit_transform(X_hist_clf)

k_2027 = min(23, len(X_hist_clf_norm)) if len(X_hist_clf_norm) > 0 else 1
knn_2027 = KNeighborsClassifier(n_neighbors=k_2027)
knn_2027.fit(X_hist_clf_norm, y_hist_clf)

X_2027_clf = df_2027_final[features_clf]
X_2027_clf_norm = scaler_2027.transform(X_2027_clf)

pred_2027_knn = knn_2027.predict(X_2027_clf_norm)
proba_2027_knn = knn_2027.predict_proba(X_2027_clf_norm)[:, 1]

df_2027_final["pluie_2027"] = pred_2027_knn
df_2027_final["proba_pluie_2027"] = proba_2027_knn
df_2027_final["pluie_oui_non"] = df_2027_final["pluie_2027"].map({1: "Oui", 0: "Non"})

print("\nRepartition predite en 2027 (0 = Non, 1 = Oui) :")
print(df_2027_final["pluie_2027"].value_counts().sort_index())
print("Nombre de 0 :", (df_2027_final["pluie_2027"] == 0).sum())
print("Nombre de 1 :", (df_2027_final["pluie_2027"] == 1).sum())

sfax_2027 = df_2027_final[df_2027_final["ville"] == "Sfax"].sort_values("mois")
tunis_2027 = df_2027_final[df_2027_final["ville"] == "Tunis"].sort_values("mois")

if not sfax_2027.empty:
    print("\nApercu 2027 - Sfax :")
    print(
        sfax_2027[[
            "ville",
            "annee",
            "mois",
            "temp_moy_pred",
            "pluie_2027",
            "pluie_oui_non",
            "proba_pluie_2027",
        ]].round(2)
    )

# Graphiques 2027 pour Tozeur, Sousse et Siliana
villes_graph = ["Tozeur", "Sousse", "Siliana"]
df_graph = df_2027_final[df_2027_final["ville"].isin(villes_graph)].sort_values(
    ["ville", "mois"]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ville in villes_graph:
    d_v = df_graph[df_graph["ville"] == ville]
    if not d_v.empty:
        axes[0].plot(d_v["mois"], d_v["temp_moy_pred"], marker="o", label=ville)
        axes[1].plot(d_v["mois"], d_v["proba_pluie_2027"], marker="o", label=ville)

axes[0].set_title("Temperature moyenne predite en 2027 (°C)")
axes[0].set_xlabel("Mois")
axes[0].set_xticks(range(1, 13))
axes[0].legend()

axes[1].set_title(f"Probabilite de pluie predite en 2027 (KNN k={k_2027})")
axes[1].set_xlabel("Mois")
axes[1].set_xticks(range(1, 13))
axes[1].set_ylim(0, 1.05)
axes[1].legend()

plt.tight_layout()
plt.show()

"""Export et téléchargement du fichier CSV final"""

fichier_sortie = "predictions_meteo_tunisie_2027_knn23.csv"
df_2027_final.to_csv(fichier_sortie, index=False, encoding="utf-8-sig")
print("Fichier exporte :", fichier_sortie)

if IN_COLAB:
    files.download(fichier_sortie)