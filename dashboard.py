# dashboard.py

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# -------------------------------------------------------------------
# 1. Chargement des données préparées
# -------------------------------------------------------------------

DATA_PATH = Path("notebooks/data/processed/restaurant_model_data.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

df = load_data()

st.set_page_config(page_title="Yelp Restaurant Ratings - Dashboard", layout="wide")
st.title("Yelp Restaurant Ratings - Dashboard")

st.markdown("Dataset final utilisé pour la modélisation (une ligne = un restaurant).")

st.dataframe(df.head())

# -------------------------------------------------------------------
# 2. Définition des features et entraînement modèle RF
# -------------------------------------------------------------------

num_cols = [
    "review_count", "avg_review_stars", "total_reviews",
    "std_review_stars", "avg_helpful_votes", "total_helpful_votes",
    "avg_review_length", "checkin_count", "num_tips", "avg_tip_compliments"
]

# Features dérivées
df["log_total_reviews"] = np.log1p(df["total_reviews"])
df["log_checkin_count"] = np.log1p(df["checkin_count"])
df["helpful_per_review"] = df["total_helpful_votes"] / (df["total_reviews"] + 1e-6)
df["tips_per_review"] = df["num_tips"] / (df["total_reviews"] + 1e-6)

feature_cols = num_cols + [
    "log_total_reviews", "log_checkin_count",
    "helpful_per_review", "tips_per_review"
]

X = df[feature_cols]
y = df["stars"]

@st.cache_resource
def train_rf():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    return rf, X_train, X_test, y_train, y_test, y_pred, rmse, mae, r2

rf, X_train, X_test, y_train, y_test, y_pred_rf, rmse_rf, mae_rf, r2_rf = train_rf()

# -------------------------------------------------------------------
# 3. Vue Data & Statistiques globales
# -------------------------------------------------------------------

st.header("Vue globale du dataset")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Restaurants", f"{len(df):,}")
col2.metric("Moyenne stars", f"{df['stars'].mean():.2f}")
col3.metric("Médiane reviews", f"{df['total_reviews'].median():.0f}")
col4.metric("Max checkins", f"{df['checkin_count'].max():,}")

st.subheader("Distribution de la note `stars`")
fig, ax = plt.subplots(figsize=(5, 3))
sns.histplot(df["stars"], kde=True, bins=10, ax=ax)
ax.set_title("Distribution de la note `stars`")
st.pyplot(fig)

st.subheader("Distribution de `total_reviews` (log)")
fig, ax = plt.subplots(figsize=(5, 3))
sns.histplot(np.log1p(df["total_reviews"]), kde=True, bins=20, ax=ax)
ax.set_title("Distribution de log(1 + total_reviews)")
st.pyplot(fig)

# -------------------------------------------------------------------
# 4. Performance du modèle RandomForest
# -------------------------------------------------------------------

st.header("Performance du modèle RandomForest")

col1, col2, col3 = st.columns(3)
col1.metric("RMSE (test)", f"{rmse_rf:.3f}")
col2.metric("MAE (test)", f"{mae_rf:.3f}")
col3.metric("R² (test)", f"{r2_rf:.3f}")

st.subheader("Résidus du modèle RF")

residuals = y_test - y_pred_rf

fig, ax = plt.subplots(figsize=(5, 3))
sns.histplot(residuals, kde=True, ax=ax)
ax.set_title("Distribution des résidus (y_test - y_pred)")
st.pyplot(fig)

fig, ax = plt.subplots(figsize=(5, 3))
ax.scatter(y_pred_rf, residuals, alpha=0.3)
ax.axhline(0, color="red", linestyle="--")
ax.set_xlabel("Prédictions RF")
ax.set_ylabel("Résidus")
ax.set_title("Résidus vs prédictions (RF)")
st.pyplot(fig)

# -------------------------------------------------------------------
# 5. Importance des features
# -------------------------------------------------------------------

st.header("Importance des features (RandomForest)")

importances_rf = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

st.dataframe(importances_rf.reset_index().rename(columns={"index": "feature", 0: "importance"}))

fig, ax = plt.subplots(figsize=(6, 4))
importances_rf.head(10).plot(kind="barh", ax=ax)
ax.invert_yaxis()
ax.set_title("Top 10 features - RandomForest")
st.pyplot(fig)

# -------------------------------------------------------------------
# 6. Comparaison segments : populaires vs peu populaires
# -------------------------------------------------------------------

st.header("Analyse par popularité (total_reviews)")

threshold = df["total_reviews"].median()
high_pop = df.loc[df["total_reviews"] >= threshold]
low_pop = df.loc[df["total_reviews"] < threshold]

col1, col2 = st.columns(2)
col1.metric("Moyenne stars (populaires)", f"{high_pop['stars'].mean():.3f}")
col2.metric("Moyenne stars (peu populaires)", f"{low_pop['stars'].mean():.3f}")

fig, ax = plt.subplots(figsize=(5, 3))
sns.kdeplot(high_pop["stars"], label="Populaires", ax=ax)
sns.kdeplot(low_pop["stars"], label="Peu populaires", ax=ax)
ax.set_title("Densité de `stars` par popularité")
ax.legend()
st.pyplot(fig)
