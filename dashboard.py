# dashboard_complete.py

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# -------------------------------
# 1. Configuration et chargement
# -------------------------------
BASE_PATH = Path("C:/Users/MSI/Desktop/yelp-restaurant-rating-factors/data")

DATA_FILES = {
    "restaurants": BASE_PATH / "restaurants_complete.csv",
    "reviews": BASE_PATH / "reviews_aggregated.csv",
    "checkins": BASE_PATH / "checkin_metrics_aggregated.csv",
    "tips": BASE_PATH / "tips_aggregated.csv",
    "user_features": BASE_PATH / "user_json_features_by_business.csv"
}

st.set_page_config(
    page_title="Yelp Restaurant Analytics Dashboard",
    layout="wide",
    page_icon="🍽️"
)

st.title("🍽️ Yelp Restaurant Analytics Dashboard")
st.markdown("### Analyse complète des données nettoyées et agrégées")

# -------------------------------
# 2. Chargement des données
# -------------------------------
@st.cache_data
def load_all_data():
    """Charge toutes les données nettoyées"""
    data_info = {}
    
    # 1. Charger le fichier principal
    restaurants = pd.read_csv(DATA_FILES["restaurants"])
    data_info["restaurants"] = {
        "data": restaurants,
        "count": len(restaurants),
        "columns": restaurants.columns.tolist()
    }
    
    # 2. Charger les autres fichiers
    for name, filepath in DATA_FILES.items():
        if name == "restaurants":
            continue
        
        try:
            df = pd.read_csv(filepath)
            data_info[name] = {
                "data": df,
                "count": len(df),
                "columns": df.columns.tolist()
            }
            st.sidebar.success(f"✅ {name}: {len(df):,} lignes")
        except Exception as e:
            st.sidebar.error(f"❌ {name}: Erreur - {str(e)}")
            data_info[name] = None
    
    return data_info

# Afficher le chargement
with st.spinner("Chargement des données nettoyées..."):
    data_info = load_all_data()

restaurants = data_info["restaurants"]["data"]

# -------------------------------
# 3. Sidebar - Filtres et informations
# -------------------------------
st.sidebar.header("🔍 Filtres d'analyse")

# Filtre par état
states = sorted(restaurants['state'].dropna().unique())
selected_states = st.sidebar.multiselect(
    "État(s)",
    options=states,
    default=states[:5] if len(states) > 5 else states
)

# Filtre par note
min_stars, max_stars = float(restaurants['stars'].min()), float(restaurants['stars'].max())
selected_stars = st.sidebar.slider(
    "Note moyenne (stars)",
    min_value=min_stars,
    max_value=max_stars,
    value=(min_stars, max_stars),
    step=0.5
)

# Filtre par nombre de reviews
review_range = st.sidebar.slider(
    "Nombre de reviews",
    min_value=int(restaurants['review_count'].min()),
    max_value=int(min(1000, restaurants['review_count'].max())),
    value=(10, 200)
)

# Appliquer les filtres
filtered_df = restaurants.copy()
if selected_states:
    filtered_df = filtered_df[filtered_df['state'].isin(selected_states)]
filtered_df = filtered_df[
    (filtered_df['stars'] >= selected_stars[0]) & 
    (filtered_df['stars'] <= selected_stars[1]) &
    (filtered_df['review_count'] >= review_range[0]) & 
    (filtered_df['review_count'] <= review_range[1])
]

# Informations dans la sidebar
st.sidebar.header("📊 Statistiques")
st.sidebar.metric("Restaurants filtrés", f"{len(filtered_df):,}")
st.sidebar.metric("Taux de filtrage", f"{(len(filtered_df)/len(restaurants)*100):.1f}%")
st.sidebar.metric("Note moyenne filtrée", f"{filtered_df['stars'].mean():.2f}")

# -------------------------------
# 4. Métriques principales
# -------------------------------
st.header("📈 Vue d'ensemble")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Restaurants totaux", f"{len(restaurants):,}")
with col2:
    st.metric("Note moyenne globale", f"{restaurants['stars'].mean():.2f} ⭐")
with col3:
    reviews_total = restaurants['review_count'].sum()
    st.metric("Reviews totales", f"{reviews_total:,}")
with col4:
    if 'checkin_count' in restaurants.columns:
        checkins_total = restaurants['checkin_count'].sum()
        st.metric("Check-ins totaux", f"{checkins_total:,}")

# -------------------------------
# 5. Analyses principales (Onglets)
# -------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Distributions", 
    "📍 Géographie", 
    "📈 Corrélations",
    "🔍 Exploration détaillée"
])

with tab1:
    st.subheader("Distributions des variables principales")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(filtered_df['stars'], bins=20, kde=True, ax=ax, color='skyblue')
        ax.set_title("Distribution des notes moyennes", fontsize=14, fontweight='bold')
        ax.set_xlabel("Note moyenne (étoiles)")
        ax.set_ylabel("Nombre de restaurants")
        st.pyplot(fig)
        
        # Statistiques descriptives
        st.markdown("##### Statistiques des notes")
        stars_stats = filtered_df['stars'].describe()
        st.dataframe(stars_stats)
    
    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        # Utiliser une échelle log pour mieux voir la distribution
        log_reviews = np.log1p(filtered_df['review_count'])
        sns.histplot(log_reviews, bins=20, kde=True, ax=ax, color='salmon')
        ax.set_title("Distribution des reviews (log)", fontsize=14, fontweight='bold')
        ax.set_xlabel("log(1 + nombre de reviews)")
        ax.set_ylabel("Nombre de restaurants")
        st.pyplot(fig)
        
        # Top restaurants par nombre de reviews
        st.markdown("##### Top 10 restaurants par nombre de reviews")
        top_reviewed = filtered_df.nlargest(10, 'review_count')[['name', 'city', 'state', 'stars', 'review_count']]
        st.dataframe(top_reviewed)

with tab2:
    st.subheader("Analyse géographique")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution par état
        state_counts = filtered_df['state'].value_counts().head(15)
        fig, ax = plt.subplots(figsize=(12, 6))
        state_counts.plot(kind='bar', ax=ax, color='lightgreen')
        ax.set_title("Top 15 états par nombre de restaurants", fontsize=14, fontweight='bold')
        ax.set_xlabel("État")
        ax.set_ylabel("Nombre de restaurants")
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        # Notes moyennes par état
        state_ratings = filtered_df.groupby('state')['stars'].agg(['mean', 'count']).round(2)
        state_ratings = state_ratings[state_ratings['count'] >= 10]  # Seulement les états avec assez de données
        
        st.markdown("##### Notes moyennes par état (min 10 restaurants)")
        st.dataframe(state_ratings.sort_values('mean', ascending=False))
        
        # Heatmap des notes par état
        fig, ax = plt.subplots(figsize=(12, 6))
        states_sorted = state_ratings.sort_values('mean', ascending=False).index
        state_data = filtered_df[filtered_df['state'].isin(states_sorted)]
        
        # Créer un pivot table pour la heatmap
        pivot_data = state_data.pivot_table(
            values='stars',
            index='state',
            aggfunc='mean'
        ).reindex(states_sorted)
        
        sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax)
        ax.set_title("Notes moyennes par état", fontsize=14, fontweight='bold')
        st.pyplot(fig)

with tab3:
    st.subheader("Analyse des corrélations")
    
    # Sélection des colonnes pour la corrélation
    numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 1:
        # Créer la matrice de corrélation
        corr_matrix = filtered_df[numeric_cols].corr()
        
        # Visualisation avec seaborn
        fig, ax = plt.subplots(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   cmap=cmap,
                   center=0,
                   square=True,
                   linewidths=1,
                   cbar_kws={"shrink": 0.8},
                   annot=True,
                   fmt='.2f',
                   ax=ax)
        ax.set_title('Matrice de corrélation', fontsize=16, fontweight='bold')
        st.pyplot(fig)
        
        # Analyse détaillée des corrélations avec 'stars'
        if 'stars' in corr_matrix.columns:
            st.subheader("Variables les plus corrélées avec la note")
            
            star_corr = corr_matrix['stars'].sort_values(ascending=False)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Corrélations positives**")
                positive = star_corr[star_corr > 0.1].drop('stars')
                if len(positive) > 0:
                    st.dataframe(positive)
                else:
                    st.info("Aucune forte corrélation positive trouvée")
            
            with col2:
                st.markdown("**Corrélations négatives**")
                negative = star_corr[star_corr < -0.1]
                if len(negative) > 0:
                    st.dataframe(negative)
                else:
                    st.info("Aucune forte corrélation négative trouvée")
            
            # Scatter plot des corrélations les plus fortes
            if len(positive) > 0:
                top_corr_var = positive.index[0]
                st.subheader(f"Relation entre stars et {top_corr_var}")
                
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.scatterplot(data=filtered_df, x=top_corr_var, y='stars', alpha=0.5, ax=ax)
                ax.set_xlabel(top_corr_var)
                ax.set_ylabel('Note moyenne (stars)')
                ax.set_title(f'stars vs {top_corr_var}', fontsize=14, fontweight='bold')
                
                # Ajouter une ligne de régression
                sns.regplot(data=filtered_df, x=top_corr_var, y='stars', 
                           scatter=False, color='red', ax=ax)
                st.pyplot(fig)

with tab4:
    st.subheader("Exploration détaillée des données")
    
    # Sélection des colonnes à explorer
    all_columns = filtered_df.columns.tolist()
    selected_columns = st.multiselect(
        "Sélectionner les colonnes à explorer:",
        options=all_columns,
        default=all_columns[:8]
    )
    
    if selected_columns:
        # Aperçu des données
        st.dataframe(filtered_df[selected_columns].head(100))
        
        # Options d'analyse
        analysis_type = st.selectbox(
            "Type d'analyse:",
            ["Statistiques descriptives", "Valeurs manquantes", "Valeurs uniques"]
        )
        
        if analysis_type == "Statistiques descriptives":
            st.dataframe(filtered_df[selected_columns].describe().round(2))
        
        elif analysis_type == "Valeurs manquantes":
            missing_data = filtered_df[selected_columns].isna().sum()
            missing_pct = (missing_data / len(filtered_df) * 100).round(2)
            
            missing_df = pd.DataFrame({
                'Colonne': missing_data.index,
                'Valeurs manquantes': missing_data.values,
                'Pourcentage': missing_pct.values
            })
            
            st.dataframe(missing_df)
            
            # Visualisation
            if len(missing_df) > 0:
                fig, ax = plt.subplots(figsize=(10, 6))
                missing_df[missing_df['Valeurs manquantes'] > 0].set_index('Colonne')['Pourcentage'].plot(
                    kind='barh', ax=ax, color='coral'
                )
                ax.set_xlabel('Pourcentage de valeurs manquantes')
                ax.set_title('Valeurs manquantes par colonne', fontsize=14, fontweight='bold')
                st.pyplot(fig)
        
        elif analysis_type == "Valeurs uniques":
            unique_counts = filtered_df[selected_columns].nunique()
            unique_df = pd.DataFrame({
                'Colonne': unique_counts.index,
                'Valeurs uniques': unique_counts.values
            })
            st.dataframe(unique_df)

# -------------------------------
# 6. Analyse temporelle (si disponible)
# -------------------------------
st.header("📅 Analyse temporelle")

# Si vous avez des données temporelles dans vos fichiers
if data_info.get("checkins") is not None:
    checkins_data = data_info["checkins"]["data"]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution des check-ins")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Prendre un échantillon pour éviter les valeurs extrêmes
        checkin_sample = checkins_data['checkin_count'].clip(upper=checkins_data['checkin_count'].quantile(0.95))
        sns.histplot(checkin_sample, bins=30, kde=True, ax=ax, color='gold')
        ax.set_title("Distribution des check-ins (95e percentile)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Nombre de check-ins")
        ax.set_ylabel("Nombre de restaurants")
        st.pyplot(fig)
    
    with col2:
        st.subheader("Relation check-ins vs notes")
        if 'business_id' in checkins_data.columns and 'business_id' in filtered_df.columns:
            merged = filtered_df.merge(checkins_data, on='business_id', how='left')
            
            fig, ax = plt.subplots(figsize=(10, 6))
            # Limiter aux valeurs raisonnables
            plot_data = merged[
                (merged['checkin_count'] <= merged['checkin_count'].quantile(0.95)) &
                (merged['checkin_count'] > 0)
            ]
            
            sns.scatterplot(data=plot_data, x='checkin_count', y='stars', alpha=0.5, ax=ax)
            ax.set_xlabel("Nombre de check-ins")
            ax.set_ylabel("Note moyenne (stars)")
            ax.set_title("Relation entre check-ins et notes", fontsize=14, fontweight='bold')
            st.pyplot(fig)

# -------------------------------
# 7. Analyse des tips
# -------------------------------
if data_info.get("tips") is not None:
    st.header("💡 Analyse des tips")
    
    tips_data = data_info["tips"]["data"]
    
    if 'business_id' in tips_data.columns and 'business_id' in filtered_df.columns:
        tips_merged = filtered_df.merge(tips_data, on='business_id', how='left')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Distribution des tips")
            if 'num_tips' in tips_merged.columns:
                fig, ax = plt.subplots(figsize=(10, 6))
                tips_sample = tips_merged['num_tips'].clip(upper=tips_merged['num_tips'].quantile(0.95))
                sns.histplot(tips_sample, bins=30, kde=True, ax=ax, color='purple')
                ax.set_title("Distribution du nombre de tips", fontsize=14, fontweight='bold')
                ax.set_xlabel("Nombre de tips")
                ax.set_ylabel("Nombre de restaurants")
                st.pyplot(fig)
        
        with col2:
            st.subheader("Tips vs Popularité")
            if 'num_tips' in tips_merged.columns and 'review_count' in tips_merged.columns:
                fig, ax = plt.subplots(figsize=(10, 6))
                plot_data = tips_merged[
                    (tips_merged['num_tips'] <= tips_merged['num_tips'].quantile(0.95)) &
                    (tips_merged['num_tips'] > 0) &
                    (tips_merged['review_count'] <= tips_merged['review_count'].quantile(0.95))
                ]
                
                sns.scatterplot(data=plot_data, x='review_count', y='num_tips', alpha=0.5, ax=ax)
                ax.set_xlabel("Nombre de reviews")
                ax.set_ylabel("Nombre de tips")
                ax.set_title("Relation entre reviews et tips", fontsize=14, fontweight='bold')
                st.pyplot(fig)

# -------------------------------
# 8. Analyse des features utilisateurs
# -------------------------------
if data_info.get("user_features") is not None:
    st.header("👥 Analyse des caractéristiques utilisateurs")
    
    user_features = data_info["user_features"]["data"]
    
    if 'business_id' in user_features.columns and 'business_id' in filtered_df.columns:
        user_merged = filtered_df.merge(user_features, on='business_id', how='left')
        
        # Sélectionner les colonnes utilisateurs
        user_cols = [col for col in user_merged.columns if 'user' in col.lower() or 'avg_user' in col]
        
        if len(user_cols) > 0:
            st.subheader("Caractéristiques des reviewers")
            
            # Afficher les statistiques
            st.dataframe(user_merged[user_cols].describe().round(2))
            
            # Corrélations avec les notes
            if 'stars' in user_merged.columns:
                user_corr = user_merged[user_cols + ['stars']].corr()['stars'].drop('stars').sort_values(ascending=False)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Top 5 corrélations positives**")
                    st.dataframe(user_corr.head(5))
                
                with col2:
                    st.markdown("**Top 5 corrélations négatives**")
                    st.dataframe(user_corr.tail(5))
                
                # Visualisation de la meilleure corrélation
                if len(user_corr) > 0:
                    best_corr_var = user_corr.index[0]
                    st.subheader(f"Relation entre stars et {best_corr_var}")
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.scatterplot(data=user_merged, x=best_corr_var, y='stars', alpha=0.5, ax=ax)
                    ax.set_xlabel(best_corr_var)
                    ax.set_ylabel('Note moyenne (stars)')
                    ax.set_title(f'stars vs {best_corr_var}', fontsize=14, fontweight='bold')
                    st.pyplot(fig)

# -------------------------------
# 9. Export et téléchargement
# -------------------------------
st.sidebar.header("📤 Export des données")

if st.sidebar.button("Exporter les données filtrées"):
    csv = filtered_df.to_csv(index=False)
    st.sidebar.download_button(
        label="📥 Télécharger CSV",
        data=csv,
        file_name=f"yelp_filtered_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv"
    )

# -------------------------------
# 10. Informations de session
# -------------------------------
with st.expander("ℹ️ À propos des données"):
    st.write("""
    **Sources des données:** Yelp Dataset Challenge
    
    **Fichiers nettoyés utilisés:**
    1. `restaurants_complete.csv` - Données principales des restaurants
    2. `reviews_aggregated.csv` - Métriques agrégées des reviews
    3. `checkin_metrics_aggregated.csv` - Métriques des check-ins
    4. `tips_aggregated.csv` - Métriques des tips
    5. `user_json_features_by_business.csv` - Features utilisateurs
    
    **Statut:** Données nettoyées et prêtes pour l'analyse
    """)

# Note de bas de page
st.markdown("---")
st.caption("Dashboard d'analyse Yelp - Données complètes et nettoyées")