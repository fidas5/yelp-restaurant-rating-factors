import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go

# ============================================================================
# Configuration
# ============================================================================
st.set_page_config(page_title="Yelp Restaurant Ratings Analysis", layout="wide")

PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"

# ============================================================================
# Load data
# ============================================================================
@st.cache_data
def load_data():
    restaurants = pd.read_csv(DATA_DIR / "restaurants_expanded.csv")
    model_df = pd.read_csv(DATA_DIR / "restaurants_model_df.csv")
    return restaurants, model_df

restaurants, model_df = load_data()

# ============================================================================
# Title and introduction
# ============================================================================
st.title("Yelp Restaurant Ratings: What Explains the Variation?")
st.markdown("""
This dashboard explores which factors explain differences in Yelp restaurant ratings 
using data science and machine learning.
""")

# ============================================================================
# Section 1: Exploratory Data Analysis
# ============================================================================
st.header("1. Exploratory Data Analysis")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Restaurants", len(restaurants))
with col2:
    st.metric("Average Rating", f"{restaurants['stars'].mean():.2f} stars")
with col3:
    st.metric("Cities Analyzed", restaurants["city"].nunique())

# Rating distribution
st.subheader("Distribution of Restaurant Ratings")
fig_dist = px.histogram(
    restaurants,
    x="stars",
    nbins=20,
    title="How are Yelp restaurants rated?",
    labels={"stars": "Rating (stars)", "count": "Number of restaurants"}
)
st.plotly_chart(fig_dist, use_container_width=True)

# Ratings by price range
st.subheader("Ratings by Price Range")
fig_price = px.box(
    restaurants,
    x="price_range",
    y="stars",
    title="Do more expensive restaurants get higher ratings?",
    labels={"price_range": "Price range", "stars": "Rating (stars)"}
)
st.plotly_chart(fig_price, use_container_width=True)

# ============================================================================
# Section 2: Top Cities
# ============================================================================
st.header("2. Geographic Analysis")

min_restaurants = st.slider(
    "Minimum restaurants per city (to include in analysis):",
    min_value=10,
    max_value=500,
    value=100,
    step=50
)

city_stats = (
    restaurants
    .groupby("city")["stars"]
    .agg(["mean", "count"])
    .reset_index()
    .rename(columns={"mean": "avg_stars", "count": "n_restaurants"})
)
city_stats_filtered = city_stats[city_stats["n_restaurants"] >= min_restaurants]
city_stats_filtered = city_stats_filtered.sort_values("avg_stars", ascending=False)

fig_cities = px.bar(
    city_stats_filtered.head(15),
    x="avg_stars",
    y="city",
    title=f"Top 15 Cities by Average Rating (≥ {min_restaurants} restaurants)",
    labels={"avg_stars": "Average rating", "city": "City"}
)
st.plotly_chart(fig_cities, use_container_width=True)

# ============================================================================
# Section 3: Model Results
# ============================================================================
st.header("3. Machine Learning Model Results")

st.subheader("Feature Importance (Random Forest)")
st.markdown("""
Which features matter most in predicting restaurant ratings?
The chart below shows the importance of each feature as determined by a Random Forest regressor.
""")

# Placeholder for feature importance plot (you will load the saved image or recreate it here)
st.info("Feature importance plot will go here. You can load the saved PNG or recreate interactively.")

# ============================================================================
# Section 4: Key Findings
# ============================================================================
st.header("4. Key Findings")

st.markdown("""
### What explains restaurant rating variation?

1. **Review Count** is the most influential feature.
   - More-reviewed restaurants have systematically different ratings.
   
2. **Price Range** is the second most important factor.
   - Price level clearly differentiates restaurant groups by rating.
   
3. **Amenities Matter**: Delivery, takeout, good for groups/kids, outdoor seating, WiFi, and alcohol 
   all contribute to ratings.
   
4. **Location Affects Ratings**: Geographic location (city/state) explains part of the variation.

5. **Model Performance**: A Random Forest model explains about 20% of rating variance (R² ≈ 0.20).
   - This suggests that unmeasured factors (food quality, service, atmosphere) play a large role.
""")

# ============================================================================
# Section 5: Data Explorer
# ============================================================================
st.header("5. Interactive Data Explorer")

st.subheader("Search Restaurants")
selected_city = st.selectbox("Filter by city:", options=sorted(restaurants["city"].unique()))
city_data = restaurants[restaurants["city"] == selected_city]

st.write(f"Showing {len(city_data)} restaurants in {selected_city}")
st.dataframe(city_data[["name", "stars", "review_count", "price_range", "city"]].head(20))

# ============================================================================
# Footer
# ============================================================================
st.markdown("---")
st.markdown("Dashboard created as part of a data science analysis of Yelp ratings.")
