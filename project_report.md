# Factors Explaining Variation in Yelp Restaurant Ratings

## 1. Introduction

- Context: importance of online restaurant ratings for customers and businesses.
- Objective: use the Yelp Open Dataset to identify which factors explain differences in average restaurant ratings.
- Research questions:
  - How do business attributes (price, amenities) relate to restaurant ratings?
  - How much do popularity indicators (review count) and location (city/state) explain rating variation?

## 2. Data

- Source: Yelp Open Dataset (business and attributes fields). [web:44][web:47]
- Unit of analysis: one row per restaurant business.
- Main variables: stars (target), review_count, price_range, selected attributes, city, state.

## 3. Methodology

- Filter: keep businesses whose categories include “Restaurant” or “Food”.
- Feature engineering:
  - Expand `attributes` into columns (price, takeout, delivery, reservations, good for groups, good for kids, WiFi, alcohol, etc.). [web:10][web:58]
  - Recode boolean and categorical attributes into numeric features.
- Modeling:
  - Train/test split (80/20).
  - Linear regression and random forest regression to predict `stars`.
  - Evaluation: RMSE and R² on the test set. [web:73][web:76]

## 4. Exploratory Data Analysis

- Distribution of restaurant ratings (figure).
- Ratings by price range (boxplot).
- Average rating by city (barplot for cities with enough restaurants). [web:44][web:48]

## 5. Results

- Model performance table (linear vs random forest). [web:68][web:70]
- Key coefficients from linear regression (direction of effects).
- Feature importance plot from random forest:
  - Discuss top features (review_count, price_range, key attributes, city/state).

## 6. Discussion

- Interpret which factors matter most and why.
- Discuss limitations: selection bias in Yelp data, missing attributes, no causal claims. [web:68][web:71]
- How findings align with existing work on Yelp ratings.

## 7. Conclusion

- Answer the research questions.
- Suggestions for restaurant owners (e.g., investing in amenities that correlate with higher ratings).
- Possible extensions (text‑based features from reviews, time trends, more complex models).

