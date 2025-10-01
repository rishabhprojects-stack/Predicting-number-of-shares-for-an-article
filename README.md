Predicting Number of Shares for Online News Articles

📌 Project Overview
This project aims to predict the number of shares an online news article will receive based on its content and metadata. The dataset comes from the Online News Popularity dataset on Kaggle, which contains ~40,000 news articles published by Mashable over two years.
Predicting shares is challenging due to extreme skewness, outliers, and the fact that most traditional models perform no better than predicting the mean.
📂 Dataset
Source: Online News Popularity (Kaggle)
Shape: 39,644 rows × 61 columns
Target Variable: shares (number of shares an article received on social media)
Features:
Article content features (tokens, images, videos, keywords)
Sentiment analysis features (polarity, subjectivity)
Topic modeling features (LDA components)
Publication details (day of week, data channel, etc.)
🔎 Data Preprocessing
Cleaning
Removed duplicates and missing values (none found).
Dropped irrelevant metadata (url, timedelta).
Exploratory Analysis
Target variable shares is highly skewed → log-transformation applied.
Content channels (tech, world, business, etc.) show variation in average shares.
Weak correlations between most features and target.
Feature Engineering
Created weekday and channel categorical encodings.
Feature selection using:
Correlation filtering (drop features with |corr| < 0.01).
Variance Inflation Factor (remove multicollinear features, VIF > 10).
Random Forest feature importance (kept top ~30 features).

🏗️ Models Tested
1. Baseline Models
Mean Predictor: Predicting average shares → surprisingly competitive.
2. Random Forest Regressor
GridSearchCV for hyperparameter tuning.
Performance:
RMSE ≈ 11,000
R² ≈ -0.01 (no better than baseline)
3. LightGBM Regressor
Log-transformed target.
Early stopping and tuned parameters.
Performance: Similar to Random Forest (weak predictive power).
4. Neural Network (MLP Regressor)
Architecture: 3 hidden layers (128 → 64 → 32), ReLU activation.
Training with standardized features.
Performance:
RMSE ≈ 11,500
R² ≈ -0.10 (worse than baseline)

📊 Results & Insights
Models struggled to outperform a simple mean predictor.
Target distribution is extremely noisy and skewed, making regression difficult.
Feature correlations with shares are very weak, limiting predictive power.
Outliers (viral articles) dominate the distribution, making prediction unstable.

🚀 Next Steps
Potential improvements include:
Framing the problem as a classification task (e.g., “low”, “medium”, “high” shares).
Using quantile regression to predict share ranges instead of exact counts.
Advanced models like XGBoost with custom loss functions.
Applying time-based splits (train/test by publish date) to mimic real-world scenarios.
