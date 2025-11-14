# ===============================
# Classifying Weather Using ML
# ===============================

# --- Importing Libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    accuracy_score,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib

# --- Loading Data ---
data = pd.read_csv('WeatherData.csv')

# --- Preprocessing ---
# Drop date/time column
data.drop(['Date/Time'], axis=1, inplace=True)

# Simplify weather categories
data['Weather'] = data['Weather'].apply(lambda x: "Cloudy" if "Cloudy" in x else x)
data['Weather'] = data['Weather'].apply(lambda x: "Clear" if "Clear" in x else x)
data['Weather'] = data['Weather'].apply(lambda x: "Snow" if "Snow" in x else x)
data['Weather'] = data['Weather'].apply(lambda x: "Rain" if "Rain" in x else x)
data['Weather'] = data['Weather'].apply(lambda x: "Fog" if "Fog" in x else x)
data['Weather'] = data['Weather'].apply(
    lambda x: "other" if x in ['Drizzle', 'Haze', 'Freezing Drizzle', 'Freezing Drizzle,Haze', 'Thunderstorms'] else x
)

# Convert weather labels to numeric values
mapping = {"Clear": 0, "Rain": 1, "Snow": 2, "Fog": 3, "other": 4, "Cloudy": 5}
data['Weather'] = data['Weather'].map(mapping)

# --- Splitting Data ---
X = data.drop(['Weather'], axis=1)
y = data['Weather']

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=23)

# --- Decision Tree Classifier ---
dtc = DecisionTreeClassifier(max_depth=22)
dtc.fit(X_train, y_train)

# Predictions
y_pred_train_dtc = dtc.predict(X_train)
y_pred_test_dtc = dtc.predict(X_test)

# Evaluate Decision Tree
print("Decision Tree Classifier:")
print(f"Train Accuracy: {accuracy_score(y_train, y_pred_train_dtc):.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_test_dtc):.4f}")
print("R2 Score:", r2_score(y_train, y_pred_train_dtc))
print()

# --- Logistic Regression ---
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

y_pred_train_log = log_reg.predict(X_train)
y_pred_test_log = log_reg.predict(X_test)

print("Logistic Regression:")
print(f"Train Accuracy: {accuracy_score(y_train, y_pred_train_log):.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_test_log):.4f}")
print()

# --- Random Forest Pipeline ---
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalize features
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

pipeline.fit(X_train, y_train)
y_pred_rf = pipeline.predict(X_test)

print("Random Forest Pipeline Results:")
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print()

# --- Save Model ---
joblib.dump(pipeline, 'weather_classification_pipeline.pkl')
print("Model saved as 'weather_classification_pipeline.pkl'")
