import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

# 1. Load the weather dataset
data_path = '../data/processed/final_dataset_with_weather.csv'
print(f"Loading data from {data_path}...")

if not os.path.exists(data_path):
    print(f"Error: Could not find {data_path}. Please check your path.")
    exit()

df = pd.read_csv(data_path)

# Drop any rows with missing data
# ELEVATION REMOVED
df = df.dropna(subset=['ndvi', 'temperature', 'humidity', 'wind_speed'])
print(f"Total usable records: {len(df)}")

# 2. Select ONLY the core features (NO ELEVATION)
features = ['ndvi', 'temperature', 'humidity', 'wind_speed']
X = df[features]
y = df['fire_label']

# 3. Split the data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples.")

# 4. Train the Random Forest Model
print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 5. Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("-" * 30)
print(f"MODEL ACCURACY: {accuracy * 100:.2f}%")
print("-" * 30)

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"True Non-Fires: {cm[0][0]} | False Alarms: {cm[0][1]}")
print(f"Missed Fires:   {cm[1][0]} | True Fires:   {cm[1][1]}")

print("\nFeature Importance:")
importances = model.feature_importances_
for name, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
    print(f"{name:15s}: {imp:.4f}")

# 6. Save the model to the models folder
os.makedirs("../models", exist_ok=True)
model_path = "../models/final_weather_fire_model.pkl"
joblib.dump(model, model_path)

print(f"\nModel saved successfully to {model_path}")