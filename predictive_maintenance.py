import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# STEP 1: Generate Fake Sensor Data
# -----------------------------
np.random.seed(42)

n_samples = 300

data = pd.DataFrame({
    "temperature": np.random.normal(70, 10, n_samples),
    "vibration": np.random.normal(50, 15, n_samples),
    "pressure": np.random.normal(30, 5, n_samples)
})

# Create failure condition (this is the "real-world logic")
data["failure"] = (
    (data["temperature"] > 85) |
    (data["vibration"] > 80)
).astype(int)

print("\nSample Data:\n", data.head())

# -----------------------------
# STEP 2: Split Data
# -----------------------------
X = data[["temperature", "vibration", "pressure"]]
y = data["failure"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -----------------------------
# STEP 3: Train Model
# -----------------------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"\nModel Accuracy: {accuracy:.2f}")

# -----------------------------
# STEP 4: Predict a New Case
# -----------------------------
new_sample = pd.DataFrame({
    "temperature": [90],
    "vibration": [85],
    "pressure": [40]
})

prediction = model.predict(new_sample)

print("\nPrediction (1 = Failure, 0 = Safe):", prediction[0])

# -----------------------------
# STEP 5: Explain WHY (KEY PART)
# -----------------------------
importance = model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance (WHY it failed):")
print(importance_df)
print("\nTop Cause of Failure:", importance_df.iloc[0]["Feature"])

# -----------------------------
# STEP 6: Visualization+
# -----------------------------
plt.bar(importance_df["Feature"], importance_df["Importance"])
plt.title("Feature Importance (Failure Causes)")
plt.xlabel("Sensors")
plt.ylabel("Importance")
plt.show()