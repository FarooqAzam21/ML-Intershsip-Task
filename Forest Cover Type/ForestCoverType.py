# Forest Cover Type Classification
# Dataset: Covertype (UCI) / forest_dataset.csv
# Predict forest cover type based on environmental & cartographic features

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset without header
df = pd.read_csv(r"C:\Users\Farooq\Desktop\New folder (4)\InternshipTask\Forest Cover Type\forest_dataset.csv", header=None)

# Assign meaningful column names (based on UCI Covertype dataset)
column_names = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]

# Remaining columns are soil & wilderness indicators
num_features = df.shape[1] - 1  # excluding Cover_Type (last column)
extra_cols = num_features - len(column_names)
column_names += [f"Soil_Or_Wilderness_{i}" for i in range(1, extra_cols + 1)]
column_names += ["Cover_Type"]

# Apply the column names
df.columns = column_names

print("✅ Data Loaded Successfully with Proper Column Names")
print(df.head())

# Split features and target
X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {acc:.2f}")

print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(7, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greens')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature Importance
importances = model.feature_importances_
indices = importances.argsort()[-10:][::-1]

plt.figure(figsize=(8, 5))
plt.barh([X.columns[i] for i in indices], importances[indices])
plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()
