import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("WineQT.csv")

# Drop unnecessary column if present
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

X = df.drop("quality", axis=1)
y = df["quality"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=30,
    max_features="log2",
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Save model + features
joblib.dump(model, "wine_model.pkl")
joblib.dump(list(X.columns), "features.pkl")

print("Model trained and saved successfully!")