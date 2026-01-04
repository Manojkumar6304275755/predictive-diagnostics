import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Create MODELS folder if not exists
os.makedirs("../MODELS", exist_ok=True)

# Load dataset (correct relative path)
df = pd.read_csv("../DATASETS/DIABETIS.CSV/diabetes.csv")

# Split features & target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
with open("../MODELS/diabetes.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Diabetes model trained and saved successfully")