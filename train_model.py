"""Train and save the heart disease prediction model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("dataset/heart.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "heart_model.joblib"


def train():
    df = pd.read_csv(DATA_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]

    selector = SelectKBest(score_func=f_classif, k=8)
    X_selected = selector.fit_transform(X, y)
    selected_features = list(X.columns[selector.get_support()])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "selector": selector,
            "features": selected_features,
        },
        MODEL_PATH,
    )

    print(f"Selected features: {selected_features}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions))
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
