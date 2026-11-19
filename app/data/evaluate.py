import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score

from data_prep import load_data, prepare_data


load_dotenv()


def evaluate_model(model=None, X_test=None, y_test=None, model_dir=None):
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))
    model_filename = os.getenv("MODEL_FILENAME", "model.pkl")

    if model is None:
        model = joblib.load(model_dir / model_filename)
    if X_test is None or y_test is None:
        X_test, y_test = joblib.load(model_dir / "test_data.pkl")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results_path = model_dir / os.getenv("RESULTS_FILENAME", "results.txt")
    results_path.write_text(f"Model Accuracy: {accuracy:.4f}\n", encoding="utf-8")
    return accuracy


def main():
    load_dotenv()
    df = load_data(os.getenv("DATA_PATH", "data/wine.csv"))
    _, X_test, _, y_test = prepare_data(
        df,
        float(os.getenv("TEST_SIZE", "0.2")),
        int(os.getenv("RANDOM_SEED", "42")),
    )
    accuracy = evaluate_model(None, X_test, y_test)
    print(f"Model Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
