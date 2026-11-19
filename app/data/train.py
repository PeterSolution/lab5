import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, prepare_data
from evaluate import evaluate_model


load_dotenv()


def train_model():
    data_path = os.getenv("DATA_PATH", "data/wine.csv")
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    seed = int(os.getenv("RANDOM_SEED", "42"))
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    model_filename = os.getenv("MODEL_FILENAME", "model.pkl")

    print("Etap 1/3: Wczytywanie i podział danych", flush=True)
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = prepare_data(df, test_size, seed)

    print("Etap 2/3: Trenowanie modelu", flush=True)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=int(os.getenv("MAX_ITER", "1000")),
                    C=float(os.getenv("C", "1.0")),
                    random_state=seed,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / model_filename
    joblib.dump(model, model_path)
    joblib.dump((X_test, y_test), model_dir / "test_data.pkl")

    print(f"Zapisano model: {model_path}", flush=True)
    print("Etap 3/3: Ewaluacja modelu", flush=True)
    accuracy = evaluate_model(model, X_test, y_test, model_dir)
    print(f"Model Accuracy: {accuracy:.4f}", flush=True)

    marker = model_dir / "training_complete.txt"
    marker.write_text("Training completed successfully.\n", encoding="utf-8")
    print("Pipeline zakończony pomyślnie.", flush=True)
    return model_path


def serve_training_status(model_dir):
    port = int(os.getenv("STATUS_PORT", "5000"))
    handler = partial(SimpleHTTPRequestHandler, directory=str(model_dir))
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    print(f"Usługa train udostępnia wyniki na porcie {port}.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    train_model()
    if os.getenv("RUN_STATUS_SERVER", "false").lower() in {"1", "true", "yes"}:
        serve_training_status(Path(os.getenv("MODEL_DIR", "models")))
