import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


MODELS_DIR = Path("/app/models")
TRAIN_URL = "http://train:5000/training_complete.txt"


def wait_for_training():
    last_error = None
    for attempt in range(120):
        try:
            with urlopen(TRAIN_URL, timeout=2) as response:
                status = response.read().decode("utf-8").strip()
                if status != "Training completed successfully.":
                    raise RuntimeError(f"Nieoczekiwany status usługi train: {status!r}")
                print(
                    "Potwierdzono komunikację z usługą train przez nazwę DNS "
                    "w sieci Docker Compose.",
                    flush=True,
                )
                return
        except (URLError, TimeoutError) as error:
            last_error = error
            print(f"Oczekiwanie na usługę train ({attempt + 1}/120)...", flush=True)
            time.sleep(2)

    raise RuntimeError(f"Usługa train nie odpowiedziała pod {TRAIN_URL}") from last_error


if __name__ == "__main__":
    if not MODELS_DIR.is_dir():
        raise FileNotFoundError(f"Nie znaleziono współdzielonego katalogu: {MODELS_DIR}")

    wait_for_training()
    handler = partial(SimpleHTTPRequestHandler, directory=str(MODELS_DIR))
    server = ThreadingHTTPServer(("0.0.0.0", 8080), handler)
    print("Serwer wyników działa pod adresem http://0.0.0.0:8080", flush=True)
    server.serve_forever()
