import os
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPORT_DIR = PROJECT_ROOT / "models" / "export"

MODEL_PATH = EXPORT_DIR / "lungcare_ct_v2.onnx"

DATA_PATH = EXPORT_DIR / "lungcare_ct_v2.onnx.data"


DEFAULT_MODEL_URL = (
    "https://github.com/AcmeDev0/LungCare/"
    "releases/download/v2.0.0-onnx/"
    "lungcare_ct_v2.onnx"
)

DEFAULT_DATA_URL = (
    "https://github.com/AcmeDev0/LungCare/"
    "releases/download/v2.0.0-onnx/"
    "lungcare_ct_v2.onnx.data"
)


MODEL_URL = os.getenv(
    "ONNX_MODEL_URL",
    DEFAULT_MODEL_URL,
)

DATA_URL = os.getenv(
    "ONNX_DATA_URL",
    DEFAULT_DATA_URL,
)


def download_file(
    url: str,
    destination: Path,
):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():
        size_mb = destination.stat().st_size / 1024 / 1024

        print(f"Already available: " f"{destination.name} " f"({size_mb:.2f} MB)")

        return

    temp_path = destination.with_suffix(destination.suffix + ".tmp")

    print(f"Downloading {destination.name}...")

    request = Request(
        url,
        headers={"User-Agent": "LungCare-Deployment"},
    )

    with urlopen(
        request,
        timeout=180,
    ) as response:

        with open(
            temp_path,
            "wb",
        ) as output:

            shutil.copyfileobj(
                response,
                output,
            )

    temp_path.replace(destination)

    size_mb = destination.stat().st_size / 1024 / 1024

    print(f"Downloaded: " f"{destination.name} " f"({size_mb:.2f} MB)")


def main():

    print("=" * 60)
    print("LungCare ONNX model download")
    print("=" * 60)

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    download_file(
        MODEL_URL,
        MODEL_PATH,
    )

    download_file(
        DATA_URL,
        DATA_PATH,
    )

    print("\nONNX deployment artifacts ready.")
    print(f"Model: {MODEL_PATH}")
    print(f"Data : {DATA_PATH}")


if __name__ == "__main__":
    main()
