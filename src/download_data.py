"""Download the MovieLens "latest-small" dataset into the data/ folder.

Run from the project folder:
    python src/download_data.py
"""
from pathlib import Path
import shutil
import ssl
import urllib.request
import zipfile

import truststore

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

# data/ sits next to src/, so go up one level from this file
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = DATA_DIR / "ml-latest-small"

# Check the site's certificate with the operating system's own trust store
# (the same one your browser uses), so downloads work on Windows too.
SSL_CONTEXT = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def download():
    # Skip the download if the files are already there
    if (TARGET / "ratings.csv").exists():
        print(f"Already downloaded: {TARGET}")
        return

    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "ml-latest-small.zip"

    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, context=SSL_CONTEXT) as response, open(zip_path, "wb") as f:
        shutil.copyfileobj(response, f)

    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)      # creates data/ml-latest-small/
    zip_path.unlink()               # the zip isn't needed any more

    print("Done! Files:")
    for f in sorted(TARGET.iterdir()):
        print(f"  {f.name:<12} {f.stat().st_size / 1024:>7.0f} KB")


if __name__ == "__main__":
    download()