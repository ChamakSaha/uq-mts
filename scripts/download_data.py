"""Download the three benchmark files into data/raw/ and check their SHA-256 checksums.

The data files are not stored in this repository (they belong to their original authors, see
data/README.md). This script fetches the Time-Series-Library (TSLib) copies, the exact files used
for the reported results, and checks each one against the checksum pinned in uqmts/config.py.

    python scripts/download_data.py            # download missing files
    python scripts/download_data.py --force    # download again even if the files exist
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uqmts.config import DATA_DIR, DATASETS  # noqa: E402

HF = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
SOURCES = {   # first URL is tried first; later ones are fallbacks
    "ETTh2": [f"{HF}/ETT-small/ETTh2.csv",
              "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv"],
    "Exchange": [f"{HF}/exchange_rate/exchange_rate.csv"],
    "ILI": [f"{HF}/illness/national_illness.csv"],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, meta in DATASETS.items():
        path = DATA_DIR / meta["file"]
        if path.exists() and not force and sha256(path) == meta["sha256"]:
            print(f"[ok]   {name:8s} already present, checksum matches")
            continue
        for url in SOURCES[name]:
            try:
                print(f"[get]  {name:8s} {url}")
                urllib.request.urlretrieve(url, path)
            except Exception as e:  # noqa: BLE001
                print(f"       failed: {e}")
                continue
            if sha256(path) == meta["sha256"]:
                print(f"[ok]   {name:8s} checksum matches")
                break
            print("       downloaded, but the checksum differs from the file used for the paper")
        else:
            ok = False
            print(f"[FAIL] {name}: download {meta['file']} by hand (see data/README.md) into {DATA_DIR}")
    if not ok:
        sys.exit(1)
    print("All data files are ready.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
