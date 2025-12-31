# scripts/download_dataset.py
from __future__ import annotations

import argparse
import os
from pathlib import Path
import urllib.request


ESOL_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
)

def download(url: str, out_path: Path, force: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"[OK] Exists: {out_path} (use --force to re-download)")
        return

    print(f"[INFO] Downloading:\n  {url}\n-> {out_path}")
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, out_path)
        print(f"[DONE] Saved to: {out_path}")
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="esol", choices=["esol"])
    parser.add_argument("--out_dir", type=str, default="../data/raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.dataset == "esol":
        out_file = out_dir / "esol_delaney.csv"
        download(ESOL_URL, out_file, force=args.force)


if __name__ == "__main__":
    main()