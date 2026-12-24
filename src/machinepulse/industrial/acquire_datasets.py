"""Acquire publicly accessible industrial bearing datasets outside Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

PADERBORN_ZENODO = "https://zenodo.org/api/records/15845309/files"
PADERBORN_FILES = {
    "K001.rar": "af6dc58283d356cd438e7738a2d525b8",
    "KI01.rar": "03429a4ab5e3768b7395d1654e55bead",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"already present: {destination} ({destination.stat().st_size} bytes)")
        return
    print(f"downloading: {url}")
    urllib.request.urlretrieve(url, destination)


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        default=r"C:\Users\My PC\NeuroLab\datasets",
    )
    parser.add_argument("--skip-large", action="store_true")
    args = parser.parse_args()

    cache = Path(args.cache)
    manifest = {
        "CWRU": {
            "status": "cached",
            "root": str(cache / "CWRU"),
            "source": "https://github.com/srigas/CWRU_Bearing_NumPy",
        },
        "Paderborn": {"status": "not_acquired", "files": {}},
        "NASA_IMS": {"status": "not_acquired", "files": {}},
    }

    paderborn = cache / "Paderborn"
    for name, expected_md5 in PADERBORN_FILES.items():
        destination = paderborn / name
        download(f"{PADERBORN_ZENODO}/{name}/content", destination)
        actual_md5 = md5(destination)
        manifest["Paderborn"]["files"][name] = {
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "md5": actual_md5,
            "verified": actual_md5 == expected_md5,
        }
    manifest["Paderborn"]["status"] = (
        "cached" if all(item["verified"] for item in manifest["Paderborn"]["files"].values()) else "checksum_failed"
    )

    if not args.skip_large:
        ims = cache / "NASA_IMS"
        destination = ims / "IMS.zip"
        download("https://data.nasa.gov/docs/legacy/IMS.zip", destination)
        manifest["NASA_IMS"]["files"]["IMS.zip"] = {
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
        }
        manifest["NASA_IMS"]["status"] = "cached"

    output = cache / "industrial_dataset_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    main()
