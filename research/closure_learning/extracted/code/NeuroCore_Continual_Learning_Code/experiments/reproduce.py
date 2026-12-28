"""Compare fresh result files with the stored ones: reproduce.py my_episodes.json my_lifetime.json ..."""

import json
import sys
from pathlib import Path

STORED = Path(__file__).resolve().parents[1] / "results"


def walk(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            yield from walk(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for k, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from walk(x, y, f"{path}[{k}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(a - b) > 1e-3 * max(1.0, abs(a)):
            yield path, a, b
    elif a != b:
        yield path, a, b


def main():
    bad = 0
    for name in sys.argv[1:]:
        new = json.loads(Path(name).read_text())
        seeds = {int(s) for s in new["seeds"]}
        for file in sorted(STORED.glob("*.json")):
            old = json.loads(file.read_text())
            if "per_seed" not in old or not seeds <= set(old["seeds"]):
                continue
            kind = lambda d: type(d["per_seed"][0]["methods"]["frozen"])  # noqa: E731  episodes: list, lifetimes: dict
            if kind(old) is not kind(new):
                continue
            stored = {r["seed"]: r for r in old["per_seed"]}
            found = [d for r in new["per_seed"] for d in walk(r["methods"], stored[r["seed"]]["methods"], str(r["seed"]))]
            bad += len(found)
            print(f"{name} against {file.name}: {'Reproduced.' if not found else f'{len(found)} differences, first {found[0]}'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
