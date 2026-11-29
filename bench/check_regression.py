"""Compare identical parameter cases; refuse missing or incompatible baselines."""

import argparse
import json
import logging
from pathlib import Path


def compare(baseline, current, threshold=0.5):
    def keyed(data):
        return {item["name"]: item for item in data["benchmarks"]}

    old, new = keyed(baseline), keyed(current)
    if not old or old.keys() != new.keys():
        raise ValueError("Benchmark case sets differ or baseline is empty")
    regressions = []
    for name, case in new.items():
        if case["params"] != old[name]["params"]:
            raise ValueError("Benchmark parameters differ")
        previous = old[name]["stats"]["median"]
        ratio = case["stats"]["median"] / previous
        if ratio > 1 + threshold:
            regressions.append((name, ratio))
    return regressions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    old, new = (
        json.loads(path.read_text(encoding="utf-8")) for path in (args.baseline, args.current)
    )
    regressions = compare(old, new, args.threshold)
    for name, ratio in regressions:
        logging.error("%s: %.2fx slower", name, ratio)
    raise SystemExit(bool(regressions))


if __name__ == "__main__":
    main()
