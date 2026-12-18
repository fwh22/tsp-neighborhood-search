"""Regenerate points and independently recompute tour lengths and summary metrics."""
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "paired.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    samples = (folder / "tours.jsonl").read_text(encoding="utf-8").splitlines()
    n = summary["nodes"]
    methods = summary["methods"]
    phase = summary["phase"]
    require(phase in ("pilot", "holdout"), "unknown phase")
    expected_methods = {"2opt", "2opt_or1", "2opt_or123"}
    if phase == "holdout":
        expected_methods.add("2opt_or123_near8")
    require(set(methods) == expected_methods, "unexpected methods")
    require(summary["instances"] == (50 if phase == "holdout" else 30), "instance count")
    require(summary["first_instance_seed"] == (74000 if phase == "holdout" else 19000),
            "coordinate seed")
    counts = {k: [] for k in methods}
    identities = set()
    require(len(rows) == len(samples) == summary["pairs"], "row count")
    for row, line in zip(rows, samples):
        case = json.loads(line)
        uid = int(row["instance"]), int(row["seed"])
        require(uid == (case["instance"], case["seed"]), "ID mismatch")
        identities.add(uid)
        rnd = random.Random(summary["first_instance_seed"] + uid[0])
        xy = [[rnd.random(), rnd.random()] for _ in range(n)]
        require(case["points"] == xy, "instance mismatch")
        first = random.Random(uid[1]).randrange(n)
        require(case["initial"][0] == first, "invalid start")
        rest = set(range(n))
        rest.remove(first)
        previous = first
        for node in case["initial"][1:]:
            closest = min(rest, key=lambda j: (math.dist(xy[previous], xy[j]), j))
            require(node == closest, "invalid initial tour")
            rest.remove(node)
            previous = node
        require(set(case["tours"]) == set(methods), "missing method")
        for name, route in {"initial":case["initial"], **case["tours"]}.items():
            require(sorted(route) == list(range(n)), f"invalid tour {uid} {name}")
            length = 0.
            for j, b in enumerate(route):
                a = route[j-1]
                length += math.hypot(xy[a][0]-xy[b][0], xy[a][1]-xy[b][1])
            require(abs(length - float(row[name])) < 1e-9, f"wrong length {uid} {name}")
            if name != "initial":
                require(length <= float(row["initial"]) + 1e-9, "lost best-so-far tour")
                counts[name].append(length)
    expected = {(i,j) for i in range(summary["instances"]) for j in range(summary["seeds"])}
    require(identities == expected and len(rows) == len(expected), "incomplete pairs")
    for k, series in counts.items():
        mean = statistics.mean(series)
        require(abs(mean-methods[k]["mean_length"]) < 1e-9, k)
        change = 100*(1-mean/statistics.mean(counts["2opt"]))
        require(abs(change-methods[k]["pct_shorter_vs_2opt"]) < 1e-9, k)
        diff = [a-b for a,b in zip(counts["2opt"], series)]
        require(sum(v>1e-9 for v in diff)==methods[k]["shorter"],k)
        require(sum(abs(v)<=1e-9 for v in diff)==methods[k]["tied"],k)
        require(sum(v< -1e-9 for v in diff)==methods[k]["longer"],k)
    print("Verified", len(rows), "paired runs and", len(rows)*len(methods), "final tours")
    if "2opt_or123_near8" in methods:
        ref, near = counts["2opt_or123"], counts["2opt_or123_near8"]
        diff = [x-y for x,y in zip(ref,near)]
        print("Near8 vs unfiltered, % shorter:", 100*(1-statistics.mean(near)/statistics.mean(ref)))
        print("Shorter / equal / longer:",sum(x>1e-9 for x in diff),
              sum(abs(x)<=1e-9 for x in diff),sum(x< -1e-9 for x in diff))


if __name__ == "__main__":
    verify(sys.argv[1] if len(sys.argv)>1 else "results")
