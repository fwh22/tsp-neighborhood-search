"""Compare TSP search neighborhoods on reproducible, synthetic Euclidean instances.

Usage: python tsp_neighborhoods.py --out results
The experiment uses Python 3.10+ and the standard library only.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics


def geometry(points):
    return [[math.dist(a, b) for b in points] for a in points]


def measured(tour, d):
    """Validate a permutation and sum all edges, including the closing edge."""
    if sorted(tour) != list(range(len(d))):
        raise ValueError("not a permutation")
    return math.fsum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


def nearest(d, start):
    """Construct a nearest-neighbor tour with ties broken by vertex ID."""
    route = [start]
    rest = set(range(len(d))) - {start}
    while rest:
        v = min(rest, key=lambda j: (d[route[-1]][j], j))
        rest.remove(v)
        route.append(v)
    return route


def two_opt(t, d, left):
    # First improvement among unordered pairs of non-adjacent edges.
    n = len(t)
    used = 0
    for i in range(n - 2):
        a, b = t[i], t[i + 1]
        for j in range(i + 2, n - int(i == 0)):
            c, e = t[j], t[(j + 1) % n]
            used += 1
            gain = d[a][b] + d[c][e] - d[a][c] - d[b][e]
            if gain > 1e-10:
                return t[:i + 1] + t[i + 1:j + 1][::-1] + t[j + 1:], used, gain
            if used == left:
                return None, used, 0.0
    return None, used, 0.0


def relocate(t, d, left, width, neighbors=None):
    # Rotate the cycle so a contiguous block can also straddle the array boundary.
    n, used = len(t), 0
    for i in range(n):
        v = t[i:] + t[:i]
        a, x, y, b = v[-1], v[0], v[width-1], v[width]
        reconnect = d[a][x] + d[y][b] - d[a][b]
        for j in range(width, n-1):
            u, w = v[j], v[j+1]
            # With filtering, at least one new connection has a nearby endpoint.
            # A skipped pair has no exact move evaluation. Filtering still costs time.
            if neighbors is not None and u not in neighbors[x] and w not in neighbors[y]:
                continue
            used += 1
            gain = reconnect + d[u][w] - d[u][x] - d[y][w]
            if gain > 1e-10:
                return v[width:j+1] + v[:width] + v[j+1:], used, gain
            if used == left:
                return None, used, 0.0
    return None, used, 0.0


def bridge(t, rng):
    """Perturb a cycle by reconnecting four path segments."""
    i, j, k, m = sorted(rng.sample(range(len(t)), 4))
    a, b, c, e = t[i:j], t[j:k], t[k:m], t[m:]+t[:i]
    return a + e + c + b


def search(d, start, seed, budget, max_width, neighbors=None):
    """Run iterated first-improvement search and return the best feasible tour.

    One exact move evaluation or one bridge perturbation spends one unit.
    Skipped candidates spend no units. This does not equalize wall time.
    A maximum relocation width of zero disables the Or-opt stage.
    """
    if budget < 1 or not 0 <= max_width <= len(start) - 2:
        raise ValueError("invalid budget or relocation width")
    rng = random.Random(seed)
    route = best = start[:]
    value = best_value = measured(route, d)
    used = 0
    width = 0
    while used < budget:
        if width == 0:
            candidate, cost, gain = two_opt(route, d, budget-used)
        else:
            candidate, cost, gain = relocate(route, d, budget-used, width, neighbors)
        used += cost
        if candidate is not None:
            new_value = measured(candidate, d)
            if not math.isclose(value - new_value, gain, rel_tol=1e-8, abs_tol=1e-9):
                raise ArithmeticError("incremental length failed independent verification")
            route, value = candidate, new_value
            if value < best_value:
                best, best_value = route, value
            width = 0
        elif width < max_width:
            width += 1
        elif used < budget:
            route = bridge(best, rng)
            value = measured(route, d)
            width = 0
            used += 1
    if used != budget or measured(best, d) > measured(start, d) + 1e-10:
        raise ArithmeticError("search invariant failed")
    return best


def nearby(d, k=8):
    """For each node, cache its k nearest *other* nodes."""
    if not 1 <= k < len(d):
        raise ValueError("k must be between 1 and n - 1")
    return [
        set(sorted((j for j in range(len(d)) if i != j), key=row.__getitem__)[:k])
        for i, row in enumerate(d)
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results"), help="new output folder")
    ap.add_argument("--phase", choices=["pilot", "holdout"], default="holdout",
                    help="30 pilot instances or 50 holdout instances")
    ap.add_argument("--seeds", type=int, default=3, help="number of starts per instance")
    ap.add_argument("--nodes", type=int, default=50, help="nodes per instance")
    ap.add_argument("--budget", type=int, default=60000, help="move evaluations per run")
    a = ap.parse_args()
    if a.nodes < 10 or min(a.seeds, a.budget) < 1:
        ap.error("need at least 10 cities and positive seeds and budget")
    if a.out.exists():
        ap.error(f"{a.out} already exists. Pass a fresh directory to --out.")
    a.out.mkdir(parents=True, exist_ok=False)
    levels = {"2opt": 0, "2opt_or1": 1, "2opt_or123": 3}
    start_id, instances = 19000, 30
    if a.phase == "holdout":
        start_id, instances = 74000, 50
        levels["2opt_or123_near8"] = 3
    rows = []
    with (a.out/"tours.jsonl").open("w", encoding="utf-8", newline="\n") as fp:
        for instance in range(instances):
            rng = random.Random(start_id + instance)
            points = [(rng.random(), rng.random()) for _ in range(a.nodes)]
            d = geometry(points)
            near8 = nearby(d)
            for seed in range(a.seeds):
                start = nearest(d, random.Random(seed).randrange(a.nodes))
                tours = {k:search(d, start, seed, a.budget, m,
                                  near8 if k.endswith("near8") else None)
                         for k,m in levels.items()}
                fp.write(json.dumps(dict(instance=instance, seed=seed, points=points,
                                         initial=start, tours=tours))+"\n")
                row = dict(instance=instance, seed=seed, initial=measured(start, d))
                row.update({k:measured(t,d) for k,t in tours.items()})
                rows.append(row)
    with (a.out/"paired.csv").open("w", newline="", encoding="utf-8") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    means = {k:statistics.mean(r[k] for r in rows) for k in levels}
    stats = {}
    for k, avg in means.items():
        change = [r["2opt"]-r[k] for r in rows]
        stats[k] = dict(mean_length=avg, pct_shorter_vs_2opt=100*(1-avg/means["2opt"]),
                        shorter=sum(x>1e-9 for x in change),
                        tied=sum(abs(x)<=1e-9 for x in change),
                        longer=sum(x< -1e-9 for x in change))
    summary = dict(phase=a.phase, first_instance_seed=start_id,
                   nodes=a.nodes, instances=instances, seeds=a.seeds, budget=a.budget,
                   pairs=len(rows), methods=stats)
    s = json.dumps(summary, indent=2)
    (a.out/"summary.json").write_text(s+"\n",encoding="utf-8",newline="\n")
    print(s)


if __name__ == "__main__":
    main()
