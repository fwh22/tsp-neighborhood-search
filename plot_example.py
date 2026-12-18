"""Write an SVG of the first holdout case using only standard Python."""
import json
import math
from pathlib import Path


def render(case):
    points = case["points"]
    traces = [
        ("Nearest neighbor", case["initial"], "#596E85"),
        ("Iterated 2-opt", case["tours"]["2opt"], "#2664A5"),
        ("2-opt + Or-opt + Near8", case["tours"]["2opt_or123_near8"], "#007768"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1104" height="416" viewBox="0 0 1104 416">',
        '<title>Three closed tours for the same synthetic point set</title>',
        '<rect width="1104" height="416" fill="#f6f8fa"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    for i, (name, route, color) in enumerate(traces):
        x0 = 34 + 368 * i
        assert sorted(route) == list(range(len(points)))
        pairs = list(zip(route[-1:] + route[:-1], route))
        length = sum(math.dist(points[j], points[k]) for j, k in pairs)
        xy = [(x0 + x * 300, 384 - y * 300) for x, y in points]
        path = " ".join(f"{xy[j][0]:.2f},{xy[j][1]:.2f}" for j in route)
        svg += [
            f'<text x="{x0}" y="35" fill="{color}" font-size="21" font-weight="bold">{name}</text>',
            f'<text x="{x0}" y="60" fill="#425466" font-size="16">Length {length:.5f}</text>',
            f'<polygon points="{path}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>',
        ]
        for x, y in xy:
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{color}" stroke="white" stroke-width="0.9"/>')
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    with Path("holdout/tours.jsonl").open(encoding="utf-8") as fp:
        case = json.loads(next(fp))
    assert case["instance"] == case["seed"] == 0
    Path("example.svg").write_text(render(case), encoding="utf-8", newline="\n")
