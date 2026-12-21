"""Render the paper's 36 signed Fig. 4 differences with the Python standard library."""

import argparse
import csv
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean

FIGURES = Path(__file__).resolve().parents[1] / "assets" / "figures"
MODELS = ("Llama-3.1-8B", "Qwen2.5-14B", "Qwen3-32B")
TASKS = {"QMSum": 124, "GovReport": 194, "arXiv": 400}
HOSTS = ("H2O", "PyramidKV", "SnapKV", "Ada-SnapKV")


def read_cells():
    cells = {}
    with (FIGURES / "summary.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["model"], row["task"], row["host"]
            score = Decimal(row["delta_fri"])
            if key in cells or not score.is_finite() or int(row["n"]) != TASKS[key[1]]:
                raise ValueError(f"Invalid or duplicate figure cell: {key}")
            cells[key] = score
    if set(cells) != set(product(MODELS, TASKS, HOSTS)):
        raise ValueError("Expected all 36 model, task and host combinations")
    return cells


def signed(score):
    return f"{score:+.3f}".replace("-", "−") if score else "0.000"


def palette(score):
    """Diverging colors with equal saturation at equal absolute change."""
    neutral = (239, 243, 247)
    endpoint = (3, 104, 101) if score >= 0 else (164, 59, 27)
    strength = min(1, (abs(float(score)) / 0.06) ** 0.72)
    rgb = [round(a + (b - a) * strength) for a, b in zip(neutral, endpoint)]
    background = "#" + "".join(f"{x:02x}" for x in rgb)
    foreground = "#ffffff" if strength >= 0.76 else "#0b2030"
    return background, foreground


def render(cells):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="588" '
        'viewBox="0 0 1120 588" role="img" aria-labelledby="title desc">',
        '  <title id="title">Change in Full-Referenced Index at 50% KV retention</title>',
        '  <desc id="desc">Each cell compares RankKV to the same host on one task. '
        'Model means weight all twelve displayed cells equally.</desc>',
        '  <rect width="1120" height="588" rx="20" fill="#f7f9fb"/>',
        '  <g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, content, size=21, weight=400, color="#142f42", anchor="start"):
        svg.append(f'    <text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{content}</text>')

    label(32, 49, "ΔFRI   /   RankKV − host", 29, 700)
    label(1086, 48, "50% KV retention", 23, 600, "#475f71", "end")
    label(32, 101, "Model", 21, 700)
    label(242, 101, "Task", 21, 700)
    label(398, 101, "n", 21, 700, anchor="end")
    for j, host in enumerate(HOSTS):
        label(500 + 168 * j, 101, host, 21, 700, anchor="middle")

    for i, model in enumerate(MODELS):
        y = 118 + 141 * i
        if i:
            svg.append(f'    <path d="M32 {y-7}H1087" stroke="#d7e0e7"/>')
        average = mean(cells[model, t, h] for t, h in product(TASKS, HOSTS))
        label(32, y + 57, model, 24, 700)
        label(32, y + 89, "mean " + signed(average), 21, 600, "#056967")
        for j, (task, n) in enumerate(TASKS.items()):
            top = y + 43 * j
            label(242, top + 27, task)
            label(398, top + 27, n, 19, 400, "#526a7a", "end")
            for k, host in enumerate(HOSTS):
                score = cells[model, task, host]
                bg, fg = palette(score)
                x = 500 + 168 * k
                svg.append(f'    <rect x="{x-82}" y="{top}" width="164" height="39" '
                           f'rx="6" fill="{bg}"/>')
                label(x, top + 27, signed(score), 23, 600, fg, "middle")
    label(32, 565, "Each mean gives equal weight to 12 cells.", 19, 400, "#475f71")
    label(1086, 565, "Figure 4  /  rounded to 0.001", 19, 400, "#475f71", "end")
    return "\n".join([*svg, "  </g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the SVG matches the CSV.")
    args = parser.parse_args()
    target = FIGURES / "summary.svg"
    content = render(read_cells()).encode("utf-8")
    if args.check:
        if target.read_bytes() != content:
            raise SystemExit("Run python3 scripts/render_summary.py to refresh summary.svg")
        print("All 36 Figure 4 cells match summary.svg.")
    else:
        target.write_bytes(content)
