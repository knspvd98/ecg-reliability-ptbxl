"""Render saved fine-tuning histories as a dependency-free SVG."""

from __future__ import annotations

import html
import json
from pathlib import Path

COLORS = {"A": "#343a40", "B": "#1769aa", "C": "#c05a18"}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(f.read_text()) for f in sorted(a.runs.glob("seed*/?-result.json"))]
    if len(rows) != 9:
        raise ValueError(f"expected nine saved histories, got {len(rows)}")
    W, H = 1120, 560
    panels = [(60, 65, 480, 390, "Weighted BCE"), (590, 65, 480, 390, "Fold 7 HYP average precision")]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        "<style>text{font-family:Arial,sans-serif;fill:#202428}.grid{stroke:#d8dde2;stroke-width:1}.axis{stroke:#495057;stroke-width:1.2}</style>",
        '<text x="560" y="30" text-anchor="middle" font-size="20" font-weight="bold">Matched HYP fine-tuning histories</text>',
    ]
    for x, y, w, h, title in panels:
        parts += [
            f'<text x="{x + w / 2}" y="{y - 18}" text-anchor="middle" font-size="16">{html.escape(title)}</text>',
            f'<line class="axis" x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}"/>',
            f'<line class="axis" x1="{x}" y1="{y}" x2="{x}" y2="{y + h}"/>',
        ]
        for j in range(5):
            gy = y + h * j / 4
            parts.append(f'<line class="grid" x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}"/>')
        allv = [
            v
            for r in rows
            for d in r["history"]
            for v in ([d["train_loss"], d["val_loss"]] if "BCE" in title else [d["val_hyp_average_precision"]])
        ]
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.05 or 0.01
        lo -= pad
        hi += pad
        for k in range(5):
            val = hi - (hi - lo) * k / 4
            gy = y + h * k / 4
            parts.append(f'<text x="{x - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10">{val:.2f}</text>')
        for r in rows:
            hist = r["history"]
            key = r["key"]
            init = key[-1]
            color = COLORS[init]
            dash = (
                ""
                if key.startswith("seed42")
                else (' stroke-dasharray="6 3"' if key.startswith("seed43") else ' stroke-dasharray="2 3"')
            )
            series = [("train_loss", "#" + color[1:] if "BCE" in title else color)] if False else []
            series = (
                [("train_loss", 0.45), ("val_loss", 0.9)] if "BCE" in title else [("val_hyp_average_precision", 0.85)]
            )
            for field, opacity in series:
                pts = []
                for d in hist:
                    px = x + w * (d["epoch"] - 1) / 19
                    py = y + h - (d[field] - lo) / (hi - lo) * h
                    pts.append(f"{px:.1f},{py:.1f}")
                parts.append(
                    f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="1.5" opacity="{opacity}"{dash}/>'
                )
        parts.append(f'<text x="{x + w / 2}" y="{y + h + 28}" text-anchor="middle" font-size="12">Epoch</text>')
    legend = [("A", "Random", 250), ("B", "PTB-XL masked", 460), ("C", "PTB-XL + Ningbo masked", 700)]
    for init, label, x in legend:
        parts += [
            f'<line x1="{x}" y1="510" x2="{x + 24}" y2="510" stroke="{COLORS[init]}" stroke-width="3"/>',
            f'<text x="{x + 31}" y="514" font-size="12">{label}</text>',
        ]
    parts.append(
        '<text x="560" y="540" text-anchor="middle" font-size="10" fill="#5a6268">Line style marks seed: solid 42, dashed 43, dotted 44. In BCE, lighter lines are train and darker lines validation.</text>'
    )
    parts.append("</svg>")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
