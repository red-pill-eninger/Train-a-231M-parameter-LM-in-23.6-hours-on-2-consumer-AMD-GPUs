"""Draw the loss / MFU curves of a run as SVG and PNG, in the style of the reference repo.

Data (both written by harness/train.py):
  results/<run>/steps.jsonl   training loss, tokens/s, MFU every log_every steps
  results/<run>/log.jsonl     validation loss at every eval

Style (same as the reference chart in nova-1b): white ground, ink #191919, muted grey for
axes text, one accent colour per series, y-grid only, no spines, left-aligned title, end
markers with labels. No matplotlib on this box, so the SVG is written by hand and the PNG
is rendered with PIL from the same primitives.

Usage: python scripts/plot_loss.py [--run results/<run>] [--out docs]
"""
from __future__ import annotations

import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, GREEN, FAINT = "#257de0", "#00b894", "#b9cfe8"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"

W, H = 1000, 640
L, R = 80, W - 168
A_TOP, A_BOT = 96, 396
B_TOP, B_BOT = 470, 556
X_LAB = 580


class Canvas:
    def __init__(self):
        self.ops = []

    def poly(self, pts, color, width, dash=None):
        self.ops.append(("poly", pts, color, width, dash))

    def text(self, x, y, s, color=INK, size=11, anchor="start", bold=False):
        self.ops.append(("text", x, y, s, color, size, anchor, bold))

    def circle(self, x, y, r, color):
        self.ops.append(("circle", x, y, r, color))

    def line(self, x1, y1, x2, y2, color, width=1, dash=None):
        self.ops.append(("poly", [(x1, y1), (x2, y2)], color, width, dash))


def svg(c: Canvas, path: str) -> None:
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
           'font-family="Helvetica,Arial,sans-serif">' % (W, H, W, H),
           '<rect width="%d" height="%d" fill="white"/>' % (W, H)]
    for op in c.ops:
        if op[0] == "poly":
            _, pts, color, width, dash = op
            p = " ".join("%.1f,%.1f" % (x, y) for x, y in pts)
            d = ' stroke-dasharray="%s"' % dash if dash else ""
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="%.2f" '
                       'stroke-linejoin="round" stroke-linecap="round"%s/>' % (p, color, width, d))
        elif op[0] == "text":
            _, x, y, s, color, size, anchor, bold = op
            s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            out.append('<text x="%.1f" y="%.1f" fill="%s" font-size="%.1f" text-anchor="%s"%s>%s</text>'
                       % (x, y, color, size, anchor, ' font-weight="bold"' if bold else "", s))
        elif op[0] == "circle":
            _, x, y, r, color = op
            out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="white" stroke-width="2"/>'
                       % (x, y, r, color))
    out.append("</svg>")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")


def png(c: Canvas, path: str, scale: int = 2) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W * scale, H * scale), "white")
    d = ImageDraw.Draw(img)
    fonts: dict = {}

    def font(size, bold):
        key = (size, bold)
        if key not in fonts:
            fonts[key] = ImageFont.truetype(FONT_B if bold else FONT, int(size * scale))
        return fonts[key]

    for op in c.ops:
        if op[0] == "poly":
            _, pts, color, width, dash = op
            p = [(x * scale, y * scale) for x, y in pts]
            if dash:
                for (x1, y1), (x2, y2) in zip(p, p[1:]):
                    d.line([(x1, y1), (x2, y2)], fill=color, width=max(1, int(width * scale)))
            else:
                d.line(p, fill=color, width=max(1, int(round(width * scale))), joint="curve")
        elif op[0] == "text":
            _, x, y, s, color, size, anchor, bold = op
            f = font(size, bold)
            wpx = d.textlength(s, font=f)
            ax = x * scale
            ax = ax - wpx if anchor == "end" else (ax - wpx / 2 if anchor == "middle" else ax)
            d.text((ax, y * scale - size * scale * 0.82), s, fill=color, font=f)
        elif op[0] == "circle":
            _, x, y, r, color = op
            d.ellipse([(x - r) * scale, (y - r) * scale, (x + r) * scale, (y + r) * scale],
                      fill=color, outline="white", width=2 * scale)
    img.save(path)


def build(steps: list, logs: list) -> Canvas:
    c = Canvas()
    tmax = max(r["tokens"] for r in logs)
    x = lambda t: L + (R - L) * t / tmax

    # ---- panel A: loss ----
    ya, yb = 3.0, 5.4
    yA = lambda v: A_BOT - (A_BOT - A_TOP) * (min(max(v, ya), yb) - ya) / (yb - ya)
    c.text(L - 66, 34, "The loss falls fast, then flattens where extra tokens stop paying", INK, 17, bold=True)
    c.text(L - 66, 57, "d1024_L16_muon, 231M parameters, 4.6B tokens, 2x Radeon RX 9070 XT (DDP): "
                       "validation loss every 25M tokens, training loss every 25 steps",
           MUTED, 11)
    c.text(L - 66, A_TOP - 14, "loss (nats per token)", MUTED, 10.5)
    for v in (3.0, 3.5, 4.0, 4.5, 5.0, 5.4):
        yy = yA(v)
        c.line(L, yy, R, yy, GRID, 1)
        c.text(L - 8, yy + 4, "%.1f" % v, MUTED, 10, anchor="end")
    train = [(r["tokens"], r["train_loss"]) for r in steps if r["tokens"] >= 2.0e7]
    c.poly([(x(t), yA(v)) for t, v in train], FAINT, 1.4)
    val = [(r["tokens"], r["val_loss"]) for r in logs]
    c.poly([(x(t), yA(v)) for t, v in val], BLUE, 2.4)
    c.circle(x(val[-1][0]), yA(val[-1][1]), 5, BLUE)
    c.text(R + 12, yA(val[-1][1]) + 2, "val %.3f" % val[-1][1], BLUE, 11.5, bold=True)
    c.text(R + 12, yA(val[-1][1]) + 18, "3.1663 full set", MUTED, 9.5)
    c.text(x(val[0][0]) + 8, yA(val[0][1]) + 14, "training loss (faint)", MUTED, 9.5)
    star = next(r for r in logs if r["val_loss"] <= 4.831363)
    c.line(x(star["tokens"]), A_TOP, x(star["tokens"]), A_BOT, MUTED, 1, dash="3,3")
    c.text(x(star["tokens"]) + 8, A_TOP + 14, "L* = 4.83 crossed at 50M tokens, 16 minutes in", MUTED, 10.5)
    c.text(x(3.2e9), A_BOT - 12, "last 0.55B tokens: -0.01 nat", MUTED, 10, anchor="middle")

    # ---- panel B: MFU ----
    yb0, yb1 = 0.30, 0.44
    yB = lambda v: B_BOT - (B_BOT - B_TOP) * (min(max(v, yb0), yb1) - yb0) / (yb1 - yb0)
    c.text(L - 66, B_TOP - 14, "MFU, % of the measured 98.94 TFLOP/s bf16 GEMM peak", MUTED, 10.5)
    c.text(R, B_TOP - 14, "dips are the 184 validation runs (19 s each)", MUTED, 9.5, anchor="end")
    for v in (0.32, 0.36, 0.40, 0.44):
        yy = yB(v)
        c.line(L, yy, R, yy, GRID, 1)
        c.text(L - 8, yy + 4, "%d%%" % round(v * 100), MUTED, 10, anchor="end")
    mfu = [(r["tokens"], r["mfu"]) for r in steps]
    c.poly([(x(t), yB(v)) for t, v in mfu], "#cdeee2", 1.2)
    med = [float(sorted(m for _, m in mfu[max(0, i - 7):i + 8])[len(mfu[max(0, i - 7):i + 8]) // 2])
           for i in range(len(mfu))]
    c.poly([(x(t), yB(v)) for (t, _), v in zip(mfu, med)], GREEN, 2.0)
    c.circle(x(mfu[-1][0]), yB(med[-1]), 5, GREEN)
    c.text(R + 12, yB(med[-1]) + 4, "42.0%", GREEN, 11.5, bold=True)

    # ---- x axis ----
    for t in (0, 1e9, 2e9, 3e9, 4e9):
        xx = x(t)
        c.line(xx, B_BOT, xx, B_BOT + 5, MUTED, 1)
        c.text(xx, X_LAB, ("%dB" % round(t / 1e9)) if t else "0", MUTED, 10, anchor="middle")
    c.text(R, X_LAB, "tokens", MUTED, 10, anchor="end")
    c.text(L - 66, H - 14, "5.66 GB VRAM per card, 131,072-token batch, 55,922 tokens/s. Data: "
                            "results/<run>/{steps,log}.jsonl, docs/data/*.csv", MUTED, 9.5)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("results", "d1024_L16_muon_4p6B_ddp2"))
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    run = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    steps = [json.loads(l) for l in open(os.path.join(run, "steps.jsonl"))]
    logs = [json.loads(l) for l in open(os.path.join(run, "log.jsonl"))]
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    c = build(steps, logs)
    svg(c, os.path.join(out, "images", "loss_curve.svg"))
    png(c, os.path.join(out, "images", "loss_curve.png"))
    with open(os.path.join(out, "data", "training-loss.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokens", "step", "train_loss", "tok_per_s", "mfu"])
        for r in steps:
            w.writerow([r["tokens"], r["step"], "%.4f" % r["train_loss"],
                        "%.0f" % r["tok_per_s"], "%.4f" % r["mfu"]])
    with open(os.path.join(out, "data", "validation-loss.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokens", "step", "val_loss", "tok_per_s", "mfu", "vram_gb", "lr"])
        for r in logs:
            w.writerow([r["tokens"], r["step"], "%.4f" % r["val_loss"], "%.0f" % r["tok_per_s"],
                        "%.4f" % r["mfu"], "%.2f" % r["vram_gb"], "%.3e" % r["lr"]])
    print("[plot] wrote %s/images/loss_curve.{svg,png} and %s/data/*.csv" % (out, out), flush=True)


if __name__ == "__main__":
    main()
