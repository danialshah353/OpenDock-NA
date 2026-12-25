from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DPI = 1200
PT_TO_PX = DPI / 72.0
WIDTH_PT, HEIGHT_PT = 504.0, 235.2
BLUE = "#4E79A7"
ORANGE = "#F28E2B"
GREEN = "#59A14F"
RED = "#E15759"
INK = "#111111"
MID_GREY = "#666666"
GRID = "#D7D7D7"
PANEL_LINE = "#D0D0D0"

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE
FIGURE_DIR = BASE / "Figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


class Artwork:
    def __init__(self, force: bool = False):
        self.scale = PT_TO_PX
        self.width_px = round(WIDTH_PT * self.scale)
        self.height_px = round(HEIGHT_PT * self.scale)
        self.image = Image.new("RGB", (self.width_px, self.height_px), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.svg: list[str] = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="7in" height="{HEIGHT_PT/72:.6f}in" viewBox="0 0 {WIDTH_PT} {HEIGHT_PT}">',
            '<rect x="0" y="0" width="504" height="235.2" fill="#FFFFFF"/>',
            '<style>text{font-family:Arial,Helvetica,sans-serif;}</style>',
        ]
        self.force = force
        normal_font = Path(r"C:\Windows\Fonts\arial.ttf")
        bold_font = Path(r"C:\Windows\Fonts\arialbd.ttf")
        if not normal_font.exists() or not bold_font.exists():
            normal_font, bold_font = "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"
        self.font_paths = {False: normal_font, True: bold_font}
        self.font_cache: dict[tuple[bool, int], ImageFont.FreeTypeFont] = {}

    def px(self, value: float) -> int:
        return round(value * self.scale)

    def font(self, size_pt: float, bold: bool = False):
        key = (bold, round(size_pt * self.scale))
        if key not in self.font_cache:
            self.font_cache[key] = ImageFont.truetype(str(self.font_paths[bold]), key[1])
        return self.font_cache[key]

    def _safe(self, path: Path):
        if path.exists() and not self.force:
            raise FileExistsError(f"Refusing to overwrite {path}. Pass --force to replace it.")

    def text(self, x: float, y: float, value: str, size: float = 8.0,
             bold: bool = False, color: str = INK, align: str = "center"):
        anchor_map = {"left": "lm", "center": "mm", "right": "rm"}
        if align not in anchor_map:
            raise ValueError(f"Unsupported alignment: {align}")
        self.draw.text((self.px(x), self.px(y)), value, fill=color,
                       font=self.font(size, bold), anchor=anchor_map[align])
        svg_anchor = {"left": "start", "center": "middle", "right": "end"}[align]
        weight = "700" if bold else "400"
        self.svg.append(
            f'<text x="{x:.3f}" y="{y:.3f}" text-anchor="{svg_anchor}" '
            f'dominant-baseline="central" font-family="Arial,Helvetica,sans-serif" '
            f'font-size="{size:.2f}" font-weight="{weight}" fill="{color}">'
            f'{html.escape(value)}</text>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float,
             color: str = INK, width: float = 0.7):
        self.draw.line((self.px(x1), self.px(y1), self.px(x2), self.px(y2)),
                       fill=color, width=max(1, self.px(width)))
        self.svg.append(
            f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
            f'stroke="{color}" stroke-width="{width:.3f}" />'
        )

    def rect(self, x1: float, y1: float, x2: float, y2: float,
             fill: str, outline: str | None = None, width: float = 0.8,
             radius: float = 0):
        box = (self.px(x1), self.px(y1), self.px(x2), self.px(y2))
        if radius:
            self.draw.rounded_rectangle(
                box, radius=self.px(radius), fill=fill, outline=outline,
                width=max(1, self.px(width)) if outline else 1
            )
        else:
            self.draw.rectangle(
                box, fill=fill, outline=outline,
                width=max(1, self.px(width)) if outline else 1
            )
        if radius:
            self.svg.append(
                f'<rect x="{x1:.3f}" y="{y1:.3f}" width="{x2-x1:.3f}" height="{y2-y1:.3f}" '
                f'rx="{radius:.3f}" ry="{radius:.3f}" fill="{fill}" '
                f'stroke="{outline or "none"}" stroke-width="{width:.3f}" />'
            )
        else:
            self.svg.append(
                f'<rect x="{x1:.3f}" y="{y1:.3f}" width="{x2-x1:.3f}" height="{y2-y1:.3f}" '
                f'fill="{fill}" stroke="{outline or "none"}" stroke-width="{width:.3f}" />'
            )

    def polygon(self, points: list[tuple[float, float]], fill: str,
                outline: str | None = None, width: float = 0.5):
        pts = [(self.px(x), self.px(y)) for x, y in points]
        self.draw.polygon(pts, fill=fill)
        if outline:
            self.draw.line(pts + [pts[0]], fill=outline, width=max(1, self.px(width)))
        spts = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        self.svg.append(
            f'<polygon points="{spts}" fill="{fill}" stroke="{outline or "none"}" '
            f'stroke-width="{width:.3f}" />'
        )

    def circle(self, x: float, y: float, radius: float, fill: str, outline: str | None = None):
        self.draw.ellipse(
            (self.px(x-radius), self.px(y-radius), self.px(x+radius), self.px(y+radius)),
            fill=fill, outline=outline or fill, width=max(1, self.px(0.35))
        )
        self.svg.append(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius:.3f}" fill="{fill}" '
            f'stroke="{outline or fill}" stroke-width="0.35" />'
        )

    def square(self, x: float, y: float, half: float, fill: str):
        self.rect(x-half, y-half, x+half, y+half, fill=fill, outline=fill, width=0.35)

    def diamond(self, x: float, y: float, half: float, fill: str):
        self.polygon([(x, y-half), (x+half, y), (x, y+half), (x-half, y)], fill=fill)

    def save(self, force: bool = False):
        outputs = [
            FIGURE_DIR / "Figure 1.tif",
            FIGURE_DIR / "Figure 1 editable.svg",
            FIGURE_DIR / "Figure 1.png",
        ]
        for p in outputs:
            self._safe(p)
        self.svg.append("</svg>")
        outputs[1].write_text("\n".join(self.svg), encoding="utf-8")
        self.image.save(outputs[0], format="TIFF", dpi=(DPI, DPI),
                        compression="tiff_lzw")
        preview = self.image.resize((2400, 1120), Image.Resampling.LANCZOS)
        preview.save(outputs[2], format="PNG", optimize=True, dpi=(2400/(WIDTH_PT/72), 1120/(HEIGHT_PT/72)))
        print(f"TIFF: {outputs[0]} ({self.width_px} x {self.height_px}, {DPI} dpi)")
        print(f"SVG: {outputs[1]}")
        print(f"Preview: {outputs[2]}")

def read_data():
    with (BASE/'Recovery.csv').open() as f:
        bench=[{'Method':r['output'],'Ligand start':('Crystal-derived' if r['start']=='Crystal' else 'Randomized'),'Top-10 success (%)':r['percent10']} for r in csv.DictReader(f) if r['dataset']=='2' and r['class']=='all']
    with (BASE/'Comparison.csv').open(encoding='utf-8-sig') as f:
        return bench, list(csv.DictReader(f))

def draw_figure(art: Artwork, bench: list[dict[str, str]], cases: list[dict[str, str]]):
    # Three panel headers.
    headers = [(0, 160, "A", "Docking workflow"),
               (168, 336, "B", "Top-10 recovery (%)"),
               (344, 504, "C", "Rank-1 ligand RMSD")]
    for x0, x1, letter, title in headers:
        art.text(x0 + 2, 11.0, letter, size=11.0, bold=True, align="left")
        art.text((x0+x1)/2, 11.0, title, size=9.6, bold=True)
        art.line(x0, 22.0, x1, 22.0, PANEL_LINE, 0.6)

    # Panel A: overview text follows the existing manuscript artwork.
    boxes = [
        (20, 34, 140, 75, "#E8EFF7",
         ["Published OpenDock core", "pose representation and sampling", "differentiable minimization"]),
        (20, 92, 140, 142, "#E7F2E8",
         ["OpenDock-NA", "RNA and DNA docking", "Vina or RLDOCK-derived score"]),
        (20, 159, 140, 207, "#FBF1E1",
         ["Paired AF3 runs", "ligand position restraints", "with VinaSF"]),
    ]
    for x1, y1, x2, y2, fill, lines in boxes:
        art.rect(x1, y1, x2, y2, fill, outline="#4A4A4A", width=0.8, radius=5.0)
        start_y = (y1+y2)/2 - (len(lines)-1)*8.3/2
        for j, line_text in enumerate(lines):
            art.text((x1+x2)/2, start_y + j*8.3, line_text, size=7.0)
    for y1, y2 in [(75, 91), (142, 158)]:
        art.line(83, y1, 83, y2-3, "#4A4A4A", 1.0)
        art.polygon([(80.5, y2-5), (85.5, y2-5), (83, y2)], fill="#4A4A4A")

    # Panel B: percentages from the entry-level analysis.
    art.rect(193, 42.5, 198.5, 48.0, BLUE)
    art.text(201.0, 45.3, "Crystal start", size=7.2, align="left")
    art.rect(258, 42.5, 263.5, 48.0, ORANGE)
    art.text(266.0, 45.3, "Random start", size=7.2, align="left")
    plot_x0, plot_x1 = 216.0, 323.0
    plot_top, plot_bottom = 62.0, 173.0
    for tick in [0, 20, 40, 60, 80]:
        x = plot_x0 + (plot_x1-plot_x0) * tick / 80
        art.line(x, plot_top, x, plot_bottom, GRID, 0.45)
        art.line(x, plot_bottom, x, plot_bottom+2.5, "#222222", 0.55)
        art.text(x, plot_bottom+9.0, str(tick), size=7.2, color=MID_GREY)
    art.line(plot_x0, plot_bottom, plot_x1, plot_bottom, "#222222", 0.75)
    method_order = ["OpenDock-VinaScore", "RL-low", "RL-high", "XDock"]
    display_names = ["OD-Vina", "RL-low", "RL-high", "XDock"]
    y_positions = [76.0, 104.0, 132.0, 160.0]
    lookup = {(row["Method"], row["Ligand start"]): row for row in bench}
    for method, label, y in zip(method_order, display_names, y_positions):
        art.text(209.0, y, label, size=7.7, align="right")
        for start, offset, color in [
            ("Crystal-derived", -4.3, BLUE),
            ("Randomized", 4.3, ORANGE),
        ]:
            row = lookup[(method, start)]
            value = float(row["Top-10 success (%)"])
            bar_end = plot_x0 + (plot_x1-plot_x0) * value / 80
            art.rect(plot_x0, y+offset-2.8, bar_end, y+offset+2.8, color)
            art.text(bar_end+1.8, y+offset, f"{value:.1f}", size=7.0, align="left")
    art.text(253, 202.0, "Dataset 2 (799 distinct entries)", size=7.3)


    art.square(358,45,2.6,BLUE)
    art.text(364,45,"Unrestrained",size=7.2,align="left")
    art.diamond(427,45,3,RED)
    art.text(433,45,"AF3 (λ = 0.5)",size=7.2,align="left")
    x=lambda n:394+10*n
    for n in range(0,11,2):
        art.line(x(n),61,x(n),173,"#555555" if n==2 else GRID,0.85)
        art.text(x(n),182,str(n),size=7)
    art.line(394,173,494,173,INK,.7)
    for i,p in enumerate(['3TD1','4K1K']):
        for k,seed in enumerate([1701,3127,5419]):
            y=69+56*i+18*k
            if k==1:art.text(357,y,p,size=7.3,bold=True)
            art.text(381,y,str(seed),size=6.9)
            u,v=[x(float(next(r for r in cases if r['PDB']==p and float(r['weight'])==lam)[f'seed_{seed}_A'])) for lam in (0,.5)]
            art.line(u,y-3,v,y+3,MID_GREY,.7)
            art.square(u,y-3,2.2,BLUE)
            art.diamond(v,y+3,2.6,RED)
    art.text(430,202,"Ligand RMSD (Å)",size=7.8)
def main():
    parser = argparse.ArgumentParser(description="Rebuild Bioinformatics Figure 1 from the accompanying tables.")
    parser.add_argument("--force", action="store_true", help="replace existing generated output files")
    args = parser.parse_args()
    bench, cases = read_data()
    artwork = Artwork(force=args.force)
    draw_figure(artwork, bench, cases)
    artwork.save(force=args.force)

if __name__ == "__main__":
    main()
