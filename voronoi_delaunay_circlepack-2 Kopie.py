#!/usr/bin/env python3
"""
voronoi_delaunay_circlepack.py
--------------------------------

Erzeugt ein *organisches* Kreismuster (Circle-Packing), basierend auf der
Dualität von **Delaunay-Triangulation** und **Voronoi-Diagramm**, erweitert um
vier Levels (Tier 0–4).

* **Tier 0**: Seeds → Delaunay-Knoten (schwarze Verbindungslinien)
* **Tier 1**: Voronoi-Ecken (orange Knoten)
* **Tier 2–4**: Greedy Void-Filling mit abnehmenden Minimal­radien

Ausgabe: eigenständige SVG-Datei.

### Abhängigkeiten
- numpy
- scipy               (`scipy.spatial.Voronoi`, `Delaunay`)
- svgwrite

Installation:
```
pip install numpy scipy svgwrite
```
(Autor: ChatGPT – Mai 2025, Lizenz: MIT)
"""

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import svgwrite
from scipy.spatial import Delaunay, Voronoi

# ---------------------------------------------------------------------------
# Datenstrukturen & Hilfsfunktionen
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float
    tier: int   # 0…4

class SpatialHash:
    """Uniformes Gitter für schnelle Nachbarschaftsprüfungen."""
    def __init__(self, cell_size: float):
        self.cell = cell_size
        self._grid: dict[Tuple[int, int], List[Circle]] = {}
    def _key(self, x: float, y: float) -> Tuple[int, int]:
        return int(x // self.cell), int(y // self.cell)
    def insert(self, c: Circle) -> None:
        self._grid.setdefault(self._key(c.x, c.y), []).append(c)
    def neighbours(self, x: float, y: float) -> List[Circle]:
        kx, ky = self._key(x, y)
        nbs: List[Circle] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nbs.extend(self._grid.get((kx+dx, ky+dy), []))
        return nbs


def circles_overlap(a: Circle, b: Circle, gap: float = 0.0) -> bool:
    return (a.x-b.x)**2 + (a.y-b.y)**2 < (a.r + b.r + gap)**2

# ---------------------------------------------------------------------------
# Tier 0: Seeds & Delaunay-Radien
# ---------------------------------------------------------------------------

def generate_sites(size: Tuple[int, int], n: int, rng: random.Random) -> np.ndarray:
    w, h = size
    r_min = min(w,h)/math.sqrt(n)*0.5
    pts: List[Tuple[float, float]] = []
    attempts, max_a = 0, n*50
    while len(pts)<n and attempts<max_a:
        attempts += 1
        x,y = rng.uniform(0,w), rng.uniform(0,h)
        if all((x-sx)**2+(y-sy)**2 >= r_min**2 for sx,sy in pts):
            pts.append((x,y))
    return np.array(pts)

def build_tier0(sites: np.ndarray, spacing: float, scale_min: float, scale_max: float, rng: random.Random) -> List[Circle]:
    tri = Delaunay(sites)
    # initial: distances to nearest neighbor
    radii = [math.inf]*len(sites)
    for tri_idx in tri.simplices:
        for i in range(3):
            a,b = tri_idx[i], tri_idx[(i+1)%3]
            d = math.dist(sites[a], sites[b])
            radii[a] = min(radii[a], d/2)
            radii[b] = min(radii[b], d/2)
    circles: List[Circle] = []
    for i,(x,y) in enumerate(sites.tolist()):
        base = max(radii[i] - spacing, 0.0)
        r = base * rng.uniform(scale_min, scale_max)
        circles.append(Circle(x,y, r, tier=0))
    return circles

# ---------------------------------------------------------------------------
# Tier 1: Voronoi-Ecken
# ---------------------------------------------------------------------------

def build_tier1(sites: np.ndarray, bbox: Tuple[int,int], base_r: float, spacing: float, space: SpatialHash) -> List[Circle]:
    w,h = bbox
    vor = Voronoi(sites)
    circles: List[Circle] = []
    for vx,vy in vor.vertices:
        if not(0<=vx<=w and 0<=vy<=h):
            continue
        c = Circle(float(vx), float(vy), base_r, tier=1)
        # nur wenn freier Platz
        if all(not circles_overlap(c, nb, gap=spacing) for nb in space.neighbours(vx,vy)):
            space.insert(c)
            circles.append(c)
    return circles

# ---------------------------------------------------------------------------
# Tier 2–4: Greedy Void-Filling
# ---------------------------------------------------------------------------

def fill_level(space: SpatialHash,
               circles: List[Circle],
               bbox: Tuple[int,int],
               rng: random.Random,
               tier: int,
               min_r: float,
               max_iter: int,
               spacing: float) -> None:
    w,h = bbox
    for _ in range(max_iter):
        x,y = rng.uniform(0,w), rng.uniform(0,h)
        # überspringen, wenn in bestehendem Kreis
        if any(circles_overlap(Circle(x,y,0,tier), nb) for nb in space.neighbours(x,y)):
            continue
        # maximal möglicher Radius
        r_max = min(x, w-x, y, h-y)
        for nb in space.neighbours(x,y):
            r_max = min(r_max, math.dist((x,y),(nb.x,nb.y)) - nb.r)
        if r_max < min_r:
            continue
        r = r_max * rng.uniform(0.85,1.0)
        c = Circle(x,y, r, tier)
        space.insert(c)
        circles.append(c)

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

GREYS = ['#000000','#555555','#888888','#bbbbbb','#dddddd']

def render_svg(filename: str, circles: List[Circle], size: Tuple[int,int]) -> None:
    w,h = size
    dwg = svgwrite.Drawing(filename, size=(w,h), profile='tiny')
    for c in circles:
        dwg.add(dwg.circle(center=(c.x,c.y), r=c.r,
                           fill=GREYS[c.tier], stroke='none'))
    dwg.save()
    print(f"SVG erzeugt: {filename} ({len(circles)} Kreise)")

# ---------------------------------------------------------------------------
# Konfiguration & Ablauf
# ---------------------------------------------------------------------------

CONFIG = {
    'canvas': (1000,1000),
    'n_sites': 25,
    'spacing': 8.0,     # großzügiger Zwischenraum
    'seed': None,       # z.B. 42 für reproduzierbar
    'output': 'pattern.svg',
    'tiers': {
        0: {'scale_min': 0.5, 'scale_max': 0.6},  # kleinere größte Kreise
        1: {'base_r': 5},
        2: {'min_r': 3, 'max_iter': 50000},
        3: {'min_r': 2, 'max_iter': 100000},
        4: {'min_r': 1, 'max_iter': 200000},
    }
}


def main() -> None:
    rng = random.Random(CONFIG['seed'])
    w,h = CONFIG['canvas']
    # Tier 0
    sites = generate_sites((w,h), CONFIG['n_sites'], rng)
    tier0 = build_tier0(sites,
                        CONFIG['spacing'],
                        CONFIG['tiers'][0]['scale_min'],
                        CONFIG['tiers'][0]['scale_max'],
                        rng)
    # Spatial Hash initialisieren
    cell = max(c.r for c in tier0) + CONFIG['spacing']
    space = SpatialHash(cell)
    for c in tier0:
        space.insert(c)
    circles: List[Circle] = list(tier0)
    # Tier 1
    t1 = build_tier1(sites, (w,h),
                     CONFIG['tiers'][1]['base_r'],
                     CONFIG['spacing'],
                     space)
    circles.extend(t1)
    # Tier 2–4
    for tier in (2,3,4):
        cfg = CONFIG['tiers'][tier]
        fill_level(space, circles, (w,h), rng,
                   tier,
                   cfg['min_r'],
                   cfg['max_iter'],
                   CONFIG['spacing'])
    # SVG ausgeben
    render_svg(CONFIG['output'], circles, (w,h))

if __name__=='__main__':
    main()
