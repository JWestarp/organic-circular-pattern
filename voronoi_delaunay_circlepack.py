#!/usr/bin/env python3
"""
voronoi_delaunay_circlepack.py
--------------------------------

Erzeugt ein *organisches* Kreismuster (Circle‑Packing), das explizit an die
Dualität von **Delaunay‑Triangulation** und **Voronoi‑Diagramm** gekoppelt ist.

* **Tier 0** (große Kreise) liegen auf den *Seeds*, deren Delaunay‑Kanten die
  schwarzen Linien im Referenz‑PNG bilden.
* **Tier 1** (mittelgroße Kreise) liegen auf den *Voronoi‑Ecken* – den orange
  markierten Knotenpunkten.
* **Tier 2** (optionale, kleine Kreise) füllen verbleibende Leerräume durch ein
  einfaches Greedy‑Verfahren.

Die Ausgabe ist eine eigenständige SVG‑Datei.

### Abhängigkeiten
* numpy
* scipy               (`scipy.spatial.Voronoi` / `Delaunay`)
* svgwrite

Installieren z. B. mit:
```
pip install numpy scipy svgwrite
```

(Autor: ChatGPT – Mai 2025, Lizenz: MIT)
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
    """Unveränderlicher Kreis – dient sowohl der Kollisionsprüfung als auch dem
    SVG‑Export."""
    x: float
    y: float
    r: float
    tier: int  # 0 = Seed / Delaunay, 1 = Voronoi‑Ecke, 2 = Füller


class SpatialHash:
    """Einfache uniforme Gitter‑Hash‑Map, um Nachbarschaftsabfragen zu beschleunigen."""

    def __init__(self, cell_size: float):
        self.cell_size = cell_size
        self._grid: dict[Tuple[int, int], List[Circle]] = {}

    def _key(self, x: float, y: float) -> Tuple[int, int]:
        return int(x // self.cell_size), int(y // self.cell_size)

    def insert(self, c: Circle) -> None:
        self._grid.setdefault(self._key(c.x, c.y), []).append(c)

    def neighbours(self, c: Circle) -> List[Circle]:
        cx, cy = self._key(c.x, c.y)
        neighbours: List[Circle] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbours.extend(self._grid.get((cx + dx, cy + dy), []))
        return neighbours


def circles_overlap(a: Circle, b: Circle, gap: float = 0.0) -> bool:
    """Prüft, ob sich zwei Kreise (unter Berücksichtigung eines zusätzlichen Abstands) überschneiden."""
    return (a.x - b.x) ** 2 + (a.y - b.y) ** 2 < (a.r + b.r + gap) ** 2


# ---------------------------------------------------------------------------
# Tier 0 – Sites & Delaunay‑abhängige Radien
# ---------------------------------------------------------------------------

def generate_sites(canvas: Tuple[int, int], n: int, rng: random.Random) -> np.ndarray:
    """Sehr einfache Poisson‑Disk‑ähnliche Stichprobe via Rejection‑Sampling (für n ≲ 200 ausreichend)."""
    w, h = canvas
    r_min = min(w, h) / math.sqrt(n) * 0.6  # heuristischer Mindestabstand
    sites: list[Tuple[float, float]] = []

    attempts, max_attempts = 0, n * 50
    while len(sites) < n and attempts < max_attempts:
        attempts += 1
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        if all((x - sx) ** 2 + (y - sy) ** 2 >= r_min ** 2 for sx, sy in sites):
            sites.append((x, y))
    return np.array(sites)


def tier0_from_sites(sites: np.ndarray, spacing: float, rng: random.Random) -> List[Circle]:
    """Leitet für jeden Seed einen Radius aus der Distanz zum nächsten Delaunay‑Nachbarn ab."""
    tri = Delaunay(sites)
    radii: List[float] = [math.inf] * len(sites)
    for simplex in tri.simplices:
        for i in range(3):
            a, b = simplex[i], simplex[(i + 1) % 3]
            d = math.dist(sites[a], sites[b])
            radii[a] = min(radii[a], d / 2)
            radii[b] = min(radii[b], d / 2)

    return [Circle(x=float(sites[i, 0]),
                   y=float(sites[i, 1]),
                   r=max(radii[i] - spacing, 1.0) * rng.uniform(0.9, 1.1),
                   tier=0)
            for i in range(len(sites))]


# ---------------------------------------------------------------------------
# Tier 1 – Voronoi‑Ecken
# ---------------------------------------------------------------------------

def tier1_from_voronoi(vor: Voronoi, bbox: Tuple[int, int], base_r: float) -> List[Circle]:
    w, h = bbox
    circles: List[Circle] = []
    for vx, vy in vor.vertices:
        if 0 <= vx <= w and 0 <= vy <= h and math.isfinite(vx) and math.isfinite(vy):
            circles.append(Circle(x=float(vx), y=float(vy), r=base_r, tier=1))
    return circles


# ---------------------------------------------------------------------------
# Tier 2 – Lückenfüller
# ---------------------------------------------------------------------------

def fill_voids(space: SpatialHash,
               circles: List[Circle],
               bbox: Tuple[int, int],
               rng: random.Random,
               max_iter: int = 5000) -> None:
    """Greedy‑Verfahren: zufälliger Punkt → maximal möglicher Radius → platzieren."""
    w, h = bbox
    min_r = CONFIG['tiers'][2]['min_r']

    for _ in range(max_iter):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        probe = Circle(x, y, 0.0, 2)

        # Liegt der Punkt schon innerhalb eines Kreises? → überspringen
        if any(circles_overlap(probe, n) for n in space.neighbours(probe)):
            continue

        # Maximaler Radius, der bis zur nächsten Kollision passt
        r_max = min(x, w - x, y, h - y)
        for n in space.neighbours(probe):
            r_max = min(r_max, math.dist((x, y), (n.x, n.y)) - n.r)

        if r_max >= min_r:
            r = r_max * rng.uniform(0.85, 1.0)
            new = Circle(x, y, r, 2)
            space.insert(new)
            circles.append(new)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

GREYS = ['#000000', '#7f7f7f', '#bbbbbb']  # einfache Graustufen je Tier

def render_svg(filename: str, circles: List[Circle], size: Tuple[int, int]) -> None:
    w, h = size
    dwg = svgwrite.Drawing(filename, size=(w, h), profile='tiny')
    for c in circles:
        dwg.add(dwg.circle(center=(c.x, c.y), r=c.r, stroke='none', fill=GREYS[c.tier]))
    dwg.save()
    print(f"SVG geschrieben: {filename} (gesamt {len(circles)} Kreise)")


# ---------------------------------------------------------------------------
# Konfiguration & Hauptprogramm
# ---------------------------------------------------------------------------

CONFIG = {
    'canvas': (1000, 1000),  # Breite, Höhe [px]
    'n_sites': 25,           # Anzahl der Seed‑Punkte → Delaunay‑Vertices
    'spacing': 4.0,          # Mindestabstand Tier0‑↔‑Tier0
    'tiers': {
        0: {},
        1: {'base_r': 20},
        2: {'min_r': 4},
    },
    'seed': None,            # RNG‑Seed; für reproduzierbare Ergebnisse z. B. auf 42 setzen
    'output': 'pattern.svg',
}


def main() -> None:
    rng = random.Random(CONFIG['seed'])
    w, h = CONFIG['canvas']

    # Tier0
    sites = generate_sites(CONFIG['canvas'], CONFIG['n_sites'], rng)
    tier0 = tier0_from_sites(sites, CONFIG['spacing'], rng)

    # Räumlicher Index
    cell_size = max(c.r for c in tier0)
    space = SpatialHash(cell_size)
    for c in tier0:
        space.insert(c)

    # Tier 1
    vor = Voronoi(sites)
    base_r = CONFIG['tiers'][1]['base_r']
    tier1_candidates = tier1_from_voronoi(vor, CONFIG['canvas'], base_r)

    tier1: List[Circle] = []
    for c in tier1_candidates:
        if not any(circles_overlap(c, n, gap=CONFIG['spacing']) for n in space.neighbours(c)):
            space.insert(c)
            tier1.append(c)

    # Tier 2 (Füller)
    circles: List[Circle] = [*tier0, *tier1]
    fill_voids(space, circles, CONFIG['canvas'], rng)

    # SVG exportieren
    render_svg(CONFIG['output'], circles, (w, h))


if __name__ == '__main__':
    main()
