# Ochre - a layered image editor.
# Copyright (C) 2026 Ochre contributors.
# Licensed under the GNU General Public License v3 or later. See LICENSE.
"""Grid lines as a coverage mask -- what the Grid Draw tool paints.

A grid is an outer box divided two ways: by CELL SIZE (cells of a fixed
pitch, as many as fit) or by COUNT (so many columns and rows, the pitch
whatever the box makes it). Either way the answer is a set of line
positions per axis, and the mask is the union of a vertical and a
horizontal family of lines over the box.

Line i sits at its position p and is centred on the pixel that starts at
p, so a 1 px line at an integer position is exactly one pixel column -- the
column p -- antialiased or not. That is also why a box from x0 to x1 covers
pixel columns x0..x1 inclusive: the far border is a line like any other,
and every cell keeps the same interior, cell size minus the line width.

Pixel-aligned grids round every position and width to whole pixels and
come out 0 or 255, which is what pixel art wants: crisp 1 px lines with no
grey fringe. Unaligned grids keep fractional positions and antialias them.

The mask is built per axis -- a 1-D profile for each family of lines and
the span the other family runs across -- and combined with one outer
product per family, so the cost is the size of the box on the canvas and
not the number of lines.
"""

import math

import numpy as np

from .geometry import Rect

CELLS = "cells"
COUNT = "count"
MODES = (CELLS, COUNT)


def positions(start, length, mode=CELLS, cell=16.0, count=4, border=True):
    """Line positions along one axis, as floats, in order.

    In CELLS mode the lines fall every `cell` from `start` for as long as
    they fit; a box that is not a whole number of cells keeps its far edge
    as a last, short cell rather than losing it. In COUNT mode `count`
    cells share the length evenly. Without the border the two outer lines
    are left out and only the dividers remain.
    """
    length = max(0.0, float(length))
    if mode == COUNT:
        n = max(1, int(count))
        ps = [start + length * i / n for i in range(n + 1)]
    else:
        step = max(1e-6, float(cell))
        n = int(math.floor(length / step + 1e-9))
        ps = [start + step * i for i in range(n + 1)]
        if length - n * step > 1e-6:
            ps.append(start + length)
    if not border:
        ps = ps[1:-1]
    return ps


def describe(box, mode=CELLS, cell=(16.0, 16.0), count=(4, 4)):
    """(columns, rows, cell width, cell height) of a grid -- both halves.

    The tool shows the half the user did not choose: the count in CELLS
    mode, the resulting cell size in COUNT mode.
    """
    x0, y0, x1, y1 = box
    w, h = abs(x1 - x0), abs(y1 - y0)
    if mode == COUNT:
        cols, rows = max(1, int(count[0])), max(1, int(count[1]))
        return cols, rows, w / cols, h / rows
    cw, ch = max(1e-6, float(cell[0])), max(1e-6, float(cell[1]))
    cols = max(1, int(math.ceil(w / cw - 1e-9)))
    rows = max(1, int(math.ceil(h / ch - 1e-9)))
    return cols, rows, cw, ch


def _spans(ps, outer, line_width, aligned, border):
    """[(start, width), ...] for each line, and (start, end) of the span the
    crossing family runs over, along one axis."""
    lw = float(line_width)
    p0, p1 = outer
    if aligned:
        lw = max(1, int(round(lw)))
        back = (lw - 1) // 2
        lines = [(int(math.floor(p + 0.5)) - back, lw) for p in ps]
        a, b = int(math.floor(p0 + 0.5)), int(math.floor(p1 + 0.5))
        span = (a - back, b - back + lw) if border else (a, b + 1)
        return lines, span
    lw = max(1e-3, lw)
    lines = [(p + 0.5 - lw / 2.0, lw) for p in ps]
    span = (p0 + 0.5 - lw / 2.0, p1 + 0.5 + lw / 2.0) if border else (p0, p1 + 1.0)
    return lines, span


def _profile(lo, hi, intervals, aligned):
    """Coverage 0..1 of pixels lo..hi-1 by a union of [start, start + w)."""
    out = np.zeros(max(0, hi - lo), dtype=np.float32)
    if out.size == 0 or not intervals:
        return out
    starts = np.array([s for s, _w in intervals], dtype=np.float64)
    widths = np.array([w for _s, w in intervals], dtype=np.float64)
    ends = starts + widths
    first = np.floor(starts).astype(np.int64)
    reach = int(math.ceil(float(widths.max()))) + 1
    for k in range(reach + 1):
        px = first + k
        if aligned:
            cov = ((px >= starts) & (px < ends)).astype(np.float32)
        else:
            cov = np.clip(np.minimum(ends, px + 1) - np.maximum(starts, px), 0.0, 1.0)
        keep = (px >= lo) & (px < hi) & (cov > 0)
        if keep.any():
            np.maximum.at(out, px[keep] - lo, cov[keep].astype(np.float32))
    return out


def mask(width, height, box, mode=CELLS, cell=(16.0, 16.0), count=(4, 4),
         line_width=1, border=True, aligned=True):
    """(Rect, uint8 coverage) of a grid's lines on a width x height canvas.

    box is (x0, y0, x1, y1) in document pixels, either way round. The rect
    is clipped to the canvas and the coverage is exactly that rect's size;
    None when no line reaches the canvas.
    """
    x0, y0, x1, y1 = box
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    cw, ch = cell
    cols, rows = count
    xs = positions(x0, x1 - x0, mode, cw, cols, border)
    ys = positions(y0, y1 - y0, mode, ch, rows, border)
    vlines, xspan = _spans(xs, (x0, x1), line_width, aligned, border)
    hlines, yspan = _spans(ys, (y0, y1), line_width, aligned, border)
    if not vlines and not hlines:
        return None

    # The box on the canvas: wide enough for every line and both spans.
    xa = [xspan[0]] + [s for s, _w in vlines]
    xb = [xspan[1]] + [s + w for s, w in vlines]
    ya = [yspan[0]] + [s for s, _w in hlines]
    yb = [yspan[1]] + [s + w for s, w in hlines]
    left = max(0, int(math.floor(min(xa))))
    top = max(0, int(math.floor(min(ya))))
    right = min(int(width), int(math.ceil(max(xb))))
    bottom = min(int(height), int(math.ceil(max(yb))))
    if right <= left or bottom <= top:
        return None

    vcov = _profile(left, right, vlines, aligned)       # vertical lines, by column
    hcov = _profile(top, bottom, hlines, aligned)       # horizontal lines, by row
    vspan = _profile(top, bottom, [(yspan[0], yspan[1] - yspan[0])], aligned)
    hspan = _profile(left, right, [(xspan[0], xspan[1] - xspan[0])], aligned)
    cov = np.maximum(vspan[:, None] * vcov[None, :], hcov[:, None] * hspan[None, :])
    if aligned:
        out = (cov > 0.5).astype(np.uint8) * 255
    else:
        out = np.rint(cov * 255.0).astype(np.uint8)
    if not out.any():
        return None
    return Rect(left, top, right - left, bottom - top), out
