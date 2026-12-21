# Ochre - a layered image editor.
# Copyright (C) 2026 Ochre contributors.
# Licensed under the GNU General Public License v3 or later. See LICENSE.
"""Grid Draw: drag out a grid, adjust it live, paint it when committed.

The Line / Curve tool's arrangement applied to a box. The drag opens a
stroke session and the grid is redrawn into the layer from it on every
change, so the preview IS the result: what Enter commits is exactly what
was on screen, and Escape restores the very buffer the preview drew over.
After the drag the grid stays live, with the Crop tool's eight handles --
drag inside to move it, drag a handle to resize it, arrow keys nudge it,
and the options bar changes it in place. Enter, Apply, a double-click or
switching tools commits it as one undo step; pressing away from it
commits it and starts the next grid there, as Line / Curve does.

In Cell size mode the cells keep their size whatever the box does, so the
box always holds a whole number of them and dragging changes the count. In
Count mode the columns and rows stay put and the cells stretch. Either way
the options bar shows the half the user did not choose.

The lines themselves come from engine/gridlines.py; this file is only the
interaction around them.
"""

import math

import numpy as np

from .. import gridlines
from .base import MOD_SHIFT, constrain_square
from .shapetools import _DragTool
from . import options as O

# Where the handles sit, as (-1 | 0 | 1) per axis: the corners clockwise
# from the top-left, then the edge midpoints. A corner wins a tie, so a
# small grid still resizes both ways from its corners.
_HANDLES = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0))

_BY_CELLS = ("mode", gridlines.CELLS)
_BY_COUNT = ("mode", gridlines.COUNT)


def _round(v):
    """Half up, not half to even: a grid nudged by halves must not wobble."""
    return float(math.floor(v + 0.5))


def _num(v):
    return "%d" % int(round(v)) if abs(v - round(v)) < 0.05 else "%.1f" % v


class GridDrawTool(_DragTool):
    name = "grid_draw"
    label = "Grid Draw"
    multi_click = True
    commit_on_switch = True
    options_spec = (
        O.Opt("mode", O.CHOICE, gridlines.CELLS, "Grid by", choices=gridlines.MODES,
              labels={gridlines.CELLS: "Cell size", gridlines.COUNT: "Count"},
              tip="Cell size keeps the cells and fits as many as the box holds; "
                  "Count keeps the columns and rows and stretches the cells."),
        O.Opt("cell_w", O.INT, 16, "Cell", 1, 4096, suffix=" px", when=_BY_CELLS,
              linked=("cell_h", "link"), tip="Cell width."),
        O.Opt("link", O.BOOL, True, "Link width and height", icon="link", when=_BY_CELLS,
              tip="Chain the cell width and height: change one and the other follows."),
        O.Opt("cell_h", O.INT, 16, "x", 1, 4096, suffix=" px", when=_BY_CELLS,
              linked=("cell_w", "link"), tip="Cell height."),
        O.Opt("cols", O.INT, 4, "Columns", 1, 1024, when=_BY_COUNT),
        O.Opt("rows", O.INT, 4, "Rows", 1, 1024, when=_BY_COUNT),
        O.Opt("info", O.INFO, None, "Grid",
              tip="The count in Cell size mode, the cell size in Count mode."),
        O.Opt("line_width", O.INT, 1, "Line width", 1, 256, suffix=" px"),
        O.Opt("border", O.BOOL, True, "Outer border",
              tip="Draw the outside edge too, not only the lines between cells."),
        O.Opt("aligned", O.BOOL, True, "Pixel-aligned",
              tip="Whole-pixel lines with no antialiasing: crisp 1 px lines for pixel art."),
        O.Opt("snap", O.CHOICE, "none", "Snap", choices=("none", "cells", "grid"),
              labels={"none": "Off", "cells": "Whole cells", "grid": "Canvas grid"},
              tip="Where the grid's corner may sit: anywhere, on a multiple of the "
                  "cell size, or on the view grid (View > Grid Settings)."),
        O.Opt("new_layer", O.BOOL, False, "New layer",
              tip="Draw the grid on a new layer above the active one."),
        O.Opt("apply", O.ACTION, None, "Apply",
              tip="Draw the grid (Enter). Escape abandons it."),
    )

    def __init__(self, **options):
        super().__init__(**options)
        self._box = None            # (x0, y0, x1, y1), always the grid as drawn
        self._drag = None
        self._colour = None
        self._index = None
        self._last_rect = None
        self.request = None

    # ---- the grid's numbers ----------------------------------------------

    @property
    def box(self):
        return self._box

    @property
    def by_count(self):
        return self.option("mode", gridlines.CELLS) == gridlines.COUNT

    def _cell(self):
        return (max(1, int(self.option("cell_w", 16))), max(1, int(self.option("cell_h", 16))))

    def _count(self):
        return (max(1, int(self.option("cols", 4))), max(1, int(self.option("rows", 4))))

    def _aligned(self):
        return bool(self.option("aligned", True))

    def describe(self):
        """(columns, rows, cell width, cell height), or None with no grid."""
        if self._box is None:
            return None
        return gridlines.describe(self._box, self.option("mode", gridlines.CELLS),
                                  self._cell(), self._count())

    def readout(self, name="info"):
        """What the options bar's read-out says: the half not chosen."""
        got = self.describe()
        if got is None:
            return "Drag on the canvas"
        cols, rows, cw, ch = got
        if self.by_count:
            return "%s x %s px" % (_num(cw), _num(ch))
        return "%d x %d cells" % (cols, rows)

    # ---- fitting ---------------------------------------------------------

    def _pitch(self, ctx):
        """The steps the grid's corner snaps to, or None."""
        snap = self.option("snap", "none")
        if snap == "cells":
            if not self.by_count:
                return self._cell()
            if self._box is None:
                return None
            x0, y0, x1, y1 = self._box
            cols, rows = self._count()
            px, py = (x1 - x0) / cols, (y1 - y0) / rows
            return (px, py) if px > 0 and py > 0 else None
        if snap == "grid" and ctx is not None and getattr(ctx, "grid", None):
            gx, gy = (float(v) for v in ctx.grid[:2])
            return (gx, gy) if gx > 0 and gy > 0 else None
        return None

    def _corner(self, ctx, x, y):
        """Where the grid's corner may go: snapped, then whole pixels."""
        pitch = self._pitch(ctx)
        if pitch is not None:
            x = _round(x / pitch[0]) * pitch[0]
            y = _round(y / pitch[1]) * pitch[1]
        if self._aligned():
            x, y = _round(x), _round(y)
        return x, y

    def _axis(self, anchor, pointer, cell):
        """(lo, hi) from a fixed edge toward the pointer -- whole cells in
        Cell size mode, at least one, on whichever side the pointer is."""
        if not self.by_count:
            n = max(1, int(math.floor(abs(pointer - anchor) / cell + 0.5)))
            pointer = anchor + n * cell * (1 if pointer >= anchor else -1)
        elif self._aligned():
            pointer = _round(pointer)
        return (min(anchor, pointer), max(anchor, pointer))

    def _refit(self, box):
        """The same box made a valid grid again after an option changed:
        top-left kept, the far corner on whole cells."""
        x0, y0, x1, y1 = box
        if self._aligned():
            x0, y0 = _round(x0), _round(y0)
        cw, ch = self._cell()
        _a, x1 = self._axis(x0, max(x0, x1), cw)
        _b, y1 = self._axis(y0, max(y0, y1), ch)
        return (x0, y0, x1, y1)

    def _handle_point(self, hx, hy, box=None):
        x0, y0, x1, y1 = box or self._box
        return ((x0 + x1) / 2.0 if hx == 0 else (x0 if hx < 0 else x1),
                (y0 + y1) / 2.0 if hy == 0 else (y0 if hy < 0 else y1))

    def _grab(self, ctx, event):
        """What a press on the live grid takes hold of, or None if it missed."""
        r = max(3.0, float(getattr(ctx, "pick_radius", 4.0)) * 1.4)
        best = None
        for hx, hy in _HANDLES:
            px, py = self._handle_point(hx, hy)
            d = math.hypot(event.x - px, event.y - py)
            if d <= r and (best is None or d < best[0]):
                best = (d, hx, hy)
        start = (event.x, event.y)
        if best is not None:
            return ("size", best[1], best[2], self._box, start)
        x0, y0, x1, y1 = self._box
        # The far lines are drawn on the pixels just inside x1 and y1+1.
        if x0 <= event.x <= x1 + 1 and y0 <= event.y <= y1 + 1:
            return ("move", self._box, start)
        return None

    def _dragged(self, ctx, event):
        """The box the current drag describes, honouring live Shift."""
        kind = self._drag[0]
        cw, ch = self._cell()
        if kind == "new":
            ax, ay = self._drag[1]
            px, py = event.x, event.y
            if event.has(MOD_SHIFT):
                px, py = constrain_square(ax, ay, px, py)
            x0, x1 = self._axis(ax, px, cw)
            y0, y1 = self._axis(ay, py, ch)
            return (x0, y0, x1, y1)
        if kind == "move":
            (x0, y0, x1, y1), (sx, sy) = self._drag[1], self._drag[2]
            dx, dy = event.x - sx, event.y - sy
            if event.has(MOD_SHIFT):            # along one axis only
                if abs(dx) >= abs(dy):
                    dy = 0.0
                else:
                    dx = 0.0
            nx, ny = self._corner(ctx, x0 + dx, y0 + dy)
            return (nx, ny, nx + (x1 - x0), ny + (y1 - y0))
        _k, hx, hy, (x0, y0, x1, y1), (sx, sy) = self._drag
        ax, ex = (x1, x0 + event.x - sx) if hx < 0 else (x0, x1 + event.x - sx)
        ay, ey = (y1, y0 + event.y - sy) if hy < 0 else (y0, y1 + event.y - sy)
        if hx and hy and event.has(MOD_SHIFT):
            ex, ey = constrain_square(ax, ay, ex, ey)
        if hx:
            x0, x1 = self._axis(ax, ex, cw)
        if hy:
            y0, y1 = self._axis(ay, ey, ch)
        return (x0, y0, x1, y1)

    # ---- drawing ---------------------------------------------------------

    def _mask(self, width, height, box=None):
        return gridlines.mask(width, height, box or self._box,
                              self.option("mode", gridlines.CELLS), self._cell(),
                              self._count(), int(self.option("line_width", 1)),
                              bool(self.option("border", True)), self._aligned())

    def _lay(self, ctx, cell, rect, cov):
        """Paint coverage in the grid's colour. On an index-locked layer
        with a palette index chosen, the index itself, as the pencil does."""
        cov = ctx.coverage(cov, rect)
        if self._index is not None and cell.index_locked:
            src = np.full((rect.h, rect.w), self._index, dtype=np.uint8)
            cell.apply_masked(rect, src, (cov >= 128).astype(np.uint8) * 255, name="index")
            return
        src = np.empty((rect.h, rect.w, 4), dtype=np.uint8)
        src[:] = self._colour if self._colour is not None else ctx.primary
        cell.apply_masked(rect, src, cov)

    def _render(self, ctx, event=None):
        cell = ctx.cell
        got = self._mask(cell.width, cell.height)
        if got is None:
            return None
        rect, cov = got
        self._session.touch(rect)
        self._lay(ctx, cell, rect, cov)
        return rect

    def _redraw(self, ctx):
        restored = self._session.restore(self._last_rect)
        drawn = self._render(ctx)
        self._last_rect = drawn
        if restored is None:
            return drawn
        return restored if drawn is None else restored.union(drawn)

    # ---- lifecycle -------------------------------------------------------

    def on_begin(self, ctx, event):
        if self._box is not None:
            grab = self._grab(ctx, event)
            if grab is not None:
                self._drag = grab
                return None
            self._commit(ctx)
            self.active = True          # this press goes on to drag the next one
        if ctx.cell is None:
            self.active = False
            return None
        self._session = self._begin_session(ctx)
        self._last_rect = None
        self._colour = ctx.colour_for(event)
        self._index = ctx.index_for(event)
        ax, ay = self._corner(ctx, event.x, event.y)
        self._box = (ax, ay, ax, ay)
        self._drag = ("new", (ax, ay), (event.x, event.y))
        return None

    def on_motion(self, ctx, event):
        if self._session is None or self._drag is None:
            return None
        self._box = self._dragged(ctx, event)
        return self._redraw(ctx)

    def on_end(self, ctx, event):
        rect = self.on_motion(ctx, event)
        drag, self._drag = self._drag, None
        if drag is not None and drag[0] == "new":
            sx, sy = drag[2]
            if math.hypot(event.x - sx, event.y - sy) < 1.0:
                # A click with no drag draws nothing and leaves nothing open.
                rect = self.on_cancel(ctx)
                self.active = False
                return rect
        self.active = self._box is not None          # still editable
        return rect

    def nudge(self, ctx, dx, dy):
        """Arrow keys: move the live grid by whole pixels."""
        if self._box is None or self._session is None:
            return None
        x0, y0, x1, y1 = self._box
        self._box = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        return self._redraw(ctx)

    def options_changed(self, ctx):
        """A size, count or style changed in the bar: redraw in place."""
        if self._box is None or self._session is None:
            return None
        self._box = self._refit(self._box)
        return self._redraw(ctx)

    def finish(self, ctx):
        return self._commit(ctx)

    def _commit(self, ctx):
        session, self._session = self._session, None
        box, self._box = self._box, None
        self._drag = None
        self.active = False
        if session is None:
            return None
        layer = ctx.layer
        if self.option("new_layer", False) and getattr(layer, "parent", None) is not None:
            session.cancel()            # the preview leaves the active layer...
            return self._commit_new_layer(ctx, box)
        cmd = session.commit()
        if cmd is not None and ctx.history is not None:
            ctx.history.push(cmd, self.label, frame_id=ctx.frame.id)
        return cmd

    def _commit_new_layer(self, ctx, box):
        """...and lands on a layer of its own, above it. Made outside
        history and recorded once, with its pixels, so the layer and the
        grid on it undo as the one step they are."""
        from ..commands import StructureDelta
        doc, below = ctx.doc, ctx.layer
        parent = below.parent
        layer = doc.add_layer("Grid", parent=parent, index=parent.index_of(below) + 1,
                              planes=below.planes, authoritative=below.authoritative)
        cell = doc.cell(layer, ctx.frame)
        got = self._mask(cell.width, cell.height, box)
        if got is not None:
            self._lay(ctx, cell, got[0], got[1])
        if ctx.history is not None:
            ctx.history.push(StructureDelta.insertion(doc, layer, self.label), self.label)
        self.request = ("select_layer", layer.id)
        return layer

    def on_cancel(self, ctx):
        rect = self._session.cancel() if self._session is not None else None
        self._session = None
        self._box = None
        self._drag = None
        return rect

    def overlay(self):
        if self._box is None:
            return []
        x0, y0, x1, y1 = self._box
        cols, rows, cw, ch = self.describe()
        label = "%s x %s px, %d x %d cells of %s x %s" % (
            _num(x1 - x0), _num(y1 - y0), cols, rows, _num(cw), _num(ch))
        out = [("handles", [self._handle_point(hx, hy) for hx, hy in _HANDLES]),
               ("text", (x0, y1), label)]
        # With a border the grid's own lines show its extent, and a dashed
        # outline on top would hide their colour; without one it is needed.
        if not self.option("border", True):
            out.insert(0, ("rect", self._box))
        return out
