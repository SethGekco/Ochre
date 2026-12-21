#!/usr/bin/env python3
# Ochre - a layered image editor.
# Copyright (C) 2026 Ochre contributors.
# Licensed under the GNU General Public License v3 or later. See LICENSE.
"""Grid Draw: the line mask, the live tool, the controller and the bar.

The mask is engine code and is checked directly, pixel by pixel, because
"crisp 1 px lines" is a claim about exact pixels. The tool is then driven
headlessly by ToolEvents -- drag, move, resize, nudge, option changes,
commit and cancel -- and finally through the controller and an offscreen
window, which is where Enter, Escape, the arrow keys and the Apply button
actually arrive.

Run: QT_QPA_PLATFORM=offscreen python3 tests/test_griddraw.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from ochre.engine import gridlines
from ochre.engine.document import Document
from ochre.engine.history import HistoryStack
from ochre.engine.ini import IniDB
from ochre.engine.palette import Palette
from ochre.engine.selection import Selection
from ochre.engine.tools import MOD_SHIFT, ToolContext, ToolEvent, ToolRegistry

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RED = (255, 0, 0, 255)


def check(name, cond, detail=""):
    if not cond:
        print("FAIL: %s %s" % (name, detail))
        sys.exit(1)
    print("ok: " + name)


def lines_at(m, rect, axis):
    """Canvas columns (axis 1) or rows (axis 0) the mask covers end to end."""
    full = (m > 0).all(axis=1 - axis) if axis == 0 else (m > 0).all(axis=0)
    origin = rect.y if axis == 0 else rect.x
    return [int(i) + origin for i in np.nonzero(full)[0]]


def setup(w=64, h=64):
    doc = Document(w, h)
    layer = doc.add_layer("paint")
    sel = Selection(w, h)
    ctx = ToolContext(doc, layer, doc.frame, sel, primary=RED,
                      secondary=(0, 255, 0, 255), history=HistoryStack())
    ctx.pick_radius = 2.0           # handles within 3 px: small test grids stay movable
    return doc, layer, ctx


def drag(tool, ctx, a, b, mods=0):
    tool.begin(ctx, ToolEvent(a[0], a[1], modifiers=mods))
    tool.motion(ctx, ToolEvent((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, modifiers=mods))
    return tool.end(ctx, ToolEvent(b[0], b[1], modifiers=mods))


def alpha(ctx):
    return ctx.doc.cell(ctx.layer).plane("rgba")[..., 3]


def engine():
    # ---- cell size: every `cell` from the corner, border included --------
    rect, m = gridlines.mask(64, 64, (0, 0, 32, 16), cell=(8, 8))
    check("cell size: vertical lines every 8 px, the far border included",
          lines_at(m, rect, 1) == [0, 8, 16, 24, 32], "-- %s" % lines_at(m, rect, 1))
    check("...horizontal lines too", lines_at(m, rect, 0) == [0, 8, 16])
    check("...and the rect is the box plus its far 1 px lines",
          (rect.x, rect.y, rect.w, rect.h) == (0, 0, 33, 17), "-- %r" % (rect,))
    check("...with a hollow cell interior", m[1:8, 1:8].max() == 0)
    check("a pixel-aligned mask is only 0 and 255", set(np.unique(m)) <= {0, 255})

    # ---- count: the same grid described the other way ----------------------
    r2, m2 = gridlines.mask(64, 64, (0, 0, 32, 16), gridlines.COUNT, count=(4, 2))
    check("Count 4 x 2 over 32 x 16 equals 8 px cells",
          r2 == rect and np.array_equal(m, m2))
    r3, m3 = gridlines.mask(64, 64, (0, 0, 10, 7), gridlines.COUNT, count=(3, 2))
    check("odd sizes: aligned count lines round to whole pixels",
          lines_at(m3, r3, 1) == [0, 3, 7, 10] and lines_at(m3, r3, 0) == [0, 4, 7],
          "-- %s / %s" % (lines_at(m3, r3, 1), lines_at(m3, r3, 0)))
    r4, m4 = gridlines.mask(64, 64, (0, 0, 20, 8), cell=(8, 8))
    check("a box that is not whole cells keeps its far edge as a short cell",
          lines_at(m4, r4, 1) == [0, 8, 16, 20])
    check("describe gives both halves",
          gridlines.describe((0, 0, 48, 32), gridlines.CELLS, (16, 16)) == (3, 2, 16, 16)
          and gridlines.describe((0, 0, 50, 32), gridlines.COUNT, count=(4, 4))
          == (4, 4, 12.5, 8.0))

    # ---- border ---------------------------------------------------------------
    r5, m5 = gridlines.mask(64, 64, (0, 0, 32, 16), cell=(8, 8), border=False)
    cols = sorted(set(int(x) + r5.x for x in np.nonzero((m5 > 0).any(axis=0))[0]
                      if (m5[:, x] > 0).sum() == m5.shape[0]))
    check("without the border only the dividers are drawn", cols == [8, 16, 24],
          "-- %s" % cols)
    check("...and they still run the box's full height",
          (r5.y, r5.h) == (0, 17) and (m5[:, 8 - r5.x] > 0).all())
    check("...with no outer edge left behind", m5[1:8, 0 - r5.x].max() == 0)
    check("a single cell without its border draws nothing",
          gridlines.mask(64, 64, (0, 0, 8, 8), cell=(8, 8), border=False) is None)

    # ---- line width -------------------------------------------------------------
    r6, m6 = gridlines.mask(64, 64, (10, 10, 26, 26), cell=(8, 8), line_width=3)
    check("a 3 px line is centred on its column",
          lines_at(m6, r6, 1) == [9, 10, 11, 17, 18, 19, 25, 26, 27],
          "-- %s" % lines_at(m6, r6, 1))
    check("...and the border grows outward with it", (r6.x, r6.w) == (9, 19))
    r7, m7 = gridlines.mask(64, 64, (10, 10, 26, 26), cell=(8, 8), line_width=2)
    check("an even width takes the extra pixel after the line",
          lines_at(m7, r7, 1) == [10, 11, 18, 19, 26, 27], "-- %s" % lines_at(m7, r7, 1))

    # ---- alignment ----------------------------------------------------------------
    r8, m8 = gridlines.mask(64, 64, (2, 2, 12, 8), gridlines.COUNT, count=(3, 2),
                            aligned=False)
    soft = set(np.unique(m8)) - {0, 255}
    check("unaligned lines at fractional positions are antialiased", soft,
          "-- values %s" % sorted(np.unique(m8)))
    check("...their coverage splits between the two pixels they straddle",
          int(m8[1, 3]) + int(m8[1, 4]) in (254, 255, 256), "-- %d + %d" % (m8[1, 3], m8[1, 4]))
    r9, m9 = gridlines.mask(64, 64, (0, 0, 32, 16), cell=(8, 8), aligned=False)
    check("unaligned 1 px lines on whole pixels are still crisp",
          r9 == rect and np.array_equal(m9, m))
    r10, m10 = gridlines.mask(64, 64, (0.4, 0.4, 32.4, 16.4), cell=(8, 8))
    check("aligned rounds a fractional box to whole pixels", np.array_equal(m10, m) and r10 == rect)

    # ---- tiny and off-canvas ----------------------------------------------------
    r11, m11 = gridlines.mask(64, 64, (5, 5, 5, 5), cell=(8, 8))
    check("a zero-size grid is a single pixel", (r11.x, r11.y, r11.w, r11.h) == (5, 5, 1, 1)
          and m11[0, 0] == 255)
    r12, m12 = gridlines.mask(64, 64, (5, 5, 6, 6), gridlines.COUNT, count=(4, 4))
    check("cells under a pixel fill the box solid", (r12.w, r12.h) == (2, 2) and m12.min() == 255)
    check("a grid off the canvas is None",
          gridlines.mask(64, 64, (70, 70, 90, 90), cell=(8, 8)) is None)
    r13, m13 = gridlines.mask(40, 30, (-16, -16, 80, 80), cell=(8, 8))
    check("a grid bigger than the canvas is clipped to it, mask and rect agreeing",
          (r13.x, r13.y, r13.w, r13.h) == (0, 0, 40, 30) and m13.shape == (30, 40))
    check("...and its lines keep their places", lines_at(m13, r13, 1) == [0, 8, 16, 24, 32])


def tool():
    reg = ToolRegistry(IniDB(DATA))
    check("Grid Draw is registered, in the shape group, on O",
          "grid_draw" in reg.names() and reg.group("grid_draw") == "shape"
          and reg.shortcut("grid_draw") == "O" and reg.label("grid_draw") == "Grid Draw")
    check("read-outs and buttons are not options a tool is built with",
          "info" not in reg.defaults("grid_draw") and "apply" not in reg.defaults("grid_draw")
          and "apply" not in reg.create("grid_draw").options)

    # ---- drag out, then live ---------------------------------------------------
    doc, layer, ctx = setup()
    t = reg.create("grid_draw", cell_w=8, cell_h=8)
    drag(t, ctx, (4, 4), (21, 11))
    check("the drag fits whole cells: 2 x 1 of 8 px", t.box == (4, 4, 20, 12), "-- %r" % (t.box,))
    a = alpha(ctx)
    check("the preview is drawn into the layer", a[4, 4:21].min() == 255
          and a[4:13, 12].min() == 255 and a[5, 5] == 0)
    check("...in the primary colour",
          tuple(doc.cell(layer).plane("rgba")[4, 8]) == RED)
    check("after release it stays live, nothing committed",
          t.active and len(ctx.history.labels()) == 0)
    check("the read-out shows the count", t.readout() == "2 x 1 cells", "-- %r" % t.readout())
    prims = dict((p[0], p) for p in t.overlay())
    check("eight handles and a size label are shown",
          len(prims["handles"][1]) == 8 and "16 x 8 px" in prims["text"][2])

    # ---- move -----------------------------------------------------------------
    drag(t, ctx, (10, 8), (13, 10))
    a = alpha(ctx)
    check("dragging inside moves it", t.box == (7, 6, 23, 14), "-- %r" % (t.box,))
    check("...and the old lines are gone, restored from the session",
          a[4, 4] == 0 and a[6, 7:24].min() == 255)
    drag(t, ctx, (12, 9), (30, 11), mods=MOD_SHIFT)
    check("Shift moves along one axis only", t.box == (25, 6, 41, 14), "-- %r" % (t.box,))
    drag(t, ctx, (30, 9), (12, 9))
    check("...and back", t.box == (7, 6, 23, 14))

    # ---- resize ---------------------------------------------------------------
    drag(t, ctx, (23, 14), (40, 30))
    check("Cell size: a corner resize keeps the cells and changes the count",
          t.box == (7, 6, 39, 30) and t.readout() == "4 x 3 cells", "-- %r %s" % (t.box, t.readout()))
    drag(t, ctx, (39, 18), (31, 50))
    check("an edge handle resizes one axis only", t.box == (7, 6, 31, 30), "-- %r" % (t.box,))
    drag(t, ctx, (7, 6), (40, 6))
    check("dragging a corner past the opposite one flips the box, still whole cells",
          t.box == (31, 6, 39, 30), "-- %r" % (t.box,))
    drag(t, ctx, (39, 30), (60, 34), mods=MOD_SHIFT)
    check("Shift on a corner keeps it square", t.box == (31, 6, 63, 38), "-- %r" % (t.box,))

    # ---- nudge ------------------------------------------------------------------
    t.nudge(ctx, -1, 0)
    t.nudge(ctx, 0, 10)
    check("nudging moves by whole pixels", t.box == (30, 16, 62, 48), "-- %r" % (t.box,))
    a = alpha(ctx)
    check("...redrawn where it went", a[16, 30] == 255 and a[6, 31] == 0)

    # ---- options, live --------------------------------------------------------------
    t.set_option("cell_w", 16)
    t.options_changed(ctx)
    check("a bigger cell refits the same box: fewer cells", t.box == (30, 16, 62, 48)
          and t.readout() == "2 x 4 cells", "-- %r %s" % (t.box, t.readout()))
    t.set_option("cell_w", 10)
    t.options_changed(ctx)
    check("...a cell that does not divide it rounds to whole cells",
          t.box == (30, 16, 60, 48) and t.readout() == "3 x 4 cells", "-- %r %s" % (t.box, t.readout()))
    t.set_option("mode", gridlines.COUNT)
    t.set_option("cols", 6)
    t.set_option("rows", 4)
    t.options_changed(ctx)
    check("Count mode shows the cell size instead", t.readout() == "5 x 8 px", "-- %s" % t.readout())
    drag(t, ctx, (60, 48), (42, 40))
    check("Count: a resize keeps the count and stretches the cells",
          t.box == (30, 16, 42, 40) and t.readout() == "2 x 6 px", "-- %r %s" % (t.box, t.readout()))
    t.set_option("line_width", 2)
    t.options_changed(ctx)
    check("line width redraws in place", alpha(ctx)[16:41, 31].min() == 255)
    t.set_option("border", False)
    t.options_changed(ctx)
    check("turning the border off takes the outer lines away",
          alpha(ctx)[25, 30] == 0 and alpha(ctx)[16:41, 32].min() == 255)

    # ---- commit / cancel ----------------------------------------------------------------
    t.finish(ctx)
    check("finish commits ONE undo step labelled Grid Draw",
          ctx.history.labels() == ["Grid Draw"] and not t.active and t.box is None,
          "-- %s" % ctx.history.labels())
    ctx.history.undo(doc)
    check("...which undoes to the untouched layer", alpha(ctx).max() == 0)

    t2 = reg.create("grid_draw")
    before = doc.cell(layer).plane("rgba").copy()
    drag(t2, ctx, (2, 2), (40, 40))
    t2.cancel(ctx)
    check("cancel restores every pixel and records nothing",
          np.array_equal(before, doc.cell(layer).plane("rgba"))
          and ctx.history.position == -1 and not t2.active)
    drag(t2, ctx, (5, 5), (5.3, 5.2))
    check("a click with no drag draws nothing and leaves nothing open",
          not t2.active and alpha(ctx).max() == 0)
    drag(t2, ctx, (2, 2), (34, 34))
    drag(t2, ctx, (50, 50), (60, 60))
    check("pressing away from the live grid commits it and starts the next",
          ctx.history.labels() == ["Grid Draw"] and ctx.history.position == 0
          and t2.active and t2.box[0] >= 48 and alpha(ctx)[2, 2] == 255)
    t2.finish(ctx)

    # ---- snapping ------------------------------------------------------------------------
    doc, layer, ctx = setup()
    t = reg.create("grid_draw", cell_w=8, cell_h=8, snap="cells")
    drag(t, ctx, (5, 6), (22, 30))
    check("snap to whole cells puts the corner on the cell lattice", t.box == (8, 8, 24, 32),
          "-- %r" % (t.box,))
    drag(t, ctx, (12, 12), (17, 12))
    check("...and moves it in whole cells", t.box == (16, 8, 32, 32), "-- %r" % (t.box,))
    t.cancel(ctx)
    ctx.grid = (10, 10)
    t.set_option("snap", "grid")
    drag(t, ctx, (13, 6), (40, 40))
    check("snap to the canvas grid uses the view grid's spacing", t.box[:2] == (10, 10),
          "-- %r" % (t.box,))
    t.cancel(ctx)
    t = reg.create("grid_draw", mode=gridlines.COUNT, cols=3, rows=3, aligned=False)
    drag(t, ctx, (3.5, 3.5), (33.25, 23.75))
    check("unaligned keeps a fractional box", t.box == (3.5, 3.5, 33.25, 23.75), "-- %r" % (t.box,))
    soft = alpha(ctx)
    check("...and antialiases it", ((soft > 0) & (soft < 255)).any())
    t.cancel(ctx)

    # ---- selection ------------------------------------------------------------------------
    doc, layer, ctx = setup()
    ctx.selection.select_rect((0, 0, 20, 64))
    t = reg.create("grid_draw", cell_w=8, cell_h=8)
    drag(t, ctx, (0, 0), (48, 48))
    t.finish(ctx)
    a = alpha(ctx)
    check("the grid is clipped to the selection", a[:, 20:].max() == 0 and a[0, :20].min() == 255)

    # ---- index-locked layer --------------------------------------------------------------
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[:, 0] = np.arange(256)
    doc = Document(40, 32, palette=Palette(entries, name="ramp"))
    layer = doc.add_layer("Sprite", planes=("index", "rgba"), authoritative=("index",))
    cell = doc.cell(layer)
    cell.plane("index")[...] = 5
    cell.refresh_derived()
    ctx = ToolContext(doc, layer, doc.frame, Selection(40, 32), primary=(200, 0, 0, 255),
                      history=HistoryStack())
    ctx.primary_index = 17
    t = reg.create("grid_draw", cell_w=8, cell_h=8)
    drag(t, ctx, (0, 0), (32, 24))
    t.finish(ctx)
    idx = cell.plane("index")
    check("an index-locked layer gets the primary colour's palette index",
          idx[0, 0:33].min() == 17 and idx[0:25, 8].min() == 17)
    check("...and nothing else", idx[1, 1] == 5 and idx[30, 38] == 5
          and set(np.unique(idx)) == {5, 17})

    # ---- new layer ----------------------------------------------------------------------------
    doc, layer, ctx = setup()
    t = reg.create("grid_draw", cell_w=8, cell_h=8, new_layer=True)
    drag(t, ctx, (0, 0), (16, 16))
    check("the new-layer preview shows while live", alpha(ctx)[0, 0] == 255)
    t.finish(ctx)
    layers = doc.layers()
    made = layers[-1]
    check("New layer draws on a fresh layer above the active one",
          len(layers) == 2 and made is not layer and made.name == "Grid"
          and doc.cell(made).plane("rgba")[0, 0, 3] == 255)
    check("...leaving the active layer untouched", alpha(ctx).max() == 0)
    check("...asks for the new layer to be selected",
          t.request == ("select_layer", made.id))
    check("...as one undo step", ctx.history.labels() == ["Grid Draw"])
    ctx.history.undo(doc)
    check("...which takes the layer away again", doc.layers() == [layer])


def controller():
    from ochre.engine.settings import Settings
    from ochre.ui.bus import EventBus
    from ochre.ui.controller import Controller

    bus = EventBus()
    ctl = Controller(Settings(DATA), DATA, bus, addon_dirs=[], state_dir=tempfile.mkdtemp())
    ctl.new_document(80, 60, background=None)
    states = []
    bus.subscribe("tool.state", lambda **k: states.append(1))
    cell = ctl.doc.cell(ctl.active_layer)
    ctl.set_tool("grid_draw", cell_w=8, cell_h=8)

    def applied():
        return ctl.history_labels()[:ctl.history.position + 1]

    n0 = len(applied())

    def cdrag(a, b, mods=0):
        ctl.begin_stroke(a[0], a[1], 1.0, mods)
        ctl.motion_stroke((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, 1.0, mods)
        ctl.end_stroke(b[0], b[1], 1.0, mods)

    cdrag((8, 8), (40, 32))
    check("through the controller the drag leaves a live grid", ctl.tool.active
          and ctl.tool.box == (8, 8, 40, 32) and len(ctl.history_labels()) == n0)
    check("...and the bar is told as it changes", len(states) >= 3)
    check("arrow-key nudge goes through the controller", ctl.nudge_tool(2, 0)
          and ctl.tool.box == (10, 8, 42, 32))
    ctl.set_tool_option("cell_w", 16)
    check("the chain carries a cell width change to the height",
          ctl.tool.option("cell_h") == 16 and ctl.tool.box == (10, 8, 42, 40), "-- %r" % (ctl.tool.box,))
    ctl.set_tool_option("link", False)
    ctl.set_tool_option("cell_h", 8)
    check("...not with the chain off", ctl.tool.option("cell_w") == 16 and ctl.tool.option("cell_h") == 8)
    ctl.set_tool_option("link", True)
    ctl.set_tool_option("cell_w", 8)
    check("...and on again it keeps the ratio", ctl.tool.option("cell_h") == 4)
    ctl.set_tool_option("cell_h", 8)
    check("a read-out is not a settable option",
          ctl.set_tool_option("info", "x") is None and "info" not in ctl._tool_overrides["grid_draw"])
    ctl.finish_tool()
    check("Enter (finish_tool) commits one Grid Draw step",
          applied()[n0:] == ["Grid Draw"] and not ctl.tool.active,
          "-- %s" % applied()[n0:])
    check("...drawn", cell.plane("rgba")[8, 10, 3] == 255)
    ctl.undo()
    check("...and Ctrl+Z takes it all off", cell.plane("rgba")[..., 3].max() == 0)

    cdrag((8, 8), (40, 32))
    ctl.cancel_stroke()
    check("Escape (cancel_stroke) leaves nothing", cell.plane("rgba")[..., 3].max() == 0
          and applied()[n0:] == [] and not ctl.tool.active)
    cdrag((8, 8), (40, 32))
    ctl.tool_action("apply")
    check("the Apply button commits", applied()[n0:] == ["Grid Draw"])
    cdrag((48, 8), (72, 32))
    ctl.set_tool("brush")
    check("switching tools commits a live grid", applied()[n0:] == ["Grid Draw"] * 2
          and cell.plane("rgba")[8, 48, 3] == 255)

    ctl.set_tool("grid_draw", new_layer=True)
    below = ctl.active_layer
    count = len(ctl.doc.layers())
    cdrag((0, 40), (24, 56))
    ctl.finish_tool()
    check("New layer through the controller makes it the active layer",
          len(ctl.doc.layers()) == count + 1 and ctl.active_layer is not below
          and ctl.active_layer.name == "Grid" and ctl.history_labels()[-1] == "Grid Draw")
    ctl.undo()
    check("...and one undo removes it", len(ctl.doc.layers()) == count)


def window():
    try:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QToolButton
    except ImportError as exc:
        print("ok: window checks skipped (PySide6 unavailable: %s)" % exc)
        return
    from ochre.engine.settings import Settings
    from ochre.ui.bus import EventBus
    from ochre.ui.config import UiSettings
    from ochre.ui.controller import Controller
    from ochre.ui.mainwindow import MainWindow

    app = QApplication.instance() or QApplication([])
    ctl = Controller(Settings(DATA), DATA, EventBus(), addon_dirs=[], state_dir=tempfile.mkdtemp())
    win = MainWindow(ctl, UiSettings(DATA))
    ctl.new_document(80, 60, background=None)
    ctl.set_tool("grid_draw")
    app.processEvents()
    bar = win.options_bar

    def shown(name):
        return all(a.isVisible() for a in bar._actions[name])

    check("the bar has a control for every option, the read-out and Apply included",
          set(bar.widgets) == {o.name for o in ctl.tools.spec("grid_draw")})
    check("the chain is a toggle button", isinstance(bar.widgets["link"][1], QToolButton)
          and bar.widgets["link"][1].isCheckable() and bar.widgets["link"][1].isChecked())
    check("Cell size mode shows the cell size, not the count",
          shown("cell_w") and shown("cell_h") and not shown("cols") and not shown("rows"))
    mode = bar.widgets["mode"][1]
    check("the mode is a combo", isinstance(mode, QComboBox))
    mode.setCurrentIndex(mode.findData(gridlines.COUNT))
    app.processEvents()
    check("...and Count mode swaps them", shown("cols") and not shown("cell_w"))
    mode.setCurrentIndex(mode.findData(gridlines.CELLS))
    apply_ = bar.widgets["apply"][1]
    info = bar.widgets["info"][1]
    check("Apply is idle with nothing to apply", not apply_.isEnabled()
          and isinstance(info, QLabel))

    bar.widgets["cell_w"][1].setValue(8)
    app.processEvents()
    check("the chained height follows in the bar", bar.widgets["cell_h"][1].value() == 8)
    ctl.begin_stroke(8, 8)
    ctl.motion_stroke(20, 20)
    ctl.end_stroke(40, 24)
    app.processEvents()
    check("the read-out follows the drag", info.text().strip() == "4 x 2 cells",
          "-- %r" % info.text())
    check("...and Apply wakes up", apply_.isEnabled())

    canvas = win.canvas
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
    check("the Right arrow nudges the grid a pixel", ctl.tool.box == (9, 8, 41, 24))
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.ShiftModifier))
    check("Shift+Down nudges ten", ctl.tool.box == (9, 18, 41, 34))
    override = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Left, Qt.NoModifier)
    canvas.event(override)
    check("arrows are claimed from the window's shortcuts while the grid is live",
          override.isAccepted())
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    check("Escape cancels", not ctl.tool.active
          and ctl.doc.cell(ctl.active_layer).plane("rgba")[..., 3].max() == 0)
    def applied():
        return ctl.history_labels()[:ctl.history.position + 1]

    n0 = len(applied())
    ctl.begin_stroke(8, 8)
    ctl.end_stroke(40, 24)
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
    check("Enter commits", applied()[n0:] == ["Grid Draw"] and not ctl.tool.active)
    ctl.begin_stroke(8, 30)
    ctl.end_stroke(40, 50)
    app.processEvents()
    apply_.click()
    app.processEvents()
    check("clicking Apply commits", applied()[n0:] == ["Grid Draw"] * 2
          and not apply_.isEnabled())
    win.close() if not ctl.is_modified() else None
    win.hide()


def main():
    engine()
    tool()
    controller()
    window()
    print("\nall grid draw checks passed")


if __name__ == "__main__":
    main()
