#!/usr/bin/env python3
# Ochre - a layered image editor.
# Copyright (C) 2026 Ochre contributors.
# Licensed under the GNU General Public License v3 or later. See LICENSE.
"""Text painted into the layer, painting on text layers, and where text starts.

Reported from real use: with a text layer selected the brush drew nothing,
because every Text tool click had made a new text layer and a text layer
holds no pixels -- the stroke went into a cell the compositor never shows.
So the Text tool now paints INTO the active layer (one undo step, no new
layer) unless "Editable text layer" is on, and painting on a text layer
rasterizes it in place, together with the first stroke, as one step.

And the text must start where the user clicked: the click is the first
baseline, left-aligned ink starts exactly on it, and the canvas marks it.

Run: QT_QPA_PLATFORM=offscreen python3 tests/test_textmerge.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from ochre.engine import text as textmod
from ochre.engine import textlayer
from ochre.engine.settings import Settings
from ochre.ui.controller import Controller

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
WHITE = (255, 255, 255, 255)


def check(name, cond, detail=""):
    if not cond:
        print("FAIL: %s %s" % (name, detail))
        sys.exit(1)
    print("ok: " + name)


def fresh(w=200, h=120, bus=None):
    ctl = Controller(Settings(DATA), DATA, bus, addon_dirs=[], state_dir=tempfile.mkdtemp())
    ctl.new_document(w, h, background=WHITE)
    return ctl


def rgba(ctl, layer=None):
    return ctl.doc.cell(layer or ctl.active_layer).plane("rgba").copy()


def type_text(ctl, s):
    for ch in s:
        ctl.tool.insert(ctl._ctx, ch)


def click(ctl, x, y):
    ctl.begin_stroke(x, y)
    ctl.end_stroke(x, y)


def applied(ctl):
    return ctl.history_labels()[:ctl.history.position + 1]


def ink_box(img, bg=WHITE):
    """(x0, y0, x1, y1) of every pixel the text touched -- antialiased
    fringe included -- on a plain background, exclusive ends."""
    ys, xs = np.nonzero((img[..., :3] != np.array(bg[:3], np.uint8)).any(axis=-1))
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def text_layer(ctl, body="Title", x=20.0, y=20.0, size=24):
    from ochre.engine.layer import TEXT
    lay = ctl.add_layer("Title")
    lay.kind = TEXT
    lay.params = {"text": body, "size": size, "x": x, "y": y, "color": (0, 0, 0, 255)}
    ctl.compositor.invalidate()
    return lay


def merge():
    # ---- the default paints INTO the active layer ---------------------------------
    ctl = fresh()
    bg = ctl.active_layer
    before = rgba(ctl)
    layers = len(ctl.doc.layers())
    n0 = len(applied(ctl))
    ctl.set_tool("text", size=30)
    check("'Editable text layer' is OFF by default", ctl.tool.option("layer") is False)
    click(ctl, 20, 60)
    type_text(ctl, "Hi")
    check("typing previews live, in the layer", not np.array_equal(rgba(ctl), before))
    check("...with no new layer and nothing in history yet",
          len(ctl.doc.layers()) == layers and len(applied(ctl)) == n0)
    ctl.finish_tool()                            # Ctrl+Enter / Commit
    check("COMMITTING MAKES NO NEW LAYER", len(ctl.doc.layers()) == layers
          and ctl.active_layer is bg)
    check("...and is ONE undo step called Text", applied(ctl)[n0:] == ["Text"],
          str(applied(ctl)[n0:]))
    typed = rgba(ctl)
    ctl.set_tool("brush", size=6)
    ctl.begin_stroke(150, 20)
    ctl.motion_stroke(180, 40)
    ctl.end_stroke(180, 40)
    check("the user can paint straight after, on the same layer",
          ctl.active_layer is bg and not np.array_equal(rgba(ctl), typed)
          and applied(ctl)[n0:] == ["Text", "Paintbrush"])
    ctl.undo()
    ctl.undo()
    check("undo takes the text back off exactly", np.array_equal(rgba(ctl), before))

    # ---- Escape restores the exact pixels --------------------------------------------
    ctl.set_tool("text", size=30)
    click(ctl, 20, 60)
    type_text(ctl, "gone")
    ctl.cancel_stroke()
    check("ESCAPE RESTORES THE EXACT PIXELS", np.array_equal(rgba(ctl), before)
          and len(applied(ctl)) == n0)

    # ---- switching tools commits -------------------------------------------------------
    click(ctl, 20, 60)
    type_text(ctl, "kept")
    ctl.set_tool("brush")
    check("switching tools commits the text, as one step",
          applied(ctl)[n0:] == ["Text"] and not np.array_equal(rgba(ctl), before))
    ctl.undo()

    # ---- it clips to the selection -------------------------------------------------------
    ctl.set_tool("text", size=30)
    ctl.selection.select_rect((0, 0, 60, 120))
    click(ctl, 10, 60)
    type_text(ctl, "WIDE TEXT")
    ctl.finish_tool()
    img = rgba(ctl)
    check("TEXT HONOURS THE SELECTION", (img[:, 62:, :3] != 255).sum() == 0
          and (img[:, :58, :3] != 255).sum() > 0)
    ctl.undo()
    ctl.selection.mask = None

    # ---- vertical text follows the same rule; Text Mask is unaffected ------------------
    ctl.set_tool("text_vertical", size=24)
    click(ctl, 100, 10)
    type_text(ctl, "AB")
    ctl.finish_tool()
    check("Vertical Text paints into the layer too", len(ctl.doc.layers()) == layers
          and applied(ctl)[n0:] == ["Text"] and not np.array_equal(rgba(ctl), before))
    ctl.undo()
    ctl.set_tool("type_mask", size=30)
    click(ctl, 20, 60)
    type_text(ctl, "Mask")
    ctl.finish_tool()
    check("Text Mask still makes a selection, not paint, and no layer",
          ctl.selection.mask is not None and np.array_equal(rgba(ctl), before)
          and len(ctl.doc.layers()) == layers)
    ctl.selection.mask = None

    # ---- the option keeps the old behaviour ---------------------------------------------
    ctl.set_tool("text", layer=True, size=30)
    click(ctl, 20, 60)
    type_text(ctl, "Editable")
    ctl.finish_tool()
    check("'Editable text layer' on still makes a text layer",
          ctl.active_layer.kind == "text" and len(ctl.doc.layers()) == layers + 1
          and np.array_equal(rgba(ctl, bg), before))

    # ---- a layer with no pixels gets a new pixel layer -- the one case -------------------
    ctl = fresh()
    ctl.add_adjustment_layer("invert")
    adj = ctl.active_layer
    layers = len(ctl.doc.layers())
    n0 = len(applied(ctl))
    ctl.set_tool("text", size=30)
    click(ctl, 20, 60)
    check("on an adjustment layer the text gets a new PIXEL layer above it",
          len(ctl.doc.layers()) == layers + 1 and ctl.active_layer.kind == "raster"
          and ctl.active_layer is not adj)
    check("...and the status bar says why", "new layer" in (ctl.last_status or ""),
          repr(getattr(ctl, "last_status", None)))
    type_text(ctl, "Hi")
    ctl.finish_tool()
    check("...the layer and its text are ONE undo step", applied(ctl)[n0:] == ["Text"])
    ctl.undo()
    check("...which one undo removes, back to the adjustment layer",
          len(ctl.doc.layers()) == layers and ctl.active_layer is adj)
    click(ctl, 20, 60)
    ctl.cancel_stroke()
    check("Escape leaves no layer either", len(ctl.doc.layers()) == layers
          and ctl.active_layer is adj and len(applied(ctl)) == n0)

    # ---- a text layer active: rasterized and painted into, as any paint tool does --------
    ctl = fresh()
    title = text_layer(ctl)
    params = dict(title.params)
    n0 = len(applied(ctl))
    ctl.set_tool("text", size=24)
    click(ctl, 120, 90)
    type_text(ctl, "more")
    ctl.finish_tool()
    check("the Text tool on a text layer paints into it, rasterized, no new layer",
          title.kind == "raster" and len(ctl.doc.layers()) == 2
          and applied(ctl)[n0:] == ["Text"])
    ctl.undo()
    check("...and one undo gives the text layer back", title.kind == "text"
          and title.params == params)
    box = textlayer.bounds(title.params)
    click(ctl, box.x + 3, box.y + box.h // 2)
    check("clicking a text layer's own text still EDITS it as text",
          title.kind == "text" and ctl.tool.active and ctl.tool._edit is not None)
    ctl.cancel_stroke()


def palette():
    from ochre.engine.palette import Palette
    from ochre.engine.selection import Selection
    from ochre.engine.document import Document
    from ochre.engine.history import HistoryStack
    from ochre.engine.ini import IniDB
    from ochre.engine.tools import ToolContext, ToolEvent, ToolRegistry

    entries = np.zeros((256, 4), np.uint8)
    entries[:, 3] = 255
    for i in range(256):
        entries[i, :3] = (i, (i * 7) % 256, (i * 13) % 256)
    pal = Palette(entries, name="test")

    def setup():
        doc = Document(80, 48, palette=pal)
        lay = doc.add_layer("Sprite", planes=("index", "rgba"), authoritative=("index",))
        cell = doc.cell(lay)
        cell.plane("index")[...] = 5
        cell.refresh_derived()
        ctx = ToolContext(doc, lay, doc.frame, Selection(80, 48),
                          primary=tuple(int(v) for v in entries[200]),
                          history=HistoryStack())
        return doc, cell, ctx

    reg = ToolRegistry(IniDB(DATA))
    for name, index in (("text", 200), ("text", None), ("text_vertical", 200)):
        doc, cell, ctx = setup()
        ctx.primary_index = index
        tool = reg.create(name, size=20)
        tool.begin(ctx, ToolEvent(4, 30) if name == "text" else ToolEvent(20, 4))
        tool.insert(ctx, "Ab")
        tool.commit_text(ctx)
        written = set(np.unique(cell.plane("index")).tolist())
        what = "%s with %s" % (name, "index %d" % index if index is not None else "a colour")
        check("%s on a palette layer writes only that index" % what, written == {5, 200},
              str(sorted(written)))
        check("...the antialiased edge thresholded, no off-palette colour",
              np.array_equal(cell.plane("rgba"), doc.palette.render_entries[cell.plane("index")]))
        check("...in one undo step", len(ctx.history) == 1)


def painting_on_text():
    # ---- every pixel edit rasterizes, one step with it --------------------------------
    def strokes(ctl):
        ctl.begin_stroke(30, 30)
        ctl.motion_stroke(90, 40)
        ctl.end_stroke(90, 40)

    def bucket(ctl):
        click(ctl, 5, 5)

    def grid(ctl):
        ctl.begin_stroke(10, 10)
        ctl.end_stroke(50, 50)
        ctl.finish_tool()

    cases = (("brush", {"size": 8}, strokes, "Paintbrush"),
             ("eraser", {"size": 8}, strokes, None),
             ("pencil", {"size": 3}, strokes, None),
             ("bucket", {}, bucket, None),
             ("gradient", {}, strokes, None),
             ("grid_draw", {}, grid, "Grid Draw"))
    for name, opts, drive, label in cases:
        ctl = fresh()
        title = text_layer(ctl, "Title text")
        params = dict(title.params)
        shown = ctl.compositor.composite(ctl.doc.bounds).copy()
        n0 = len(applied(ctl))
        ctl.set_tool(name, **opts)
        drive(ctl)
        label = label or ctl.tools.label(name)
        check("%s on a text layer rasterizes it and paints" % name,
              title.kind == "raster" and title.params == {}
              and ctl.doc.cell(title).plane("rgba")[..., 3].max() > 0)
        check("...as ONE undo step with the stroke (%s)" % label,
              applied(ctl)[n0:] == [label], str(applied(ctl)[n0:]))
        if name == "brush":
            check("...and says so in the status bar",
                  ctl.last_status == "Text layer rasterized to paint on it")
            ctl.compositor.invalidate()
            img = ctl.compositor.composite(ctl.doc.bounds)
            ys, xs = np.nonzero(shown[..., :3].min(axis=-1) < 128)
            check("...the text is still there, as pixels",
                  (img[ys, xs, :3].min(axis=-1) < 128).mean() > 0.9)
        ctl.undo()
        check("...and one undo puts the TEXT LAYER back", title.kind == "text"
              and title.params == params)
        ctl.redo()
        check("...redo rasterizes and paints again", title.kind == "raster")

    # Escape mid-edit (Grid Draw stays live) leaves the text layer untouched.
    ctl = fresh()
    title = text_layer(ctl)
    params = dict(title.params)
    n0 = len(applied(ctl))
    ctl.set_tool("grid_draw")
    ctl.begin_stroke(10, 10)
    ctl.end_stroke(50, 50)
    ctl.cancel_stroke()
    check("Escape from a live edit puts the text layer back, no history",
          title.kind == "text" and title.params == params and len(applied(ctl)) == n0)

    # Tools that do not paint leave it alone.
    ctl.set_tool("eyedropper")
    click(ctl, 25, 25)
    ctl.set_tool("select_rect")
    ctl.begin_stroke(0, 0)
    ctl.end_stroke(40, 40)
    check("an eyedropper or a selection leaves the text layer as text", title.kind == "text")

    # Fill / erase the selection and filters: the same rule.
    for op, label in ((lambda c: c.fill_selection(), "Fill selection"),
                      (lambda c: c.erase_selection(), "Erase selection"),
                      (lambda c: c.apply_effect("invert"), None)):
        ctl.selection.select_rect((10, 10, 80, 60))
        n0 = len(applied(ctl))
        op(ctl)
        label = label or ctl._effect_label("invert")
        check("%s on a text layer rasterizes it, one step" % label,
              title.kind == "raster" and applied(ctl)[n0:] == [label],
              str(applied(ctl)[n0:]))
        ctl.undo()
        check("...undone back to text", title.kind == "text" and title.params == params)
    ctl.selection.mask = None


def anchoring():
    # ---- the click is the first baseline; left-aligned ink starts on it ---------------
    for x, y, size in ((40, 60, 24), (13, 47, 40), (100, 30, 11)):
        ctl = fresh()
        ctl.set_tool("text", size=size)
        click(ctl, x + 0.3, y - 0.2)            # rounds to the pixel corner (x, y)
        check("the tool anchors at the nearest pixel corner",
              tuple(ctl.tool._anchor) == (x, y))
        type_text(ctl, "H")
        ctl.finish_tool()
        x0, y0, x1, y1 = ink_box(rgba(ctl))
        check("'H' at %dpx: its left edge is the click x (%d vs %d)" % (size, x0, x), x0 == x)
        check("...and it stands on the click's baseline (bottom row %d, baseline %d)"
              % (y1 - 1, y), y1 == y)

    # Typing must not move what is already there (the old top-left anchor did).
    ctl = fresh()
    ctl.set_tool("text", size=30)
    click(ctl, 30, 70)
    type_text(ctl, "a")
    a_alone = ink_box(rgba(ctl))
    type_text(ctl, "H")
    both = ink_box(rgba(ctl))
    check("typing a taller letter does not move the first one", both[3] == a_alone[3]
          and both[0] == a_alone[0], "%s -> %s" % (a_alone, both))
    ctl.cancel_stroke()

    # The caret sits on the anchor before anything is typed, a line tall.
    ctl.set_tool("text", size=30)
    click(ctl, 30, 70)
    caret = ctl.tool.caret_rect(ctl._ctx)
    asc = textmod.ascent(textmod.DEFAULT_BOOK.load("DejaVu Sans", 30))
    check("the empty caret is at the click, rising from the baseline",
          caret.x == 30 and caret.y == 70 - asc and caret.h >= 30, str(caret))
    check("the overlay marks the anchor at the click",
          ("anchor", (30.0, 70.0), "baseline") in ctl.tool.overlay())
    type_text(ctl, "Hi")
    ctl.tool.caret_home()
    check("Home brings the caret back to the start of the line",
          abs(ctl.tool.caret_rect(ctl._ctx).x - 30) <= 3)
    ctl.cancel_stroke()

    # Text layers keep their stored x/y meaning, and re-editing does not move them.
    ctl = fresh()
    ctl.set_tool("text", layer=True, size=24)
    click(ctl, 40, 60)
    type_text(ctl, "Hag")
    ctl.finish_tool()
    lay = ctl.active_layer
    ctl.compositor.invalidate()
    x0, y0, x1, y1 = ink_box(ctl.compositor.composite(ctl.doc.bounds))
    check("a text layer's 'H' also starts on the click and sits on its baseline",
          x0 == 40 and textlayer.bounds(lay.params).y + textmod.layout("Hag", size=24).height
          >= 60 and lay.params["x"] == 40.0, str((x0, y0, x1, y1, lay.params["x"])))
    params = dict(lay.params)
    box = textlayer.bounds(lay.params)
    click(ctl, box.x + 2, box.y + 4)
    ctl.tool.caret_end()
    type_text(ctl, "!")
    ctl.tool.backspace(ctl._ctx)
    ctl.finish_tool()
    check("re-editing a text layer leaves it exactly where it was",
          lay.params["x"] == params["x"] and lay.params["y"] == params["y"])


def window():
    try:
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        print("ok: window checks skipped (PySide6 unavailable: %s)" % exc)
        return
    from fractions import Fraction
    from ochre.ui.bus import EventBus
    from ochre.ui.config import UiSettings
    from ochre.ui.mainwindow import MainWindow

    app = QApplication.instance() or QApplication([])
    bus = EventBus()
    ctl = fresh(160, 100, bus)
    win = MainWindow(ctl, UiSettings(DATA))
    win.resize(900, 700)
    canvas = win.canvas
    vp = canvas.viewport()

    for zoom, bg in ((1, WHITE), (4, (20, 20, 24, 255))):
        ctl.new_document(160, 100, background=bg)
        canvas.bind()
        canvas.zoom_to(Fraction(zoom))
        canvas.view.offset_x, canvas.view.offset_y = 20, 20
        ctl.set_primary((0, 0, 0, 255) if bg == WHITE else (255, 255, 255, 255))
        ctl.set_tool("text", size=24)
        for _ in range(3):
            app.processEvents()

        def at(dx, dy):
            wx, wy = canvas.view.doc_to_widget(dx, dy)
            return QPoint(int(round(wx)), int(round(wy)))

        def grab():
            return vp.grab().toImage()

        def dark(img, p):
            c = img.pixelColor(p)
            return max(c.red(), c.green(), c.blue()) < 40

        def light(img, p):
            c = img.pixelColor(p)
            return min(c.red(), c.green(), c.blue()) > 200

        x, y = 30, 50
        canvas._move_hover(x + 0.2, y - 0.3)
        img = grab()
        p = at(x, y)
        check("hovering draws the I-beam's baseline mark ON the insertion point (zoom %d)" % zoom,
              dark(img, p) and dark(img, p + QPoint(-3, 0)) and dark(img, p + QPoint(3, 0)))
        check("...haloed, so it shows on %s" % ("light" if bg == WHITE else "dark"),
              light(img, p + QPoint(-3, -1)) or light(img, p + QPoint(-3, 1)))
        QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, at(x + 0.2, y - 0.3))
        canvas._move_hover(None, None)
        canvas._caret_on = True
        img = grab()
        check("after the click the anchor marker's tip is on the click point",
              dark(img, p) and dark(img, p + QPoint(-2, 3)))
        caret = canvas._caret_widget_rect()
        check("...and the caret is drawn there, a line tall",
              caret is not None and abs(caret.x() - p.x()) <= 1
              and caret.height() >= 24 * zoom
              and dark(img, QPoint(caret.x(), caret.y() + caret.height() // 2)))
        frame = ctl.tool.frame_rect()
        check("...with the live text box outlined", frame is not None)
        QTest.keyClicks(canvas, "H")
        caret2 = canvas._caret_widget_rect()
        check("the caret moves as the user types", caret2.x() > caret.x())
        QTest.keyClick(canvas, Qt.Key_Home)
        check("...and with Home", canvas._caret_widget_rect().x() <= caret.x() + 1)
        QTest.keyClick(canvas, Qt.Key_Return)
        check("plain Enter is still a newline", ctl.tool.option("text") == "\nH")
        QTest.keyClick(canvas, Qt.Key_Backspace)
        n0 = len(applied(ctl))
        QTest.keyClick(canvas, Qt.Key_Return, Qt.ControlModifier)
        check("Ctrl+Enter commits, one step", applied(ctl)[n0:] == ["Text"]
              and not ctl.tool.active)
        x0, y0, x1, y1 = ink_box(rgba(ctl), bg)
        check("THE COMMITTED 'H' LINES UP WITH THE MARKER: left edge %d, baseline %d"
              % (x0, y1), x0 == x and y1 == y)
    ctl.history.clear()
    win.hide()


def main():
    merge()
    palette()
    painting_on_text()
    anchoring()
    window()
    print("\nall text-merge checks passed")


if __name__ == "__main__":
    main()
