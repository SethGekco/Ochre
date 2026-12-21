# Ochre - a layered image editor.
# Copyright (C) 2026 Ochre contributors.
# Licensed under the GNU General Public License v3 or later. See LICENSE.
"""The Qt-free boundary between the engine and the widgets.

Every mutation the UI performs goes through here, and this module imports no
Qt. That keeps the whole application logic testable headlessly, makes a
scripted batch mode fall out for free, and means the widget layer can be
replaced without touching a line of editing logic.

The contract with the UI is deliberately one-directional. Mutators return
dirty rectangles and nothing else; the only read-back path is `flush()`
followed by reading `display`. That single direction is what keeps state
from drifting between the two layers.

The engine never composites on its own schedule. Tools mark regions dirty;
compositing happens when the UI calls flush(), at display-frame rate. A
200 Hz tablet therefore causes 200 dabs but not 200 composites.
"""

import os

import numpy as np

from ..engine import accel, budget, parallel
from ..engine.atomic import atomic_write, save_image
from ..engine.compositor import Compositor
from ..engine.document import Document
from ..engine.fileio import export_flat, import_flat, import_indexed, is_ochre, load, save
from ..engine.geometry import Rect
from ..engine.history import HistoryStack
from ..engine.ini import IniDB
from ..engine.selection import Selection
from ..engine.settings import Settings
from ..engine.tools import ToolContext, ToolEvent, ToolRegistry
from ..engine.tools import options as tool_options


class Controller:
    """One open document, plus everything the UI needs to drive it."""

    def __init__(self, settings=None, data_dir=None, bus=None,
                 addon_dirs=None, state_dir=None, trust_callback=None):
        if settings is None:
            settings = Settings(data_dir)
        self.settings = settings
        budget.configure(settings)              # [Open]: what an opened file may claim
        parallel.configure(settings)            # [Performance]: compositing threads
        self.db = settings.db if hasattr(settings, "db") else IniDB(data_dir)
        self.tools = ToolRegistry(self.db)
        # Addons are discovered now but nothing of theirs runs until asked;
        # see ochre/addons/loader.py for why that split matters.
        from ..addons import AddonManager
        self.addons = AddonManager(addon_dirs or [], settings, self.db,
                                   state_dir, self, trust_callback)
        self.addons.discover()
        self.bus = bus
        self.doc = None
        self.compositor = None
        self.history = None
        self.selection = None
        self.display = None
        self._proxy = None              # the reduced-preview compositor, when one is in use
        self.clip = None
        from .session import Session
        self.state_dir = state_dir
        try:
            from ..engine import brushtips
            brushtips.load_custom(state_dir)
        except Exception:                                   # noqa: BLE001
            pass
        self.session = Session(state_dir)
        # The user's Preferences and keyboard shortcuts (Edit > Preferences,
        # Edit > Keyboard Shortcuts), over the data INIs.
        if state_dir:
            self.settings.apply_user(os.path.join(state_dir, "preferences.ini"))
            from . import keymap
            keymap.apply_tools(self.tools, keymap.load(state_dir))
        # The Palette bar: the palette in use, and whether painting keeps to it.
        self.swatch_palette = None
        self.swatch_key = None
        self.palette_lock = False
        self._loaded_palettes = {}     # path -> Palette, loaded this session
        # View > Proof Setup / Proof Colors / Gamut Warning.
        self.proof_profile = None      # path of the proof (e.g. CMYK press) profile
        self.proof_on = False
        self.gamut_warning = False
        self.proof_bpc = True
        self._vt_cache = (None, None)
        # Effects as non-destructive filters (GIMP 3) instead of baked in.
        self.non_destructive = self.session.flag("NonDestructiveFilters", False)
        self._saved_marker = None
        self._tool_overrides = {}
        # Document pixels that count as "on" a point; the canvas sets it to a
        # few screen pixels as the zoom changes.
        self.pick_radius = 4.0
        self.quick_mask = None
        self.path = None
        self.dirty_since_save = False
        self.active_layer = None
        self.tool = None
        self.tool_name = None
        self.primary = (0, 0, 0, 255)
        self.secondary = (255, 255, 255, 255)
        self.primary_index = None
        self.secondary_index = None
        self._pending = []
        # Snapping and the grid. Engine-side so snapping is testable; the
        # canvas only draws the grid and guides.
        self.snap_guides = True
        self.snap_grid = False
        self.snap_bounds = False
        self.grid = (16, 16)
        self.last_measure = None
        # Open documents, one tab each. The current one lives in the
        # attributes above; the others are parked here as state bundles.
        self.documents = []
        self.current_doc = -1
        # Painting goes to the active layer's MASK rather than its pixels.
        self.editing_mask = False
        self.recording = None           # an Action being recorded
        # Autosave and crash recovery (ui/recovery.py). The window opens it;
        # a bare controller -- a script, most tests -- has none.
        self.recovery = None

    # ---- events ----------------------------------------------------------

    def emit(self, topic, **payload):
        if self.bus is not None:
            self.bus.emit(topic, **payload)

    def show_status(self, message, ms=6000):
        """A line for the status bar. Kept, so a script or test can read it."""
        self.last_status = message
        self.emit("status", message=message, ms=ms)

    # ---- document lifecycle ---------------------------------------------

    def new_document(self, width=None, height=None, background=(255, 255, 255, 255)):
        # The size you were last working at, when there is one. A fresh launch
        # opening at whatever the INI says is a small daily annoyance for
        # anyone who works at one size -- sprites especially.
        last = self.session.last_size() if self.session else None
        if width is None and height is None and last is not None:
            width, height = last
        width = width or self.settings.get("Canvas", "DefaultWidth") or 800
        height = height or self.settings.get("Canvas", "DefaultHeight") or 600
        doc = Document(width, height, settings=self.settings)
        layer = doc.add_layer("Background")
        if background is not None:
            doc.cell(layer).fill(doc.bounds, background)
        self._adopt(doc, path=None)
        return doc

    def _addon_format_for(self, path, writing=False):
        """An addon provider claiming this file, or None.

        Extension first, then content sniffing -- extensions lie, and a
        format addon is the thing that knows how to tell.
        """
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        candidates = [p for p in self.addons.registry.formats_for(ext)
                      if (p.can_write if writing else p.can_read)]
        if len(candidates) <= 1:
            return candidates[0] if candidates else None

        # Writing cannot sniff -- there is nothing at the target path yet, or
        # worse, something unrelated. When two providers share an extension
        # the document itself is the authority on which one it came from.
        # Without this, saving to an ambiguous extension silently writes the
        # wrong FORMAT, which is the most destructive outcome available.
        if writing and self.doc is not None:
            came_from = self.doc.meta.get("format")
            for provider in candidates:
                if provider.name == came_from:
                    return provider

        try:
            with open(path, "rb") as f:
                head = f.read(4096)
        except OSError:
            return candidates[0]
        for provider in candidates:
            owner = self.addons.registry.owner("formats", provider.name)
            with self.addons.guard(owner, "sniff") as guard:
                if provider.sniff(head, path):
                    return provider
            if guard.failed:
                continue
        return candidates[0]

    def open_path(self, path):
        try:
            doc = self._open_path(path)
        except budget.FileTooLarge as exc:
            # The file's own fault, stated plainly -- not "no format handles
            # it", and not an addon fault.
            raise budget.FileTooLarge("cannot open %s: %s" % (os.path.basename(path), exc)) from exc
        except MemoryError as exc:
            # Within the budget, but more than this machine has free now.
            raise budget.FileTooLarge(
                "cannot open %s: not enough free memory to hold it. Close other "
                "documents or programs and try again." % os.path.basename(path)) from exc
        self.indexed_note = None
        # What the format could not bring in as it was (a 16-bit PSD read at
        # 8 bits, say): the window shows it, the headless CLI prints it.
        self.open_notes = list(getattr(doc, "open_notes", None) or ())
        if self.is_indexed_document():
            self._palette_for_opened_indexed(path)
        return doc

    def is_indexed_document(self):
        return self.doc is not None and any(l.index_locked for l in self.doc.layers())

    def _palette_for_opened_indexed(self, path=""):
        """An indexed file carries indices, not colours; its palette is often
        a separate file nobody can infer. So: keep every index exactly, show
        it with the palette the user last chose for an indexed image (or the
        format's own guess), and say so -- no prompts, no conversion."""
        key = None
        guess = (getattr(self.doc.palette, "name", "") or "").split("/")[-1].lower()
        named = bool(guess) and guess in os.path.basename(path or "").lower()
        if self.session is not None and not named:
            # A palette the file's own name points at beats a remembered
            # choice; the remembered choice beats a blind default.
            try:
                key = tuple(self.session._cp.get("Prefs", "IndexedPalette").split("\t"))
            except Exception:                               # noqa: BLE001
                key = None
        if key and key[0] in ("file", "builtin", "provider"):
            try:
                pal = self.palette_for(key)
                if pal is not None:
                    self.doc.bind_palette(self._bindable(pal))
                    self.swatch_palette, self.swatch_key = self.doc.palette, key
            except Exception:                               # noqa: BLE001
                key = None
        if not key or self.swatch_key != key:
            self.swatch_palette, self.swatch_key = self.doc.palette, ("document",)
        name = getattr(self.doc.palette, "name", "") or "a guess"
        self.indexed_note = ("Indexed image: its pixels are palette indices, kept exactly. Shown "
                             "with the palette %r -- pick the right one on the Palette bar to see "
                             "its true colours." % name)
        self.emit("palette.swatches")
        return self.indexed_note

    @staticmethod
    def _bindable(pal):
        """A palette ready to bind to a document: a copy, with its name."""
        out = pal.copy()
        out.name = pal.name
        return out

    def set_document_palette(self, palette, remember_key=None):
        """Show an indexed image through another palette: every index stays
        as it is, only the colours change. One undo step. remember_key: the
        Palette bar source, remembered as the palette for the next indexed
        file opened."""
        from ..engine.commands import PaletteBindDelta
        if palette is None or self.doc is None:
            return False
        before = PaletteBindDelta(self.doc, "Choose Palette")
        self.doc.bind_palette(self._bindable(palette))
        self.history.push(before, "Choose Palette")
        if remember_key and remember_key[0] in ("file", "builtin", "provider") and self.session is not None:
            self.session.set_flag("_", False)
            self.session._cp.set("Prefs", "IndexedPalette", "\t".join(remember_key))
            self.session._write()
        self.compositor.invalidate()
        self.invalidate()
        self.emit("palette.changed", index=None)
        self.emit("history.changed")
        return True

    def _open_path(self, path):
        provider = self._addon_format_for(path)
        if provider is not None:
            owner = self.addons.registry.owner("formats", provider.name)
            with self.addons.guard(owner, "load") as guard:
                doc = provider.load(path, self.addons_host(owner))
                self._adopt(doc, path=path)
                return self.doc
            if guard.failed:
                raise ValueError("addon %r failed to open %s" % (owner, path))
        from ..engine.fileio import ora, psd
        if is_ochre(path):
            doc, mask = load(path, settings=self.settings)
            self._adopt(doc, path=path)
            if mask is not None:
                self.selection.mask = mask
                self.selection._bbox = None
        elif psd.is_psd(path):
            # Layered formats open as THEMSELVES: Save writes the PSD (or ORA)
            # back, as Photoshop and GIMP do, rather than demanding Save As.
            try:
                doc = psd.load(path, settings=self.settings)
            except (budget.FileTooLarge, MemoryError):
                raise
            except Exception as exc:
                raise self._unopenable(path, exc) from exc
            self._adopt(doc, path=path)
        elif ora.is_ora(path):
            doc = ora.load(path, settings=self.settings)
            self._adopt(doc, path=path)
        else:
            try:
                # A paletted PNG or GIF opens index-locked, so its exact
                # indices survive; anything else comes in as full colour.
                doc = import_indexed(path, settings=self.settings)
            except (budget.FileTooLarge, MemoryError):
                raise
            except Exception as exc:
                raise self._unopenable(path, exc) from exc
            self._adopt(doc, path=None)   # imported, not "the same file"
        return self.doc

    def _unopenable(self, path, exc):
        """Explain a failed open, blaming the right thing.

        Pillow's "cannot identify image file" is technically true and
        actively misleading when the format IS supported and its addon
        simply is not loaded -- which happens routinely, because trust is
        keyed to a content hash and every addon update revokes it. Saying
        so turns a dead end into an instruction.
        """
        idle = sorted(a.id for a in self.addons.addons.values()
                      if "formats" in (a.manifest.provides or ())
                      and a.state != "loaded")
        if idle:
            return ValueError(
                "cannot open %s: no loaded format handles it, but %s %s "
                "format support and %s not loaded. Enable %s under "
                "Addons, or re-approve %s -- updating an addon revokes "
                "trust, by design."
                % (os.path.basename(path), " and ".join(repr(i) for i in idle),
                   "provide" if len(idle) > 1 else "provides",
                   "are" if len(idle) > 1 else "is",
                   "them" if len(idle) > 1 else "it",
                   "them" if len(idle) > 1 else "it"))
        return ValueError("cannot open %s: %s" % (os.path.basename(path), exc))

    def addon_formats(self, writing=False):
        """[(label, provider name, extensions, indexed)] of addon formats that
        can be read (or written), for Open and Save As."""
        out = []
        for name, p in sorted(self.addons.registry.all("formats").items()):
            if not (p.can_write if writing else p.can_read):
                continue
            exts = tuple(getattr(p, "extensions", ()) or ())
            label = getattr(p, "label", None) or name
            out.append((label, name, exts, bool(getattr(p, "indexed", False))))
        return out

    def indexed_copy(self, palette, dither="none"):
        """A copy of the image for an indexed format: every frame's visible
        result as ONE index-locked layer on `palette` (alpha 0 -> the
        palette's transparent index; protected indices are never produced).
        The open document is not changed."""
        from ..engine.compositor import Compositor
        from ..engine.quantize import FLOYD, NONE, ORDERED, quantize
        mode = {"none": NONE, "ordered": ORDERED, "floyd": FLOYD}.get(dither, NONE)
        pal = palette.copy()
        src = self.doc
        doc = Document(src.width, src.height, palette=pal, settings=self.settings)
        doc.meta.update({k: v for k, v in src.meta.items() if k not in ("icc", "icc_data")})
        doc.frames = []
        from ..engine.frame import Frame
        comp = Compositor(src)
        layer = doc.add_layer("Indexed", planes=("index", "rgba"), authoritative=("index",))
        for f in src.frames:
            src.ensure_warm(f)
            nf = Frame(name=f.name, duration_ms=getattr(f, "duration_ms", 100))
            nf.meta = dict(f.meta)
            doc.frames.append(nf)
            flat = comp.composite(src.bounds, f)
            cell = doc.cell(layer, nf)
            cell.plane("index")[...] = quantize(flat, pal, mode, force=True)
            cell.refresh_derived()
            cell.content_bbox = doc.bounds
        doc.current = min(src.current, len(doc.frames) - 1)
        return doc

    def save_path(self, path=None, format=None, convert=None):
        """Save. `format` forces an addon format by provider name (Save As
        knows which one the user picked, even for an extension two formats
        share). An indexed format and a document with no index-locked layer:
        `convert` ({"palette", "dither"}) writes an indexed COPY; without it,
        NeedsIndexed is raised so the window can ask."""
        target = path or self.path
        if target is None:
            raise ValueError("no path to save to")
        provider = None
        if format:
            provider = self.addons.registry.get("formats", format)
        if provider is None:
            provider = self._addon_format_for(target, writing=True)
        if provider is not None:
            owner = self.addons.registry.owner("formats", provider.name)
            document = self.doc
            if getattr(provider, "indexed", False) and not any(l.index_locked for l in self.doc.layers()):
                chosen_now = convert is not None
                convert = convert or getattr(self, "save_convert", None)
                if convert is None or convert.get("palette") is None:
                    raise NeedsIndexed(getattr(provider, "label", provider.name))
                document = self.indexed_copy(convert["palette"], convert.get("dither", "none"))
                self.save_convert = dict(convert)
                self.last_save_warnings = [] if not chosen_now else [
                    "written as an indexed copy on the palette %r; this document stays as it is "
                    "(Save again re-converts with the same palette)" % (convert["palette"].name or "chosen")]
            else:
                self.last_save_warnings = []
            if format:
                self.doc.meta["format"] = provider.name
            with self.addons.guard(owner, "save") as guard:
                provider.save(document, target, self.addons_host(owner), {})
                self.path = target
                self.dirty_since_save = False
                self._saved_marker = self.history.marker()
                self._drop_recovery()
                self.emit("document.saved", path=target)
                return target
            if guard.failed:
                raise ValueError("addon %r failed to save %s" % (owner, target))
        from ..engine.fileio import ora, psd
        lower = target.lower()
        self.last_save_warnings = []
        if lower.endswith(".ochre"):
            save(self.doc, target, selection=self.selection, cache=self.save_cache)
            self.path = target
        elif lower.endswith((".psd", ".psb")):
            self.last_save_warnings = psd.save(self.doc, target, self.compositor)
            self.path = target
        elif lower.endswith(".ora"):
            self.last_save_warnings = ora.save(self.doc, target, self.compositor)
            self.path = target
        else:
            export_flat(self.doc, target)
        self.dirty_since_save = False
        self._saved_marker = self.history.marker()
        self._drop_recovery()
        self.emit("document.saved", path=target)
        return target

    # Everything that belongs to ONE open document rather than to the editor.
    _PER_DOC = ("doc", "history", "selection", "compositor", "blends", "display",
                "path", "dirty_since_save", "_saved_marker", "active_layer",
                "_pending", "quick_mask", "last_measure", "_history_src",
                "editing_mask", "smart_link", "snapshots", "guides_locked", "save_convert",
                "save_cache", "recovery_token", "display_name", "recovered_from", "_proxy")

    def _capture(self):
        return {k: getattr(self, k, None) for k in self._PER_DOC}

    def _restore(self, state):
        for k, v in state.items():
            setattr(self, k, v)

    def _pristine(self):
        """An untitled document nobody has touched: replaced, not kept."""
        return (self.doc is not None and self.path is None and not self.is_modified()
                and not self.history.entries and getattr(self, "smart_link", None) is None)

    def document_titles(self):
        """One title per open document, '*' marking unsaved work."""
        out = []
        for i, state in enumerate(self.documents):
            if i == self.current_doc:
                out.append(self.title)
                continue
            name = self._doc_name(state.get("path"), state.get("smart_link"),
                                  state.get("display_name"))
            out.append(("*" if self._state_modified(state) else "") + name)
        return out

    @staticmethod
    def _state_modified(state):
        history = state.get("history")
        if history is None:
            return False
        current = history.marker()
        saved = state.get("_saved_marker")
        if saved is None:
            return current[0] is not None or current[2] != 0
        return current[1] is not saved[1] or current[2] != saved[2]

    def modified_documents(self):
        """Indices of documents with unsaved work."""
        return [i for i, st in enumerate(self.documents)
                if (self.is_modified() if i == self.current_doc else self._state_modified(st))]

    def _leave_current(self):
        """Settle the tool before the document under it changes."""
        if self.tool is not None and self.tool.active:
            if getattr(self.tool, "commit_on_switch", False) and hasattr(self.tool, "finish"):
                self.finish_tool()
            else:
                self.tool.cancel(self._context())
        self._settle_target()
        if 0 <= self.current_doc < len(self.documents):
            self.documents[self.current_doc] = self._capture()

    def switch_document(self, index):
        """Bring another open document to the front."""
        if not (0 <= index < len(self.documents)) or index == self.current_doc:
            return False
        self._leave_current()
        self.current_doc = index
        self._restore(self.documents[index])
        if self.tool_name:
            self.set_tool(self.tool_name)
        self.emit("document.opened", document=self.doc, path=self.path)
        self.emit("documents.changed")
        return True

    def close_document(self, index=None):
        """Close a document (the current one by default) WITHOUT asking.

        Asking is the window's job; by the time this runs the user has said
        yes. Closing the last one leaves a fresh untitled canvas, so there is
        always something to draw on.
        """
        index = self.current_doc if index is None else index
        if not (0 <= index < len(self.documents)):
            return False
        # Closing is the user's decision about the work; its recovery copy
        # must not outlive the tab and come back after the next crash.
        self._drop_recovery(None if index == self.current_doc else self.documents[index])
        if index == self.current_doc:
            if self.tool is not None and self.tool.active:
                self.tool.cancel(self._context())
            self._settle_target()
            del self.documents[index]
            self.current_doc = -1
            if not self.documents:
                self.doc = None
                self.new_document()
            else:
                target = min(index, len(self.documents) - 1)
                self.current_doc = target
                self._restore(self.documents[target])
                if self.tool_name:
                    self.set_tool(self.tool_name)
                self.emit("document.opened", document=self.doc, path=self.path)
        else:
            del self.documents[index]
            if index < self.current_doc:
                self.current_doc -= 1
        self.emit("documents.changed")
        return True

    def _adopt(self, doc, path, link=None):
        # A new tab, unless the current document is an untouched Untitled
        # -- then it is simply replaced, as Paint.NET does with its blank
        # start-up canvas.
        if self.doc is None or not self.documents:
            self.documents = [None]
            self.current_doc = 0
        elif self._pristine():
            pass
        else:
            self._leave_current()
            self.documents.append(None)
            self.current_doc = len(self.documents) - 1
        self.quick_mask = None
        self.last_measure = None
        self.doc = doc
        self.history = HistoryStack(self.settings)
        self.selection = Selection(doc.width, doc.height)
        self.compositor = Compositor(doc)
        self._proxy = None
        self.blends = self.compositor.blends
        self.display = np.zeros((doc.height, doc.width, 4), dtype=np.uint8)
        self.path = path
        self.dirty_since_save = False
        self._saved_marker = self.history.marker()
        # A smart object's contents tab: (parent document, layer id).
        self.smart_link = link
        self.save_convert = None       # how Save writes an indexed format
        # Encoded planes from the last .ochre save: the next one (and every
        # autosave) encodes only the planes that changed since.
        from ..engine.fileio.ochre_format import EncodeCache
        self.save_cache = EncodeCache()
        # Autosave: the name of this document's recovery copy (made on its
        # first snapshot), and for a recovered document its tab name and the
        # file it was recovered from.
        self.recovery_token = None
        self.display_name = None
        self.recovered_from = None
        self.snapshots = []            # History snapshots: [(name, document copy)]
        self.guides_locked = False
        if self.session is not None and link is None:
            self.session.remember_size(doc.width, doc.height)
        leaves = doc.layers()
        self.active_layer = leaves[-1] if leaves else None
        self._pending = [doc.bounds]
        self.set_history_source(auto=True)
        if self.tool_name:
            self.set_tool(self.tool_name)
        self.documents[self.current_doc] = self._capture()
        self.emit("document.opened", document=doc, path=path)
        self.emit("documents.changed")

    def is_modified(self):
        """True only when there is real unsaved work.

        Measured against history rather than a dirty flag: an untouched
        untitled canvas is not modified, and undoing back to the point of the
        last save is not modified either. That is what lets the editor never
        nag about a document nobody touched -- while still not silently
        throwing away a document somebody did. An open tool session counts:
        typed text that has not been committed yet is work.
        """
        if self.doc is None:
            return False
        if self.tool is not None and self.tool.active:
            return True
        current = self.history.marker()
        saved = self._saved_marker
        if saved is None:
            return current[0] is not None or current[2] != 0
        return current[1] is not saved[1] or current[2] != saved[2]

    @property
    def title(self):
        return ("*" if self.is_modified() else "") + self.document_name

    @property
    def document_name(self):
        return self._doc_name(self.path, getattr(self, "smart_link", None),
                              getattr(self, "display_name", None))

    @staticmethod
    def _doc_name(path, link, name=None):
        if path:
            return os.path.basename(path)
        if link is not None:
            layer = link[0].layer(link[1])
            return "%s (contents)" % (layer.name if layer is not None else "Smart Object")
        return name or "Untitled"

    # ---- autosave and crash recovery -------------------------------------

    def enable_recovery(self):
        """Open this instance's recovery session (ui/recovery.py). True when
        there is one: it needs a state dir and a platform with flock."""
        if self.recovery is None and self.state_dir:
            from .recovery import RecoveryStore
            store = RecoveryStore(self.state_dir)
            if store.open():
                self.recovery = store
        return self.recovery is not None

    def shutdown_recovery(self):
        """A clean exit: let snapshots in flight land, then delete them all."""
        if self.recovery is not None:
            self.recovery.close()
            self.recovery = None

    def autosave_enabled(self):
        return self.recovery is not None and bool(self.settings.get("Recovery", "Autosave"))

    def _doc_state(self, index):
        """A document's per-document state; the current one's read live."""
        return self._capture() if index == self.current_doc else self.documents[index]

    def _set_doc_state(self, index, key, value):
        if index == self.current_doc:
            setattr(self, key, value)
        else:
            self.documents[index][key] = value

    def autosave(self):
        """One autosave tick: snapshot every document whose unsaved work
        changed since its last snapshot. Returns how many were started.

        Cheap where it runs: taking a snapshot reads the manifest and the
        save cache, and the planes that changed are encoded and written on
        the recovery worker thread. A document mid-stroke is skipped -- half
        a stroke is not a state anyone wants back -- and caught next tick.
        """
        if not self.autosave_enabled():
            return 0
        store = self.recovery
        started = 0
        for index in range(len(self.documents)):
            state = self._doc_state(index)
            if state is None or state.get("doc") is None or state.get("history") is None:
                continue
            token = state.get("recovery_token")
            current = index == self.current_doc
            if not (self.is_modified() if current else self._state_modified(state)):
                # Saved, or undone back to the saved state: nothing to keep.
                if token and store.has(token):
                    store.remove(token)
                continue
            if current and self.tool is not None and self.tool.active:
                continue
            if token and store.busy(token):
                continue                       # its last snapshot is still being written
            marker = state["history"].marker()
            last = store.written(token) if token else None
            if last is not None and last[1] is marker[1] and last[2] == marker[2] \
                    and not store.was_torn(token):
                continue                       # unchanged since its last snapshot
            if self._autosave_one(index, state) is not None:
                started += 1
        return started

    def _autosave_one(self, index, state):
        """Queue one document's snapshot. Returns the write's Future."""
        from ..engine.fileio.ochre_format import Snapshot
        import uuid
        store = self.recovery
        token = state.get("recovery_token")
        if token is None:
            token = uuid.uuid4().hex[:12]
            self._set_doc_state(index, "recovery_token", token)
        # After a torn write the planes that kept moving are copied, so the
        # retry cannot be torn again; otherwise they are read live.
        snap = Snapshot(state["doc"], state.get("selection"), 0, state.get("save_cache"),
                        verify=False, copy=store.was_torn(token))
        name = self._doc_name(state.get("path"), state.get("smart_link"),
                              state.get("display_name"))
        return store.write(token, snap, name, state.get("path") or state.get("recovered_from"),
                           what=state["history"].marker(), tab=index)

    def _drop_recovery(self, state=None):
        """Delete a document's recovery copy (the current one by default)."""
        token = (state or {}).get("recovery_token") if state is not None \
            else getattr(self, "recovery_token", None)
        if self.recovery is not None and token:
            self.recovery.remove(token)

    def drop_all_recovery(self):
        """Autosave was turned off: keep no snapshots at all."""
        for index in range(len(self.documents)):
            state = self._doc_state(index)
            if state is not None:
                self._drop_recovery(state)

    def recover_documents(self, orphans):
        """Open what crashed sessions left (recovery.OrphanSession, as
        RecoveryStore.orphans() returns them) as unsaved "<name>-Recovered"
        documents. Returns (recovered names, names that would not open).

        A recovered document is untitled -- Save asks where, so the original
        file is never overwritten by accident -- and counts as modified from
        the start. Each is snapshotted into THIS session before its orphan is
        deleted, so a second crash straight after loses nothing; a session
        any of whose copies did not land, or would not open and could not be
        moved aside, is kept for next time instead.
        """
        from .recovery import recovered_name
        recovered, failed, keep, opened = [], [], set(), []
        for orphan in orphans:
            for rd in orphan.documents:
                try:
                    doc, mask = load(rd.snapshot, settings=self.settings)
                except Exception:                           # noqa: BLE001
                    failed.append(rd.name)
                    if not orphan.quarantine(rd):
                        keep.add(orphan.directory)
                    continue
                self._adopt(doc, path=None)
                if mask is not None:
                    self.selection.mask = mask
                    self.selection._bbox = None
                self.display_name = recovered_name(rd.name)
                self.recovered_from = rd.path or None
                # Never saved: no history marker can equal this one.
                self._saved_marker = (None, object(), -1)
                self.dirty_since_save = True
                self.documents[self.current_doc] = self._capture()
                recovered.append(self.display_name)
                opened.append((orphan, self.current_doc))
        writes = [(orphan, self._autosave_one(index, self._doc_state(index))
                   if self.recovery is not None else None) for orphan, index in opened]
        for orphan, future in writes:
            if future is None or not future.result():
                keep.add(orphan.directory)
        for orphan in orphans:
            if orphan.directory in keep:
                orphan.release()
            else:
                orphan.discard()
        if opened:
            self.emit("document.opened", document=self.doc, path=self.path)
            self.emit("documents.changed")
        return recovered, failed

    def addons_host(self, addon_id):
        """A Host bound to one addon, for calls made after registration."""
        from ..addons.api import Host
        addon = self.addons.addons.get(addon_id)
        return Host(self.addons.registry, addon, self.settings, self.db, self)

    def load_addons(self, only=None, all_addons=False):
        """Load addons and fold what they registered into the app.

        Default: every addon except those the user chose not to load.
        all_addons: every one, and forget earlier choices (Load All Addons).
        only: exactly these ids, plus whatever they require -- the others
        are unloaded -- and remember that choice for the next start (Choose
        Addons)."""
        if all_addons:
            self.addons.set_choices(list(self.addons.addons))
            self.addons.load_all(respect_choices=False)
        elif only is not None:
            only = self.addons.with_requirements(set(only))
            # Requirements included, so nothing left loaded needs an addon withdrawn here.
            for aid, addon in self.addons.addons.items():
                if aid not in only and addon.state == "loaded":
                    for name in [n for n, _c in self.addons.registry.all("tools").items()
                                 if self.addons.registry.owner("tools", n) == aid]:
                        self.tools._classes.pop(name, None)
                    self.addons.unload(aid)
            self.addons.set_choices(only)
            for addon in self.addons._ordered():
                if addon.id in only:
                    if addon.state in ("not chosen", "blocked"):
                        addon.state = "discovered"
                    self.addons.load(addon)
        else:
            self.addons.load_all()
        for name, cls in self.addons.registry.all("tools").items():
            self.tools._classes[name] = cls
        self.emit("addons.changed")
        return self.addons.loaded()

    def panels(self, area):
        """[(owner id, provider)] of loaded addons' panels for one area
        (toolbar, picker, left, right, bottom), by name."""
        reg = self.addons.registry
        return [(reg.owner("panels", n), p) for n, p in sorted(reg.all("panels").items())
                if getattr(p, "area", None) == area]

    def create_panel(self, owner, provider, parent):
        """Build one panel's widget inside its addon's fault guard; None if
        it raised (the fault is counted against the addon)."""
        widget = None
        with self.addons.guard(owner, "panel"):
            widget = provider.create(self.addons_host(owner), parent)
        return widget

    def create_panels(self, area, parent):
        """[(provider, widget)] for every panel of that area that builds."""
        built = ((p, self.create_panel(owner, p, parent)) for owner, p in self.panels(area))
        return [(p, w) for p, w in built if w is not None]

    def addon_extensions(self):
        out = []
        for provider in self.addons.registry.all("formats").values():
            out.extend(getattr(provider, "extensions", ()))
        return sorted(set(out))

    # ---- rendering -------------------------------------------------------

    def invalidate(self, rect=None):
        self._pending.append(rect if rect is not None else self.doc.bounds)

    def flush(self):
        """Composite everything pending and return the rects the UI must blit.

        `display` is a stable, never-reallocated array so the UI can wrap it
        once in a QImage and blit from it forever. Resizing replaces its
        contents, never its identity.
        """
        if self.doc is None:
            return []
        self._drain_dirty()
        if not self._pending:
            return []

        pending, self._pending = self._pending, []
        # A layer style draws beyond the pixels that changed -- a stroke or
        # shadow follows new paint outward -- so repaints grow by the
        # furthest any style in the document reaches (nearly always zero).
        from ..engine import layerstyles
        grow = max([layerstyles.reach(l.styles) for l in self.doc.layers()
                    if getattr(l, "styles", None) and layerstyles.enabled(l.styles)] + [0])
        merged = []
        for rect in pending:
            if grow:
                rect = rect.inflated(grow)
            clipped = rect.clipped_to(self.doc.width, self.doc.height)
            if clipped is not None:
                merged.append(clipped)
        if not merged:
            return []
        # Rects inside another are composited by it already. A reduced
        # preview holds redraws back, so several full-canvas invalidations
        # (one per slider tick) can be waiting here at once.
        merged = [r for i, r in enumerate(merged)
                  if not any(_covers(q, r) and (q != r or j < i)
                             for j, q in enumerate(merged) if j != i)]

        for rect in merged:
            if self.active_layer is not None and self.compositor.cache_valid:
                self.compositor.composite_cached(self.display, rect, self.active_layer)
            else:
                self.compositor.composite_into(self.display, rect)
        return merged

    def _drain_dirty(self):
        """Move the document's dirty rects into the pending list, telling the
        reduced-preview cache which cells they came from."""
        proxy = self._proxy
        touch = None if proxy is None or proxy.doc is not self.doc else proxy.touch
        self._pending.extend(self.doc.take_dirty(on_cell=touch))

    def pending_area(self):
        """Pixels the next flush() would composite (before any style growth).
        Lets the canvas decide between a full flush and a reduced preview
        without doing either."""
        if self.doc is None:
            return 0
        self._drain_dirty()
        rects = [r for r in (p.clipped_to(self.doc.width, self.doc.height)
                             for p in self._pending) if r is not None]
        if any(r == self.doc.bounds for r in rects):
            return self.doc.bounds.area
        return sum(r.area for r in rects)

    def reduced_compositor(self, factor):
        """The compositor for previews at 1/factor (engine/proxy.py). One is
        kept, with its cache of reduced layers, until the document, its size
        or the factor changes -- so the second scrub costs only compositing."""
        from ..engine.proxy import ProxyCompositor
        proxy = self._proxy
        if proxy is None or proxy.full is not self.compositor \
                or not proxy.fits(self.doc, factor):
            proxy = self._proxy = ProxyCompositor(self.compositor, factor)
        return proxy

    def composite_region(self, rect):
        return self.compositor.composite(rect)

    def read_watermark(self):
        """Effects > Watermark > Read Watermark: what Embed Watermark hid in
        the visible image, as a dict, or None."""
        from ..engine.galleryextra import read_watermark
        return read_watermark(self.compositor.composite(self.doc.bounds))

    # ---- layers ----------------------------------------------------------

    def layer_rows(self):
        """(depth, node) top-most first, which is how a panel lists them."""
        return self.doc.root.flat()

    def add_layer(self, name=None, parent=None, index=None, planes=None,
                  authoritative=None):
        from ..engine.commands import StructureDelta
        kw = {}
        if planes is not None:
            kw["planes"] = tuple(planes)
            kw["authoritative"] = tuple(authoritative or (planes[0],))
        layer = self.doc.add_layer(name or "Layer %d" % (len(self.doc.layers()) + 1),
                                   parent=parent, index=index, **kw)
        self.doc.cell(layer)
        # Adding a layer is an edit. For most of this project's life it was
        # not in history, so Ctrl+Z after "Add Layer" undid the stroke
        # before it -- the second cause of "undo skipped what I just did".
        self.history.push(StructureDelta.insertion(self.doc, layer, "Add layer"),
                          "Add layer")
        self.set_active_layer(layer)
        self._after_structure_change()
        return layer

    def add_group(self, name=None):
        from ..engine.commands import StructureDelta
        group = self.doc.add_group(name or "Group")
        self.history.push(StructureDelta.insertion(self.doc, group, "Add group"),
                          "Add group")
        self._after_structure_change()
        return group

    def remove_layer(self, layer=None):
        from ..engine.commands import StructureDelta
        target = layer or self.active_layer
        if target is None or len(self.doc.layers()) <= 1:
            return False
        # Captured BEFORE removal: the node, its slot, and every cell.
        cmd = StructureDelta.removal(self.doc, target, "Delete layer")
        self.doc.remove_layer(target)
        self.history.push(cmd, "Delete layer")
        leaves = self.doc.layers()
        self.active_layer = leaves[-1] if leaves else None
        self._after_structure_change()
        return True

    def layer_at(self, x, y):
        """The topmost visible layer with paint at (x, y), or None."""
        ix, iy = int(x), int(y)
        if not (0 <= ix < self.doc.width and 0 <= iy < self.doc.height):
            return None
        for layer in reversed(self.doc.layers()):
            if not layer.effectively_visible():
                continue
            cell = self.doc.cells.get((layer.id, self.doc.frame.id))
            if cell is None or cell.content_bbox is None:
                continue
            if cell.plane("rgba")[iy, ix, 3] > 0:
                return layer
        return None

    def align_layer(self, how, layer=None):
        """Align the layer's content to the selection, or to the canvas."""
        from ..engine import transform
        target = layer or self.active_layer
        if target is None or target.is_group:
            return False
        cell = self.doc.cells.get((target.id, self.doc.frame.id))
        if cell is None or cell.content_bbox is None:
            return False
        ref = self.doc.bounds if self.selection.selects_all() else self.selection.bbox
        dx, dy = transform.align_offset(cell.content_bbox, ref, how)
        if dx == 0 and dy == 0:
            return False
        return self._layer_pixels_op("Align layer",
                                     lambda l: transform.offset_layer(self.doc, l, dx, dy), target)

    def offset_layer(self, dx, dy, wrap=True, layer=None):
        from ..engine import transform
        return self._layer_pixels_op("Offset layer",
                                     lambda l: transform.offset_layer(self.doc, l, dx, dy, wrap),
                                     layer)

    def rotate_layer(self, degrees, layer=None):
        """Rotate a layer by any angle about the centre of its content."""
        import math as _m
        from ..engine import transform, warp
        target = layer or self.active_layer
        cell = None if target is None else self.doc.cells.get((target.id, self.doc.frame.id))
        if cell is None or cell.content_bbox is None:
            return False
        c = cell.content_bbox
        hm = warp.rotate_about(_m.radians(float(degrees)), c.x + c.w / 2.0, c.y + c.h / 2.0)
        return self._layer_pixels_op("Rotate layer",
                                     lambda l: transform.transform_layer(self.doc, l, hm), target)

    def scale_layer(self, factor_x, factor_y=None, layer=None):
        from ..engine import transform, warp
        target = layer or self.active_layer
        cell = None if target is None else self.doc.cells.get((target.id, self.doc.frame.id))
        if cell is None or cell.content_bbox is None:
            return False
        c = cell.content_bbox
        fy = factor_x if factor_y is None else factor_y
        hm = warp.scale_about(float(factor_x), float(fy), c.x + c.w / 2.0, c.y + c.h / 2.0)
        return self._layer_pixels_op("Scale layer",
                                     lambda l: transform.transform_layer(self.doc, l, hm), target)

    def rotate_image_by(self, degrees):
        from ..engine import transform
        return self._geometry("Rotate image",
                              lambda: transform.rotate_image_by(self.doc, degrees))

    def move_layer_by(self, delta, layer=None):
        """Nudge a layer up (+1, towards the top) or down within its group."""
        target = layer or self.active_layer
        if target is None or target.parent is None:
            return False
        parent = target.parent
        i = parent.index_of(target)
        j = max(0, min(i + int(delta), len(parent.children) - 1))
        if j == i:
            return False
        return self.move_layer(target, parent, j)

    def set_active_layer(self, layer):
        if layer is not self.active_layer:
            self.editing_mask = False
        self.active_layer = layer
        self.compositor.set_active(getattr(layer, "id", layer))
        self.emit("layer.active", layer=layer)

    def set_layer_property(self, layer, attr, value):
        from ..engine.commands import PropertyDelta
        cmd = PropertyDelta(layer.id, attr, getattr(layer, attr))
        setattr(layer, attr, value)
        self.history.push(cmd, "Change %s" % attr)
        self._after_structure_change()
        return value

    def move_layer(self, layer, parent, index):
        # `parent or self.doc.root` would be wrong here: an empty LayerGroup
        # is falsy because it defines __len__, so dropping into an empty
        # group silently moved the layer to the root instead.
        if parent is None:
            parent = self.doc.root
        here = layer.parent
        if here is parent and here.children.index(layer) == index:
            return False

        from ..engine.commands import ReorderDelta
        undo = ReorderDelta(
            layer.id,
            None if here is None or here is self.doc.root else here.id,
            here.children.index(layer) if here is not None else 0,
            "Reorder layer")
        parent.add(layer, index)
        self.history.push(undo, "Reorder layer")
        self._after_structure_change()
        return True

    def duplicate_layer(self, layer=None):
        """Copy a layer and everything it holds across every frame."""
        source = layer or self.active_layer
        if source is None or source.is_group:
            return None
        # The copy must have the SAME planes as the source. An index-locked
        # layer duplicated into a plain RGBA one would lose the authoritative
        # indices -- the single thing the whole indexed model exists to keep.
        copy = self.doc.add_layer(
            "%s copy" % (source.name or source.id), parent=source.parent,
            planes=tuple(source.planes) if hasattr(source, "planes") else ("rgba",),
            authoritative=tuple(getattr(source, "authoritative", ("rgba",))))
        copy.opacity, copy.blend = source.opacity, source.blend
        copy.visible = source.visible
        copy.kind, copy.params = source.kind, dict(source.params)
        copy.clip, copy.mask_enabled = source.clip, source.mask_enabled
        copy.blend_if = source.blend_if
        copy.vector_mask = getattr(source, "vector_mask", None)     # immutable: shared safely
        copy.vector_mask_enabled = getattr(source, "vector_mask_enabled", True)
        copy.fill_opacity = getattr(source, "fill_opacity", 255)
        copy.knockout = getattr(source, "knockout", "none")
        if getattr(source, "smart_source", None) is not None:
            from ..engine.layer import SmartSource
            copy.smart_source = SmartSource(copy, source.smart_source.size)
            for (lid, fid), scell in list(self.doc.cells.items()):
                if lid == source.smart_source.id:
                    self.doc.cells[(copy.smart_source.id, fid)] = _copy_surface(scell)
        copy.styles = {k: dict(v) for k, v in source.styles.items()}
        if source.mask is not None:
            from ..engine.layer import LayerMask
            copy.mask = LayerMask(copy)
            for (lid, fid), mcell in list(self.doc.cells.items()):
                if lid != source.mask.id:
                    continue
                target = self.doc.cell(copy.mask, self.doc.frame_by_id(fid))
                target.plane("rgba")[...] = mcell.plane("rgba")
                target.content_bbox = mcell.content_bbox
        for (layer_id, frame_id), cell in list(self.doc.cells.items()):
            if layer_id != source.id:
                continue
            frame = self.doc.frame_by_id(frame_id)
            if frame is None:
                continue
            target = self.doc.cell(copy, frame)
            for name in cell.authoritative:
                plane = cell.planes.get(name)
                if plane is not None:
                    target.plane(name)[...] = plane
            target.content_bbox = cell.content_bbox
            target.refresh_derived()
        from ..engine.commands import StructureDelta
        self.history.push(StructureDelta.insertion(self.doc, copy, "Duplicate layer"),
                          "Duplicate layer")
        self.set_active_layer(copy)
        self._after_structure_change()
        return copy

    def match_color(self, source_index, amount=1.0):
        """Image > Match Color: take another open image's colour statistics.

        Applied to the active layer, inside the selection; the source is the
        merged look of the other document.
        """
        from ..engine import colors
        from ..engine.commands import PixelDelta
        if not (0 <= source_index < len(self.documents)) or source_index == self.current_doc:
            return None
        layer = self.active_layer
        if layer is None or layer.is_group or getattr(layer, "kind", "raster") != "raster":
            return None
        state = self.documents[source_index]
        src_doc = state["doc"]
        source = state["compositor"].composite(src_doc.bounds)
        cell = self.doc.cell(layer)
        rect = self.doc.bounds
        delta = PixelDelta.capture(self.doc, layer.id, self.doc.frame.id, rect, "Match Color")
        matched = colors.match_color(cell.plane("rgba"), source, amount)
        cell.lerp_masked(rect, matched, self.selection.mask_for(rect))
        if delta is not None:
            self.history.push(delta, "Match Color", frame_id=self.doc.frame.id)
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    # ---- masks, clipping, adjustment and fill layers, styles ----------------

    def add_layer_mask(self, mode="reveal", layer=None):
        """Layer > Layer Mask > Reveal All / Hide All / From Selection / From
        Transparency. The new mask becomes what you paint on, as in Photoshop."""
        from ..engine.commands import MaskDelta
        from ..engine.layer import LayerMask
        owner = layer or self.active_layer
        if owner is None or owner.is_group or getattr(owner, "is_mask", False) \
                or owner.mask is not None:
            return None
        before = MaskDelta.capture(self.doc, owner, "Add Layer Mask")
        owner.mask = LayerMask(owner)
        for frame in self.doc.frames:
            if frame is not self.doc.frame and (owner.id, frame.id) not in self.doc.cells:
                continue
            cell = self.doc.cell(owner.mask, frame)
            px = cell.plane("rgba")
            px[..., 3] = 255
            if mode == "hide":
                value = 0
            elif mode == "selection":
                value = 255 if self.selection.mask is None else self.selection.mask
            elif mode == "transparency":
                src = self.doc.cells.get((owner.id, frame.id))
                value = 0 if src is None else src.plane("rgba")[..., 3]
            else:
                value = 255
            px[..., 0] = value
            px[..., 1] = value
            px[..., 2] = value
            cell._touched(self.doc.bounds)
        self.history.push(before, "Add Layer Mask")
        self.editing_mask = True
        self._after_structure_change()
        return owner.mask

    def delete_layer_mask(self, apply=False, layer=None):
        """Delete the mask -- or Apply it: bake it into the layer's alpha first."""
        from ..engine.commands import MaskDelta, PixelDelta
        from ..engine.compositor import mask_value
        owner = layer or self.active_layer
        if owner is None or getattr(owner, "mask", None) is None:
            return False
        label = "Apply Layer Mask" if apply else "Delete Layer Mask"
        self.history.begin_group()
        if apply and getattr(owner, "kind", "raster") == "raster":
            for frame in self.doc.frames:
                mcell = self.doc.cells.get((owner.mask.id, frame.id))
                cell = self.doc.cells.get((owner.id, frame.id))
                if mcell is None or cell is None or cell.content_bbox is None:
                    continue
                delta = PixelDelta.capture(self.doc, owner.id, frame.id, self.doc.bounds, label)
                m = mask_value(mcell.plane("rgba"))
                if cell.index_locked:
                    idx = cell.plane("index")
                    clear = 0 if cell.palette is None or cell.palette.transparent is None \
                        else int(cell.palette.transparent)
                    idx[m < 128] = clear
                    cell.refresh_derived()
                else:
                    px = cell.plane("rgba")
                    a = px[..., 3].astype(np.uint32)
                    px[..., 3] = ((a * m + 127) // 255).astype(np.uint8)
                cell._touched(self.doc.bounds)
                if delta is not None:
                    self.history.push(delta, label, frame_id=frame.id)
        before = MaskDelta.capture(self.doc, owner, label)
        for key in [k for k in self.doc.cells if k[0] == owner.mask.id]:
            del self.doc.cells[key]
        owner.mask = None
        self.history.push(before, label)
        self.history.end_group(label)
        self.editing_mask = False
        self._after_structure_change()
        return True

    def set_editing_mask(self, on):
        layer = self.active_layer
        self.editing_mask = bool(on) and layer is not None and getattr(layer, "mask", None) is not None
        self.emit("layer.active", layer=layer)
        return self.editing_mask

    def set_mask_enabled(self, on, layer=None):
        owner = layer or self.active_layer
        if owner is None or getattr(owner, "mask", None) is None:
            return False
        self.set_layer_property(owner, "mask_enabled", bool(on))
        return True

    def toggle_clipping(self, layer=None):
        """Layer > Create / Release Clipping Mask (Ctrl+Alt+G)."""
        target = layer or self.active_layer
        if target is None or target.is_group:
            return None
        self.set_layer_property(target, "clip", not target.clip)
        return target.clip

    def add_adjustment_layer(self, effect, params=None, name=None):
        """A layer that applies an adjustment to everything beneath it, and
        stays editable: Photoshop's adjustment layers."""
        from ..engine.layer import ADJUSTMENT
        label = "New Adjustment Layer"
        self.history.begin_group()
        layer = self.add_layer(name or self._effect_label(effect))
        layer.kind = ADJUSTMENT
        layer.params = dict(params or {}, effect=effect)
        self.add_layer_mask("reveal", layer)
        self.history.end_group(label)
        self.editing_mask = False
        self._after_structure_change()
        return layer

    @property
    def effects(self):
        from ..engine.effects import EffectRegistry
        reg = getattr(self, "_effect_reg", None)
        if reg is None:
            reg = self._effect_reg = EffectRegistry(self.db)
        return reg

    def _effect_label(self, effect):
        return self.effects.label(effect)

    def apply_effect(self, name, params=None):
        """Run an adjustment or filter on what the tools paint (the layer, or
        its mask), inside the selection, as one undo step. What the effect
        dialogs call on OK -- and so what an Action records.

        On a text layer the text is rasterized first, as a brush does, and
        the rasterizing is part of the same step."""
        label = self._effect_label(name)
        if not self.prepare_paint_target(label, "Text layer rasterized to apply %s" % label):
            return self._apply_effect(name, params)
        try:
            return self._apply_effect(name, params)
        finally:
            self.settle_paint_target()

    def _apply_effect(self, name, params=None):
        from ..engine.commands import PixelDelta
        effect = self.effects.create(name, **dict(params or {}))
        target = self.paint_target
        if effect is None or target is None or target.is_group:
            return None
        if getattr(target, "kind", "raster") == "smart":
            # On a smart object a filter is a SMART FILTER: listed, editable,
            # removable, applied by the compositor over the transformed
            # original -- never baked in.
            filters = list(target.params.get("filters", []))
            filters.append({"name": name, "params": dict(effect.props.token()), "enabled": True})
            self.set_layer_params(target, {"filters": filters})
            return self.doc.bounds
        if getattr(target, "kind", "raster") not in ("raster",) and not getattr(target, "is_mask", False):
            return None
        if getattr(self, "non_destructive", False) and getattr(target, "kind", "raster") == "raster" \
                and not getattr(target, "is_mask", False) and not target.index_locked \
                and self.selection.mask is None:
            # GIMP 3's non-destructive filters: kept as a list on the layer,
            # editable and removable, until merged. (A selection limits a
            # filter to part of the layer, which a list entry cannot carry,
            # so with a selection the filter is applied for good.)
            filters = list(target.params.get("filters", []))
            filters.append({"name": name, "params": dict(effect.props.token()), "enabled": True})
            self.set_layer_params(target, {"filters": filters})
            return self.doc.bounds
        cell = self.doc.cell(target)
        bounds = self.doc.bounds
        before = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, bounds, effect.label)
        result = effect.apply(cell.plane("rgba"))
        cell.lerp_masked(bounds, result, self.selection.mask)
        cell._touched(bounds)
        if before is not None:
            self.history.push(before, effect.label, frame_id=self.doc.frame.id)
        self.invalidate(bounds)
        self.dirty_since_save = True
        self.emit("history.changed")
        return bounds

    # ---- channels (saved selections) ---------------------------------------------

    def save_selection(self, name=None):
        """Select > Save Selection: the selection becomes a named channel."""
        from ..engine.commands import ChannelsDelta
        from ..engine.layer import Channel
        before = ChannelsDelta(self.doc, "Save Selection")
        ch = Channel(name or "Alpha %d" % (len(self.doc.channels) + 1))
        self.doc.channels.append(ch)
        cell = self.doc.cell(ch)
        px = cell.plane("rgba")
        mask = self.selection.mask
        value = 255 if mask is None else mask
        px[..., 0] = value
        px[..., 1] = value
        px[..., 2] = value
        px[..., 3] = 255
        cell._touched(self.doc.bounds)
        self.history.push(before, "Save Selection")
        self.dirty_since_save = True
        self.emit("channels.changed")
        self.emit("history.changed")
        return ch

    def channel_mask(self, index):
        from ..engine.compositor import mask_value
        if not (0 <= index < len(self.doc.channels)):
            return None
        cell = self.doc.cells.get((self.doc.channels[index].id, self.doc.frame.id))
        if cell is None:
            cell = next((c for (lid, _f), c in self.doc.cells.items()
                         if lid == self.doc.channels[index].id), None)
        return None if cell is None else mask_value(cell.plane("rgba"))

    def load_selection(self, index, mode=None):
        """Select > Load Selection: a channel back into the selection, combined
        by mode (Replace / Union / Exclude / Intersect)."""
        from ..engine.selection import REPLACE
        mask = self.channel_mask(index)
        if mask is None:
            return False
        return self._selection_op("Load Selection", lambda sel: sel.combine(mask, mode or REPLACE))

    def delete_channel(self, index):
        from ..engine.commands import ChannelsDelta
        if not (0 <= index < len(self.doc.channels)):
            return False
        before = ChannelsDelta(self.doc, "Delete Channel")
        ch = self.doc.channels.pop(index)
        for key in [k for k in self.doc.cells if k[0] == ch.id]:
            del self.doc.cells[key]
        self.history.push(before, "Delete Channel")
        self.emit("channels.changed")
        self.emit("history.changed")
        return True

    def rename_channel(self, index, name):
        if not (0 <= index < len(self.doc.channels)) or not str(name).strip():
            return False
        self.set_layer_property(self.doc.channels[index], "name", str(name).strip())
        self.emit("channels.changed")
        return True

    # ---- layer comps ------------------------------------------------------------------

    _COMP_ATTRS = ("visible", "opacity", "blend", "mask_enabled")

    def _comp_state(self):
        state = {}
        for node in self.doc.root.walk(include_self=False):
            entry = {a: getattr(node, a) for a in self._COMP_ATTRS if hasattr(node, a)}
            if hasattr(node, "styles"):
                entry["styles"] = {k: dict(v) for k, v in node.styles.items()}
            state[node.id] = entry
        return state

    def new_comp(self, name=None):
        """Layer Comps: remember which layers are shown, their opacity, modes
        and styles, to switch between versions of a design."""
        from ..engine.commands import CompsDelta
        before = CompsDelta(self.doc, "New Layer Comp")
        self.doc.comps.append({"name": name or "Layer Comp %d" % (len(self.doc.comps) + 1),
                               "state": self._comp_state()})
        self.history.push(before, "New Layer Comp")
        self.emit("comps.changed")
        self.emit("history.changed")
        return len(self.doc.comps) - 1

    def update_comp(self, index):
        from ..engine.commands import CompsDelta
        if not (0 <= index < len(self.doc.comps)):
            return False
        before = CompsDelta(self.doc, "Update Layer Comp")
        comp = dict(self.doc.comps[index])
        comp["state"] = self._comp_state()
        self.doc.comps[index] = comp
        self.history.push(before, "Update Layer Comp")
        self.emit("comps.changed")
        return True

    def delete_comp(self, index):
        from ..engine.commands import CompsDelta
        if not (0 <= index < len(self.doc.comps)):
            return False
        before = CompsDelta(self.doc, "Delete Layer Comp")
        del self.doc.comps[index]
        self.history.push(before, "Delete Layer Comp")
        self.emit("comps.changed")
        return True

    def apply_comp(self, index):
        """Show a comp: each layer back to its remembered state, one undo step."""
        from ..engine.commands import PropertyDelta
        if not (0 <= index < len(self.doc.comps)):
            return False
        label = "Apply Layer Comp"
        self.history.begin_group()
        for node_id, entry in self.doc.comps[index]["state"].items():
            node = self.doc.layer(node_id)
            if node is None:
                continue
            for attr, value in entry.items():
                if attr == "styles":
                    value = {k: dict(v) for k, v in value.items()}
                if getattr(node, attr, None) != value:
                    self.history.push(PropertyDelta(node.id, attr, getattr(node, attr), label), label)
                    setattr(node, attr, value)
        self.history.end_group(label)
        self._after_structure_change()
        return True

    # ---- smart objects -------------------------------------------------------------

    def convert_to_smart(self, layer=None):
        """Layer > Smart Object > Convert: the layer's pixels become the
        object's untouchable original; from now on it is transformed and
        filtered without loss. One undo step."""
        from ..engine import smartobject
        from ..engine.commands import PixelDelta, SourceDelta
        from ..engine.layer import SMART, SmartSource
        target = layer or self.active_layer
        if target is None or target.is_group or getattr(target, "kind", "raster") != "raster" \
                or target.index_locked:
            return None
        label = "Convert to Smart Object"
        self.history.begin_group()
        before = SourceDelta(self.doc, target, label)
        target.smart_source = SmartSource(target)
        for frame in self.doc.frames:
            cell = self.doc.cells.get((target.id, frame.id))
            if cell is None or cell.is_empty():
                continue
            src = self.doc.cell(target.smart_source, frame)
            src.plane("rgba")[...] = cell.plane("rgba")
            src._touched(self.doc.bounds)
            delta = PixelDelta.capture(self.doc, target.id, frame.id, self.doc.bounds, label)
            cell.erase_masked(self.doc.bounds, None)
            if delta is not None:
                self.history.push(delta, label, frame_id=frame.id)
        target.kind = SMART
        target.params = {"matrix": list(smartobject.IDENTITY), "src_w": self.doc.width,
                         "src_h": self.doc.height, "filters": []}
        self.history.push(before, label)
        self.history.end_group(label)
        self._after_structure_change()
        return target

    def place_embedded(self, path_or_rgba, name=None):
        """File > Place Embedded: an image as a new smart object, scaled to
        fit the canvas and centred, at its own full resolution inside."""
        from ..engine import smartobject
        from ..engine.commands import StructureDelta
        from ..engine.layer import SMART, SmartSource
        if isinstance(path_or_rgba, str):
            rgba = np.asarray(budget.open_image(path_or_rgba).convert("RGBA"))
            name = name or os.path.splitext(os.path.basename(path_or_rgba))[0]
        else:
            rgba = np.asarray(path_or_rgba, np.uint8)
        sh, sw = rgba.shape[:2]
        # Placed while a frame (or a layer in one) is active, the image goes
        # INTO the frame and is scaled to fill it -- Photoshop's Frame tool.
        from ..engine import regions
        frame = None if self.active_layer is None else regions.frame_of(self.active_layer)
        if frame is not None:
            layer = self.doc.add_layer(name or "Placed", parent=frame)
            matrix = regions.cover_matrix(sw, sh, frame.region)
        else:
            layer = self.doc.add_layer(name or "Placed")
            matrix = smartobject.fit_matrix(sw, sh, self.doc.width, self.doc.height)
        layer.kind = SMART
        layer.params = {"matrix": matrix, "src_w": sw, "src_h": sh, "filters": []}
        # The source keeps the image's own size, even when that is larger
        # than the canvas: that is what makes scaling it up again lossless.
        layer.smart_source = SmartSource(layer, (sw, sh))
        surf = self.doc.cell(layer.smart_source)
        surf.plane("rgba")[...] = rgba
        surf._touched(surf.bounds)
        self.history.push(StructureDelta.insertion(self.doc, layer, "Place"), "Place")
        self.set_active_layer(layer)
        self._after_structure_change()
        return layer

    def paste_in_perspective(self, rgba=None, name="Perspective Paste"):
        """Edit > Paste in Perspective (Vanishing Point's paste): the
        clipboard laid onto the document's perspective plane, as a smart
        object -- so it can be refiltered, rescaled or replaced afterwards
        without loss. None when there is no plane or nothing to paste."""
        from ..engine import vanishing
        from ..engine.commands import StructureDelta
        from ..engine.layer import SMART, SmartSource
        planes = getattr(self.doc, "planes", None) or []
        if not planes:
            return None
        if rgba is None:
            if self.clip is None:
                return None
            rgba = self.clip.rgba
        rgba = np.ascontiguousarray(rgba, np.uint8)
        sh, sw = rgba.shape[:2]
        m = vanishing.paste_matrix(planes[-1], sw, sh)
        layer = self.doc.add_layer(name)
        layer.kind = SMART
        layer.params = {"matrix": [float(v) for v in (m / m[2, 2]).ravel()],
                        "src_w": sw, "src_h": sh, "filters": []}
        layer.smart_source = SmartSource(layer, (sw, sh))
        surf = self.doc.cell(layer.smart_source)
        surf.plane("rgba")[...] = rgba
        surf._touched(surf.bounds)
        self.history.push(StructureDelta.insertion(self.doc, layer, "Paste in Perspective"),
                          "Paste in Perspective")
        self.set_active_layer(layer)
        self._after_structure_change()
        return layer

    def clear_planes(self):
        """Forget the perspective plane (undoable)."""
        from ..engine.commands import MarksDelta
        if not getattr(self.doc, "planes", None):
            return False
        before = MarksDelta(self.doc, "Delete Plane", ("planes",))
        self.doc.planes = []
        self.history.push(before, "Delete Plane")
        self.emit("marks.changed")
        return True

    def set_smart_filters(self, filters, layer=None):
        """Replace a layer's filter list: a smart object's smart filters, or
        a pixel layer's non-destructive filters. One undo step."""
        target = layer or self.active_layer
        if target is None or target.is_group or getattr(target, "kind", "raster") not in ("smart", "raster"):
            return False
        self.set_layer_params(target, {"filters": [dict(f) for f in filters]})
        return True

    def set_non_destructive(self, on):
        """Effects > Apply Filters Non-Destructively, remembered between runs."""
        self.non_destructive = bool(on)
        if self.session is not None:
            self.session.set_flag("NonDestructiveFilters", self.non_destructive)
        return self.non_destructive

    def layer_filters(self, layer=None):
        target = layer or self.active_layer
        if target is None or target.is_group:
            return []
        return [dict(f) for f in (target.params or {}).get("filters", [])]

    def merge_layer_filters(self, layer=None):
        """Bake a pixel layer's non-destructive filters into its pixels and
        clear the list (GIMP's Merge Filter). One undo step."""
        from ..engine.commands import PixelDelta
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "raster" \
                or not (target.params or {}).get("filters"):
            return False
        label = "Merge Filters"
        self.history.begin_group()
        img = self._layer_pixels_unmasked(target)
        d = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, self.doc.bounds, label)
        cell = self.doc.cell(target)
        cell.plane("rgba")[...] = img
        cell._touched(self.doc.bounds)
        if d is not None:
            self.history.push(d, label, frame_id=self.doc.frame.id)
        params = dict(target.params)
        params.pop("filters", None)
        self.set_layer_property(target, "params", params)
        self.history.end_group(label)
        return True

    def _layer_pixels_unmasked(self, layer):
        """A pixel layer's pixels through its filters only (no mask, no
        styles, no opacity): what merging the filters writes."""
        from ..engine.compositor import _Leaf
        cell = self.doc.cells.get((layer.id, self.doc.frame.id))
        if cell is None:
            return np.zeros((self.doc.height, self.doc.width, 4), np.uint8)
        self.compositor._frame_for_group = self.doc.frame
        return np.array(self.compositor._filtered(
            _Leaf(cell, self.blends.opcode("Normal"), 255, layer)))

    # ---- linked smart objects ---------------------------------------------------------

    def place_linked(self, path):
        """File > Place Linked: a smart object whose original is a file on
        disk. The pixels are kept in the document too, so it still renders
        when the file is missing; Update Modified Content re-reads it."""
        layer = self.place_embedded(path)
        layer.params = dict(layer.params, link=os.path.abspath(path),
                            link_mtime=float(os.path.getmtime(path)))
        return layer

    def linked_status(self):
        """[(layer, 'ok' | 'modified' | 'missing')] for every linked smart object."""
        out = []
        for lay in self.doc.layers():
            link = (lay.params or {}).get("link") if getattr(lay, "kind", "raster") == "smart" else None
            if not link:
                continue
            if not os.path.exists(link):
                out.append((lay, "missing"))
            elif abs(os.path.getmtime(link) - float(lay.params.get("link_mtime", 0))) > 1e-6:
                out.append((lay, "modified"))
            else:
                out.append((lay, "ok"))
        return out

    def update_linked(self, force=False):
        """Layer > Smart Object > Update Modified Content: re-read every linked
        file that changed (or all, with force). Returns how many updated."""
        n = 0
        stale = [l for l, st in self.linked_status() if st == "modified" or (force and st == "ok")]
        if not stale:
            return 0
        self.history.begin_group()
        for lay in stale:
            path = lay.params["link"]
            if self.replace_smart_contents(path, lay):
                self.set_layer_params(lay, {"link_mtime": float(os.path.getmtime(path))})
                n += 1
        self.history.end_group("Update Modified Content")
        return n

    def relink(self, path, layer=None):
        """Layer > Smart Object > Relink to File."""
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "smart":
            return False
        self.history.begin_group()
        ok = self.replace_smart_contents(path, target)
        if ok:
            self.set_layer_params(target, {"link": os.path.abspath(path),
                                           "link_mtime": float(os.path.getmtime(path))})
        self.history.end_group("Relink")
        return ok

    def replace_smart_contents(self, path_or_rgba, layer=None):
        """Layer > Smart Object > Replace Contents: a new original, keeping
        the object's transform (rescaled so it fills the same box)."""
        from ..engine.commands import SourceDelta
        from ..engine.surface import Surface
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "smart":
            return False
        if isinstance(path_or_rgba, str):
            rgba = np.asarray(budget.open_image(path_or_rgba).convert("RGBA"))
        else:
            rgba = np.asarray(path_or_rgba, np.uint8)
        label = "Replace Contents"
        before = SourceDelta(self.doc, target, label)
        from ..engine.layer import SmartSource
        # The new source has the same id as the old one, so the old cells must
        # leave the map first -- else doc.cell() hands back the OLD cell and
        # the new pixels are written into the very object the undo kept.
        for key in [k for k in self.doc.cells if k[0] == target.smart_source.id]:
            del self.doc.cells[key]
        sh, sw = rgba.shape[:2]
        target.smart_source = SmartSource(target, (sw, sh))
        surf = self.doc.cell(target.smart_source)
        surf.plane("rgba")[...] = rgba
        surf._touched(surf.bounds)
        m = np.asarray(target.params["matrix"], np.float64).reshape(3, 3)
        k = np.diag([target.params["src_w"] / float(sw), target.params["src_h"] / float(sh), 1.0])
        target.params = dict(target.params, matrix=[float(v) for v in (m @ k).ravel()],
                             src_w=sw, src_h=sh)
        self.history.push(before, label)
        self._after_structure_change()
        return True

    def edit_smart_contents(self, layer=None):
        """Layer > Smart Object > Edit Contents: the object's original opens
        in its own tab, at its own size. Edit it with anything; Save (or
        Update Smart Object) puts the result back into the parent, keeping
        the object's transform and smart filters. The parent's original is
        never touched until then, and that update is one undo step there."""
        from ..engine.layer import SMART
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != SMART:
            return None
        parent = self.doc
        src = self.doc.cell(target.smart_source)
        rgba = src.plane("rgba").copy()
        h, w = rgba.shape[:2]
        doc = Document(w, h, settings=self.settings)
        lay = doc.add_layer(target.name)
        surf = doc.cell(lay)
        surf.plane("rgba")[...] = rgba
        surf._touched(doc.bounds)
        self._adopt(doc, path=None, link=(parent, target.id))
        return doc

    def update_smart_link(self):
        """Write this contents tab back into its parent's smart object.
        False when this is not a contents tab, or the parent (or the layer)
        has since been closed or deleted."""
        link = getattr(self, "smart_link", None)
        if link is None:
            return False
        parent, layer_id = link
        index = next((i for i, st in enumerate(self.documents)
                      if st is not None and st.get("doc") is parent), None)
        if index is None:
            return False
        rgba = self.merged().copy()
        here = self.current_doc
        self.switch_document(index)
        target = self.doc.layer(layer_id)
        ok = bool(target is not None and getattr(target, "kind", "raster") == "smart"
                  and self.replace_smart_contents(rgba, target))
        self.switch_document(here)
        if ok:
            self.dirty_since_save = False
            self._saved_marker = self.history.marker()
            self.emit("documents.changed")
        return ok

    # ---- refine edge, sky replacement, merge to HDR, PDF -----------------------------

    def refine_selection(self, radius=4, smooth=0, feather=0.0, contrast=0, shift=0,
                         decontaminate=False, amount=50, output="selection"):
        """Select > Refine Edge: snap the selection to the image's edges.

        output (refine.OUTPUTS) is CS6's Output To: the selection itself, a
        mask on the active layer, or a copy of the active layer cut out by
        the refined edge -- its alpha ("new_layer") or a layer mask
        ("new_layer_mask"). The new layer is put above the original, which
        is hidden, and the selection is dropped, as Photoshop does.
        Decontaminate Colors cleans the copy's edge colours (refine.
        decontaminate), so it forces a new-layer output: asked for with
        "selection" or "layer_mask" it becomes "new_layer_mask", which is
        what Photoshop switches to. One undo step either way."""
        from ..engine import refine
        if self.selection.mask is None:
            return False
        if output not in refine.OUTPUTS:
            raise ValueError("unknown Refine Edge output %r" % (output,))
        image = self.merged()
        if output == "selection" and not decontaminate:
            return self._selection_op("Refine Edge", lambda sel: setattr(
                sel, "mask", refine.refine_mask(image, sel.mask, radius, smooth, feather,
                                                contrast, shift)))
        if decontaminate and output not in refine.COLOR_OUTPUTS:
            output = "new_layer_mask"
        source = self.active_layer
        if source is None or source.is_group or getattr(source, "kind", "raster") != "raster":
            return False
        if output == "layer_mask" and source.mask is not None:
            return False
        mask = refine.refine_mask(image, self.selection.mask, radius, smooth, feather,
                                  contrast, shift)

        def masked(layer):
            # As Sky Replacement does: a reveal-all mask, then its values.
            self.add_layer_mask("reveal", layer)
            mcell = self.doc.cell(layer.mask)
            px = mcell.plane("rgba")
            px[..., 0] = px[..., 1] = px[..., 2] = mask
            mcell._touched(self.doc.bounds)
            self.editing_mask = False

        self.history.begin_group()
        try:
            if output == "layer_mask":
                masked(source)
            else:
                rgba = self.doc.cell(source).plane("rgba").copy()
                if decontaminate:
                    rgba = refine.decontaminate(rgba, mask, amount)
                if output == "new_layer":
                    rgba[..., 3] = (rgba[..., 3].astype(np.uint16) * mask // 255).astype(np.uint8)
                parent = source.parent
                index = parent.index_of(source) + 1 if parent is not None else None
                layer = self.add_layer("%s copy" % (source.name or "Layer"), parent=parent,
                                       index=index)
                cell = self.doc.cell(layer)
                cell.plane("rgba")[...] = rgba
                cell._touched(self.doc.bounds)
                if output == "new_layer_mask":
                    masked(layer)
                self.set_layer_property(source, "visible", False)
                self.set_active_layer(layer)
            self._selection_op("Deselect", lambda s: s.select_all())
        finally:
            self.history.end_group("Refine Edge")
        self.invalidate()
        self.dirty_since_save = True
        self.emit("history.changed")
        return True

    def select_sky(self, tolerance=3.0, shift=0):
        """Select > Sky: where the sky is, as a selection."""
        from ..engine import refine
        mask = refine.sky_mask(self.merged(), tolerance=tolerance, shift=shift)
        return self._selection_op("Select Sky", lambda sel: setattr(sel, "mask", mask))

    def sky_replace(self, source="clouds", tolerance=3.0, shift=0, seed=0):
        """Edit > Sky Replacement: a new layer holding the replacement sky,
        masked to where the sky was -- so the edge can still be painted --
        all as one undo step. source: a preset name, or the index of
        another open document (scaled to cover the canvas)."""
        from ..engine import refine
        from ..engine.transform import resample_rgba
        doc = self.doc
        mask = refine.sky_mask(self.merged(), tolerance=tolerance, shift=shift)
        if not (mask >= 128).any():
            return None
        if isinstance(source, int):
            if not (0 <= source < len(self.documents)) or source == self.current_doc:
                return None
            state = self.documents[source]
            img = state["compositor"].composite(state["doc"].bounds)
            sh, sw = img.shape[:2]
            k = max(doc.width / float(sw), doc.height / float(sh))
            big = resample_rgba(img, max(1, int(round(sw * k))), max(1, int(round(sh * k))), "bicubic")
            sky = big[:doc.height, (big.shape[1] - doc.width) // 2:(big.shape[1] - doc.width) // 2 + doc.width]
        else:
            sky = refine.sky_preset(source, doc.width, doc.height, seed)
        label = "Sky Replacement"
        self.history.begin_group()
        layer = self.add_layer("Sky")
        cell = doc.cell(layer)
        cell.plane("rgba")[...] = sky
        cell._touched(doc.bounds)
        self.add_layer_mask("reveal", layer)
        mcell = doc.cell(layer.mask)
        px = mcell.plane("rgba")
        px[..., 0] = px[..., 1] = px[..., 2] = mask
        mcell._touched(doc.bounds)
        self.history.end_group(label)
        self.editing_mask = False
        self._after_structure_change()
        return layer

    def merge_hdr(self, indices, contrast=1.0, saturation=1.0, exposure=1.0):
        """File > Automate > Merge to HDR: fuse bracketed exposures (other
        open documents of the same size) into a new document."""
        from ..engine import refine
        images = []
        for i in indices:
            if not (0 <= i < len(self.documents)):
                continue
            st = self.documents[i] if i != self.current_doc else self._capture()
            images.append(st["compositor"].composite(st["doc"].bounds))
        if len(images) < 2 or len({im.shape for im in images}) != 1:
            raise ValueError("Merge to HDR needs two or more open images of the same size")
        fused = refine.exposure_fusion(images, contrast, saturation, exposure)
        h, w = fused.shape[:2]
        self.new_document(w, h, background=None)
        cell = self.doc.cell(self.active_layer)
        cell.plane("rgba")[...] = fused
        cell._touched(self.doc.bounds)
        self.active_layer.name = "Merged HDR"
        self.invalidate()
        return self.doc

    def export_pdf(self, path, dpi=300):
        """The merged image as a one-page PDF at a given resolution."""
        from PIL import Image
        img = Image.fromarray(self.merged(), "RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        save_image(bg, path, "PDF", resolution=float(dpi))
        return path

    # ---- brush presets ------------------------------------------------------------

    BUILTIN_BRUSHES = {
        "brush": {
            "Hard round": {"size": 12, "hardness": 1.0, "size_jitter": 0, "opacity_jitter": 0,
                           "scatter": 0, "count": 1},
            "Soft round": {"size": 40, "hardness": 0.0, "size_jitter": 0, "opacity_jitter": 0,
                           "scatter": 0, "count": 1},
            "Spray": {"size": 4, "hardness": 0.6, "size_jitter": 60, "opacity_jitter": 50,
                      "scatter": 400, "count": 10},
            "Chalk": {"size": 18, "hardness": 0.9, "size_jitter": 30, "opacity_jitter": 60,
                      "scatter": 30, "count": 3},
            "Leaves": {"size": 22, "hardness": 0.8, "size_jitter": 70, "opacity_jitter": 30,
                       "scatter": 250, "count": 2},
        },
        "pencil": {"Pixel": {"size": 1}, "2 px": {"size": 2}, "Block 4": {"size": 4}},
        "eraser": {"Hard": {"size": 16, "hardness": 1.0}, "Soft": {"size": 40, "hardness": 0.0}},
    }

    def _brushes_path(self):
        return os.path.join(self.state_dir, "brushes.json") if self.state_dir else None

    def brush_presets(self, tool=None):
        """{preset: options} for a tool (the active one by default): the
        built-in ones and the user's own, which win on a name clash."""
        import json
        tool = tool or self.tool_name
        out = dict(self.BUILTIN_BRUSHES.get(tool, {}))
        path = self._brushes_path()
        if path and os.path.exists(path):
            try:
                with open(path) as fh:
                    out.update(json.load(fh).get(tool, {}))
            except (OSError, ValueError):
                pass
        return out

    def save_brush_preset(self, name, tool=None):
        """Remember the tool's current options under a name."""
        import json
        tool = tool or self.tool_name
        path = self._brushes_path()
        if not path or self.tool is None:
            return False
        data = {}
        if os.path.exists(path):
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = {}
        spec = [o.name for o in self.tools.spec(tool) if o.stores]
        opts = {k: v for k, v in self.tool_option_values(tool).items() if k in spec}
        data.setdefault(tool, {})[str(name)] = _plain(opts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with atomic_write(path, "w") as fh:
            json.dump(data, fh, indent=1)
        self.emit("brushes.changed")
        return True

    def apply_brush_preset(self, name, tool=None):
        tool = tool or self.tool_name
        preset = self.brush_presets(tool).get(name)
        if preset is None:
            return False
        for key, value in preset.items():
            self.set_tool_option(key, value, tool)
        return True

    def delete_brush_preset(self, name, tool=None):
        import json
        tool = tool or self.tool_name
        path = self._brushes_path()
        if not path or not os.path.exists(path):
            return False
        with open(path) as fh:
            data = json.load(fh)
        if data.get(tool, {}).pop(name, None) is None:
            return False
        with atomic_write(path, "w") as fh:
            json.dump(data, fh, indent=1)
        self.emit("brushes.changed")
        return True

    # ---- actions: record, replay, batch --------------------------------------

    def start_recording(self, name):
        """Actions panel > Record. Menu commands are logged until stopped."""
        self.recording = {"name": str(name), "steps": []}
        self.emit("actions.changed")

    def stop_recording(self):
        rec, self.recording = getattr(self, "recording", None), None
        if rec is not None and rec["steps"]:
            self.actions()[rec["name"]] = rec["steps"]
            self.save_actions()
        self.emit("actions.changed")
        return rec

    def _record(self, op, args, kwargs):
        rec = getattr(self, "recording", None)
        if rec is None:
            return
        rec["steps"].append({"op": op, "args": _plain(args), "kwargs": _plain(kwargs)})
        self.emit("actions.changed")

    def actions(self):
        if getattr(self, "_actions", None) is None:
            self._actions = {}
            path = self._actions_path()
            if path and os.path.exists(path):
                import json
                try:
                    with open(path) as fh:
                        self._actions = json.load(fh)
                except (OSError, ValueError):
                    self._actions = {}
        return self._actions

    def _actions_path(self):
        return os.path.join(self.state_dir, "actions.json") if self.state_dir else None

    def save_actions(self):
        path = self._actions_path()
        if not path:
            return False
        import json
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with atomic_write(path, "w") as fh:
            json.dump(self.actions(), fh, indent=1)
        return True

    def delete_action(self, name):
        if self.actions().pop(name, None) is not None:
            self.save_actions()
            self.emit("actions.changed")
            return True
        return False

    def play_action(self, name_or_steps):
        """Run an action on the current document as ONE undo step."""
        steps = self.actions().get(name_or_steps) if isinstance(name_or_steps, str) else name_or_steps
        if not steps:
            return False
        label = "Action: %s" % (name_or_steps if isinstance(name_or_steps, str) else "steps")
        self.history.begin_group()
        resized = False
        try:
            for step in steps:
                op = step["op"]
                if op not in RECORDABLE:
                    continue          # an action file is data; it may only call these
                before = (self.doc.width, self.doc.height)
                getattr(self, op)(*_tuples(step.get("args", [])), **_tuples(step.get("kwargs", {})))
                resized = resized or before != (self.doc.width, self.doc.height)
        finally:
            self.history.end_group(label)
        if resized:
            self._after_geometry_change()
        self.compositor.invalidate()
        self.invalidate()
        self.emit("history.changed")
        return True

    def batch(self, action, paths, out_dir, fmt="png"):
        """File > Automate > Batch: open each file, play the action, export
        it to out_dir in fmt, close it. Returns [(source, output or error)]."""
        os.makedirs(out_dir, exist_ok=True)
        report = []
        for path in paths:
            try:
                self.open_path(path)
                self.play_action(action)
                base = os.path.splitext(os.path.basename(path))[0]
                target = os.path.join(out_dir, "%s.%s" % (base, fmt))
                if fmt == "ochre":
                    save(self.doc, target)
                else:
                    export_flat(self.doc, target)
                report.append((path, target))
            except Exception as exc:                       # noqa: BLE001
                report.append((path, "error: %s" % exc))
            finally:
                if self.doc is not None and len(self.documents) > 1:
                    self.close_document()
        return report

    def add_fill_layer(self, fill="solid", name=None, **params):
        """A layer that generates its content: a solid colour or a gradient."""
        from ..engine.layer import FILL
        label = "New Fill Layer"
        self.history.begin_group()
        layer = self.add_layer(name or {"solid": "Color Fill", "gradient": "Gradient Fill",
                                        "pattern": "Pattern Fill"}.get(fill, "Fill"))
        layer.kind = FILL
        p = {"type": fill}
        if fill == "solid":
            p["color"] = tuple(params.get("color", self.primary))
        elif fill == "pattern":
            from ..engine import patterns
            pname = params.get("pattern", "checker")
            p["pattern"] = pname
            p["scale"] = float(params.get("scale", 100))
            p["tile"] = "" if pname in patterns.BUILTIN else \
                patterns.encode_tile(patterns.tile(pname, self.state_dir))
        else:
            p["start"] = tuple(params.get("start", self.primary))
            p["end"] = tuple(params.get("end", self.secondary))
            p["angle"] = float(params.get("angle", 90))
        layer.params = p
        if self.selection.mask is not None:
            self.add_layer_mask("selection", layer)
        self.history.end_group(label)
        self.editing_mask = False
        self._after_structure_change()
        return layer

    def set_layer_params(self, layer, params):
        """Re-edit an adjustment or fill layer."""
        merged = dict(layer.params)
        merged.update(params)
        return self.set_layer_property(layer, "params", merged)

    def set_layer_styles(self, layer, styles):
        """Layer > Layer Style. {name: params}; params may carry enabled=False."""
        clean = {k: dict(v) for k, v in (styles or {}).items() if v}
        return self.set_layer_property(layer, "styles", clean)

    def rasterize_layer(self, layer=None):
        """Bake a layer's styles, mask and generated content into plain pixels."""
        from ..engine.commands import MaskDelta, PixelDelta, PropertyDelta
        from ..engine.compositor import _Leaf
        target = layer or self.active_layer
        if target is None or target.is_group or getattr(target, "kind", "raster") == "adjustment":
            return False
        label = "Rasterize Layer"
        self.history.begin_group()
        for frame in self.doc.frames:
            if getattr(target, "kind", "raster") == "raster" and \
                    (target.id, frame.id) not in self.doc.cells:
                continue
            if getattr(target, "kind", "raster") == "smart" and frame is not self.doc.frame:
                continue
            cell = self.doc.cell(target, frame)
            leaf = _Leaf(cell if getattr(target, "kind", "raster") == "raster" else None,
                         self.blends.opcode("Normal"), 255, target)
            out = np.zeros((self.doc.height, self.doc.width, 4), np.uint8)
            self.compositor._blend_leaf(out, leaf, self.doc.bounds, frame)
            delta = PixelDelta.capture(self.doc, target.id, frame.id, self.doc.bounds, label)
            cell.plane("rgba")[...] = out
            cell._touched(self.doc.bounds)
            if delta is not None:
                self.history.push(delta, label, frame_id=frame.id)
        # The pixels now carry the styles and the Fill opacity, so both reset.
        for attr, empty in (("styles", {}), ("kind", "raster"), ("params", {}),
                            ("fill_opacity", 255)):
            if getattr(target, attr) != empty:
                self.history.push(PropertyDelta(target.id, attr, getattr(target, attr)), label)
                setattr(target, attr, empty)
        if getattr(target, "smart_source", None) is not None:
            from ..engine.commands import SourceDelta
            self.history.push(SourceDelta(self.doc, target, label), label)
            for key in [k for k in self.doc.cells if k[0] == target.smart_source.id]:
                del self.doc.cells[key]
            target.smart_source = None
        if target.mask is not None:
            self.history.push(MaskDelta.capture(self.doc, target, label), label)
            for key in [k for k in self.doc.cells if k[0] == target.mask.id]:
                del self.doc.cells[key]
            target.mask = None
        self.history.end_group(label)
        self.editing_mask = False
        self._after_structure_change()
        return True

    # ---- merging ---------------------------------------------------------

    def merge_down(self, layer=None):
        """Composite the layer onto the one beneath it; one undo entry."""
        from ..engine import transform
        from ..engine.commands import PixelDelta, StructureDelta
        upper = layer or self.active_layer
        if upper is None:
            return False
        lower = transform.layer_below(self.doc, upper)
        if lower is None:
            return False
        plain = (getattr(upper, "kind", "raster") == "raster" and upper.mask is None
                 and not upper.styles and not upper.clip
                 and getattr(upper, "fill_opacity", 255) == 255
                 and not (upper.params or {}).get("filters"))
        rects = transform.merge_rects(self.doc, upper, lower)
        if not plain:
            # An adjustment, a fill or a style reaches past the upper layer's
            # own pixels, so the whole canvas is captured for undo.
            rects = {f.id: self.doc.bounds for f in self.doc.frames}
        self.history.begin_group()
        for frame_id, rect in rects.items():
            self.doc.cell(lower, self.doc.frame_by_id(frame_id))
            delta = PixelDelta.capture(self.doc, lower.id, frame_id, rect, "Merge down")
            if delta is not None:
                self.history.push(delta, "Merge down", frame_id=frame_id)
        self.history.push(StructureDelta.removal(self.doc, upper, "Merge down"), "Merge down")
        self.history.end_group("Merge down")
        if plain:
            transform.merge_down(self.doc, upper, lower, self.blends)
        else:
            # Whatever the upper layer LOOKS like -- mask, styles, adjustment,
            # fill, clipping -- is what lands on the lower one.
            from ..engine.compositor import _Leaf
            for frame in self.doc.frames:
                cell = self.doc.cell(lower, frame)
                window = cell.plane("rgba").copy()
                usurf = self.doc.cells.get((upper.id, frame.id))
                leaf = _Leaf(usurf, self.blends.opcode(upper.blend), upper.opacity, upper)
                if usurf is None and getattr(upper, "kind", "raster") == "raster":
                    continue
                self.compositor._blend_leaf(window, leaf, self.doc.bounds, frame)
                if cell.index_locked:
                    transform.composite_onto(cell, window, self.doc.bounds,
                                             self.blends.opcode("Normal"), 255)
                else:
                    cell.plane("rgba")[...] = window
                    cell._touched(self.doc.bounds)
            self.doc.remove_layer(upper)
        self.set_active_layer(lower)
        self._after_structure_change()
        return True

    def flatten(self):
        """Every visible layer into one. Indexed stays indexed when it can."""
        from ..engine import transform
        from ..engine.commands import StructureDelta
        leaves = self.doc.layers()
        if len(self.doc.root.children) <= 1 and len(leaves) <= 1:
            return False
        keep_indexed = (self.doc.palette is not None
                        and leaves and all(l.index_locked for l in leaves))

        self.history.begin_group()
        # Removals are pushed TOP-DOWN so that undo, which replays a group in
        # reverse, re-inserts bottom-up. Each delta stores an absolute slot,
        # and inserting the top layer first into an emptied group clamps its
        # index and ends with siblings swapped.
        for node in reversed(list(self.doc.root.children)):
            self.history.push(StructureDelta.removal(self.doc, node, "Flatten"), "Flatten")
        # Composite each frame BEFORE the stack is torn down.
        flats = {f.id: self.compositor.composite(self.doc.bounds, f) for f in self.doc.frames}
        for node in list(self.doc.root.children):
            self.doc.remove_layer(node)
        if keep_indexed:
            merged = self.doc.add_layer("Background", planes=("index", "rgba"),
                                        authoritative=("index",))
        else:
            merged = self.doc.add_layer("Background")
        for frame in self.doc.frames:
            cell = self.doc.cell(merged, frame)
            if keep_indexed:
                transform.composite_onto(cell, flats[frame.id], self.doc.bounds,
                                         self.blends.opcode("Normal"), 255)
            else:
                cell.plane("rgba")[...] = flats[frame.id]
                cell._after_write(self.doc.bounds, "rgba")
        self.history.push(StructureDelta.insertion(self.doc, merged, "Flatten"), "Flatten")
        self.history.end_group("Flatten")
        self.set_active_layer(merged)
        self._after_structure_change()
        return True

    # ---- layer geometry --------------------------------------------------

    def _layer_pixels_op(self, label, fn, layer=None):
        from ..engine.commands import PixelDelta
        target = layer or self.active_layer
        if target is None or target.is_group:
            return False
        self.history.begin_group()
        for frame in self.doc.frames:
            cell = self.doc.cells.get((target.id, frame.id))
            if cell is None or cell.content_bbox is None:
                continue
            self.doc.ensure_warm(frame)
            delta = PixelDelta.capture(self.doc, target.id, frame.id, self.doc.bounds, label)
            if delta is not None:
                self.history.push(delta, label, frame_id=frame.id)
        self.history.end_group(label)
        fn(target)
        self._after_structure_change()
        return True

    def flip_layer(self, horizontal=True, layer=None):
        from ..engine import transform
        return self._layer_pixels_op(
            "Flip layer", lambda l: transform.flip_layer(self.doc, l, horizontal), layer)

    def rotate_layer_180(self, layer=None):
        from ..engine import transform
        return self._layer_pixels_op(
            "Rotate layer", lambda l: transform.rotate_layer_180(self.doc, l), layer)

    # ---- document geometry -----------------------------------------------

    def _geometry(self, label, fn):
        """Run a whole-document geometry change as one undo entry."""
        from ..engine.commands import GeometryDelta
        if self.tool is not None and self.tool.active:
            self.cancel_stroke()
        cmd = GeometryDelta.capture(self.doc, self.selection, label)
        result = fn()
        if result is None:
            return False
        self.history.push(cmd, label)
        self._after_geometry_change()
        return True

    def resize_image(self, width, height, method="bilinear"):
        from ..engine import transform
        if (int(width), int(height)) == (self.doc.width, self.doc.height):
            return False
        return self._geometry("Resize image",
                              lambda: transform.resize_image(self.doc, width, height, method))

    def resize_canvas(self, width, height, anchor="center", fill=None):
        """Image > Canvas Size. fill="content_aware" fills the new area of the
        bottom layer from the picture (Photoshop's content-aware canvas
        extension, the classical cousin of Generative Expand)."""
        from ..engine import transform
        if (int(width), int(height)) == (self.doc.width, self.doc.height):
            return False
        ax, ay = transform.ANCHORS.get(anchor, transform.ANCHORS["center"]) \
            if isinstance(anchor, str) else anchor
        dx = int(round((int(width) - self.doc.width) * ax))
        dy = int(round((int(height) - self.doc.height) * ay))
        return self.reframe_canvas(int(width), int(height), dx, dy, fill)

    def reframe_canvas(self, width, height, dx, dy, fill=None):
        """A new canvas size with the old picture moved by (dx, dy) -- what
        Canvas Size and a crop dragged past the edge both are -- optionally
        content-aware filling the bottom layer's new area. One undo step."""
        from ..engine import transform
        old = Rect(dx, dy, self.doc.width, self.doc.height)
        label = "Canvas size" if fill is None else "Canvas size (content-aware)"
        self.history.begin_group()
        done = self._geometry(label, lambda: transform.reframe(self.doc, width, height, dx, dy))
        if done and fill == "content_aware":
            self._fill_new_area(old, label)
        self.history.end_group(label)
        return done

    def _fill_new_area(self, old_rect, label):
        from ..engine import inpaint
        from ..engine.commands import PixelDelta
        leaves = [l for l in self.doc.layers() if getattr(l, "kind", "raster") == "raster"
                  and not l.index_locked]
        if not leaves:
            return False
        lay = leaves[0]
        cell = self.doc.cell(lay)
        px = cell.plane("rgba")
        hole = np.ones((self.doc.height, self.doc.width), bool)
        inside = old_rect.clipped_to(self.doc.width, self.doc.height)
        if inside is not None:
            hole[inside.slice()] = False
        hole &= px[..., 3] < 255
        if not hole.any() or hole.all():
            return False
        d = PixelDelta.capture(self.doc, lay.id, self.doc.frame.id, self.doc.bounds, label)
        filled = inpaint.fill_hole(px, hole, "content_aware")
        px[...] = filled
        cell._touched(self.doc.bounds)
        if d is not None:
            self.history.push(d, label, frame_id=self.doc.frame.id)
        self.invalidate()
        return True

    def select_subject(self):
        """Select > Subject: the main subject, by colour models (no trained model)."""
        from ..engine import segment
        m = segment.subject_mask(self.merged())
        return self._selection_op("Select Subject", lambda sel: setattr(sel, "mask", m))

    def remove_background(self, layer=None):
        """Layer > Remove Background: the subject kept by a layer mask (so the
        background is hidden, not deleted, and can be painted back)."""
        from ..engine import segment
        target = layer or self.active_layer
        if target is None or target.is_group:
            return False
        m = segment.subject_mask(self._layer_pixels(target))
        if not m.any():
            return False
        label = "Remove Background"
        if target.mask is not None:
            # Already masked: the subject is multiplied into the mask it has.
            from ..engine.commands import PixelDelta
            from ..engine.compositor import mask_value
            mcell = self.doc.cell(target.mask)
            d = PixelDelta.capture(self.doc, target.mask.id, self.doc.frame.id, self.doc.bounds, label)
            px = mcell.plane("rgba")
            v = (mask_value(px).astype(np.uint32) * m.astype(np.uint32) + 127) // 255
            px[..., 0] = px[..., 1] = px[..., 2] = v.astype(np.uint8)
            px[..., 3] = 255
            mcell._touched(self.doc.bounds)
            if d is not None:
                self.history.push(d, label, frame_id=self.doc.frame.id)
            self.compositor.invalidate()
            self.invalidate()
            self.emit("history.changed")
            return True
        before = self.selection.mask
        self.history.begin_group()
        self.selection.mask = m
        self.selection._bbox = None
        try:
            self.add_layer_mask("selection", target)
        finally:
            self.selection.mask = before
            self.selection._bbox = None
        self.history.end_group(label)
        return True

    def content_aware_scale(self, width, height, protect=True):
        """Image > Content-Aware Scale: resize by seam carving. The seams are
        found on the merged image (the selection, if any, protected) and the
        same seams are taken from every layer, mask and frame."""
        from ..engine import seamcarve, transform
        from ..engine.geometry import Rect
        width, height = max(1, int(width)), max(1, int(height))
        if (width, height) == (self.doc.width, self.doc.height):
            return False
        merged = self.merged().copy()
        prot = self.selection.mask if protect and self.selection.mask is not None else None
        cols, rows_t = seamcarve.maps(merged, width, height, prot)
        sx, sy = width / float(self.doc.width), height / float(self.doc.height)

        def run():
            # Paths, marks and text move proportionally (seams are not
            # uniform, so this is the honest approximation for outlines).
            transform._map_paths(self.doc, lambda p: (p[0] * sx, p[1] * sy))
            transform._map_text(self.doc, lambda p: (p[0] * sx, p[1] * sy), (sx, sy))
            transform._map_smart(self.doc, np.diag([sx, sy, 1.0]))
            return transform._rebuild(self.doc, width, height,
                                      lambda s, n, p: seamcarve.apply_maps(p, cols, rows_t),
                                      lambda r: Rect(0, 0, width, height))
        return self._geometry("Content-Aware Scale", run)

    def crop_to_selection(self):
        from ..engine import transform
        if self.selection.selects_all():
            return False
        rect = self.selection.bbox
        if rect.is_empty:
            return False
        done = self._geometry("Crop", lambda: transform.crop(self.doc, rect))
        if done:
            self.selection.select_all()
            self.emit("selection.changed")
        return done

    def flip_image(self, horizontal=True):
        from ..engine import transform
        label = "Flip horizontal" if horizontal else "Flip vertical"
        return self._geometry(label, lambda: transform.flip_document(self.doc, horizontal))

    def rotate_image(self, quarter_turns):
        from ..engine import transform
        return self._geometry("Rotate image",
                              lambda: transform.rotate_document(self.doc, quarter_turns))

    def _after_geometry_change(self):
        """The canvas changed size: everything sized to it is rebuilt.

        The display buffer's stability contract is "replace contents, never
        identity" -- which holds for edits, and cannot for a canvas that is
        now a different shape. So this is the one sanctioned reallocation,
        and the signal tells the canvas to re-alias.
        """
        if self.display is None or self.display.shape[:2] != (self.doc.height, self.doc.width):
            self.display = np.zeros((self.doc.height, self.doc.width, 4), dtype=np.uint8)
        if (self.selection.width, self.selection.height) != (self.doc.width, self.doc.height):
            self.selection.width, self.selection.height = self.doc.width, self.doc.height
            self.selection.mask = None
            self.selection._bbox = None
        self.compositor.invalidate()
        self._pending = [self.doc.bounds]
        self.dirty_since_save = True
        if self.session is not None:
            self.session.remember_size(self.doc.width, self.doc.height)
        self.emit("document.resized", width=self.doc.width, height=self.doc.height)
        self.emit("layers.changed")
        self.emit("selection.changed")

    # ---- clipboard -------------------------------------------------------

    def copy(self, merged=False):
        from ..engine import clipboard
        if self.active_layer is None and not merged:
            return None
        self.clip = clipboard.copy_selection(
            self.doc, self.active_layer, self.doc.frame, self.selection,
            merged=merged, compositor=self.compositor)
        if self.clip is not None:
            self.emit("clipboard.changed", clip=self.clip)
        return self.clip

    def cut(self):
        clip = self.copy()
        if clip is not None:
            self.erase_selection()
        return clip

    def _selection_window(self):
        rect = self.selection.bbox.clipped_to(self.doc.width, self.doc.height)
        if rect is None or rect.is_empty:
            return None, None
        return rect, self.selection.mask_for(rect)

    def erase_selection(self):
        """Delete key: clear the selected pixels on the active layer."""
        from ..engine.commands import PixelDelta
        if self.active_layer is None or self.active_layer.is_group:
            return None
        rect, mask = self._selection_window()
        if rect is None:
            return None
        self.prepare_paint_target("Erase selection")
        cell = self.doc.cell(self.active_layer)
        delta = PixelDelta.capture(self.doc, self.active_layer.id, self.doc.frame.id,
                                   rect, "Erase selection")
        cell.erase_masked(rect, mask)
        if delta is not None:
            self.history.push(delta, "Erase selection", frame_id=self.doc.frame.id)
        self.settle_paint_target()
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def fill_selection(self, colour=None):
        """Backspace: fill the selection with the primary colour."""
        from ..engine.commands import PixelDelta
        if self.active_layer is None or self.active_layer.is_group:
            return None
        rect, mask = self._selection_window()
        if rect is None:
            return None
        self.prepare_paint_target("Fill selection")
        cell = self.doc.cell(self.active_layer)
        delta = PixelDelta.capture(self.doc, self.active_layer.id, self.doc.frame.id,
                                   rect, "Fill selection")
        rgba = np.array(colour or self.primary, dtype=np.uint8)
        block = np.broadcast_to(rgba, (rect.h, rect.w, 4))
        cell.apply_masked(rect, block, mask)
        if delta is not None:
            self.history.push(delta, "Fill selection", frame_id=self.doc.frame.id)
        self.settle_paint_target()
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def inpaint_selection(self, method="content_aware"):
        """Edit > Content-Aware Fill: rebuild the selected area from its surroundings.

        The selection is the hole; its antialiased edge becomes a soft blend
        between the fill and what was there. 'smooth' fills with the smoothest
        colour surface instead of texture, for flat areas.
        """
        from ..engine import inpaint
        from ..engine.commands import PixelDelta
        if self.active_layer is None or self.active_layer.is_group:
            return None
        if self.selection.mask is None:
            return None                       # nothing selected: no hole
        rect, mask = self._selection_window()
        if rect is None:
            return None
        label = "Content-Aware Fill" if method == "content_aware" else "Smooth Fill"
        self.prepare_paint_target(label)
        cell = self.doc.cell(self.active_layer)
        hole = self.selection.mask >= 1
        # A one-shot command can afford more iterations than a brush release.
        kw = {"quality": 2.0} if method == "content_aware" else {}
        filled = inpaint.fill_hole(cell.plane("rgba"), hole, method=method, **kw)
        delta = PixelDelta.capture(self.doc, self.active_layer.id, self.doc.frame.id,
                                   rect, label)
        cell.lerp_masked(rect, filled[rect.slice()], mask)
        if delta is not None:
            self.history.push(delta, label, frame_id=self.doc.frame.id)
        self.settle_paint_target()
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def paste(self, clip=None, at=None, new_layer=False):
        """Put a clip on the active layer (or a new one) and select it.

        Afterwards the pasted region is the selection and the tool is Move
        Selected Pixels, so the next drag positions it -- which is what every
        editor's users expect a paste to do, and what makes "paste, then
        move it where I meant" one gesture rather than three.
        """
        from ..engine import clipboard
        from ..engine.commands import PixelDelta
        clip = clip or self.clip
        if clip is None or self.doc is None:
            return None
        if self.tool is not None and self.tool.active:
            self.cancel_stroke()

        self.history.begin_group()
        if new_layer or self.active_layer is None or self.active_layer.is_group:
            planes = ("index", "rgba") if (clip.index is not None and self.doc.palette is not None
                                           and clip.palette is not None
                                           and np.array_equal(self.doc.palette.entries,
                                                              clip.palette.entries)) else None
            layer = self.add_layer("Pasted", planes=planes,
                                   authoritative=("index",) if planes else None)
        else:
            layer = self.active_layer

        if at is None:
            origin = clip.origin
            fits = origin.clipped_to(self.doc.width, self.doc.height)
            at = (origin.x, origin.y) if fits is not None and fits.w == clip.width                 and fits.h == clip.height else (0, 0)

        cell = self.doc.cell(layer)
        target = Rect(int(at[0]), int(at[1]), clip.width, clip.height)
        landed_guess = target.clipped_to(self.doc.width, self.doc.height)
        delta = None
        if landed_guess is not None:
            delta = PixelDelta.capture(self.doc, layer.id, self.doc.frame.id,
                                       landed_guess, "Paste")
        landed = clipboard.paste(self.doc, layer, self.doc.frame, clip, at)
        if delta is not None and landed is not None:
            self.history.push(delta, "Paste", frame_id=self.doc.frame.id)
        self.history.end_group("Paste")

        if landed is not None:
            self.selection.select_rect((landed.x, landed.y, landed.x1, landed.y1),
                                       antialias=False)
            self.emit("selection.changed")
            self.invalidate(landed)
            if "move_pixels" in self.tools:
                self.set_tool("move_pixels")
        self.dirty_since_save = True
        self.emit("history.changed")
        return landed

    def paste_new_image(self, clip=None):
        clip = clip or self.clip
        if clip is None:
            return None
        indexed = clip.index is not None and clip.palette is not None
        doc = Document(clip.width, clip.height,
                       palette=clip.palette if indexed else None,
                       settings=self.settings)
        if indexed:
            layer = doc.add_layer("Pasted", planes=("index", "rgba"),
                                  authoritative=("index",))
            doc.cell(layer).plane("index")[...] = clip.index
            doc.cell(layer).content_bbox = doc.bounds
            doc.cell(layer).refresh_derived()
        else:
            layer = doc.add_layer("Pasted")
            doc.cell(layer).plane("rgba")[...] = clip.rgba
            doc.cell(layer).content_bbox = doc.bounds
        self._adopt(doc, path=None)
        return doc

    def _after_structure_change(self):
        """Anything that changes the stack invalidates the composite cache."""
        self.compositor.invalidate()
        self.invalidate()
        self.dirty_since_save = True
        self.emit("layers.changed")

    # ---- frames ----------------------------------------------------------

    def set_current_frame(self, index):
        self.doc.set_current_frame(index)
        self.compositor.invalidate()
        self.invalidate()
        self.emit("frame.changed", index=self.doc.current)
        return self.doc.current

    def add_frame(self, copy_current=False):
        from ..engine.commands import FrameDelta
        frame = self.doc.add_frame(index=self.doc.current + 1,
                                   copy_from=self.doc.frame if copy_current else None)
        self.history.push(FrameDelta.insertion(self.doc, frame, "Add frame"), "Add frame")
        self.dirty_since_save = True
        self.emit("frames.changed")
        return frame

    def remove_frame(self, frame=None):
        from ..engine.commands import FrameDelta
        target = frame or self.doc.frame
        if len(self.doc.frames) <= 1:
            return False
        cmd = FrameDelta.removal(self.doc, target, "Delete frame")
        if not self.doc.remove_frame(target):
            return False
        self.history.push(cmd, "Delete frame")
        self.compositor.invalidate()
        self.invalidate()
        self.dirty_since_save = True
        self.emit("frames.changed")
        self.emit("frame.changed", index=self.doc.current)
        return True

    # ---- palette ---------------------------------------------------------

    def set_palette_entry(self, index, rgba):
        from ..engine.commands import PaletteDelta
        if self.doc.palette is None:
            return None
        cmd = PaletteDelta(index, self.doc.palette.rgba(index))
        touched = self.doc.set_palette_entry(index, rgba)
        self.history.push(cmd, "Change palette colour")
        for _key, rect in touched:
            self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("palette.changed", index=index)
        return touched

    def set_primary(self, rgba, index=None):
        if index is None and getattr(self, "palette_lock", False):
            rgba = self._lock_colour(tuple(rgba))
        self.primary = tuple(rgba)
        self.primary_index = index
        tool = self.tool
        if tool is not None and tool.active and hasattr(tool, "set_colour") \
                and getattr(self, "_ctx", None) is not None:
            # Picking a colour while editing text recolours the text.
            rect = tool.set_colour(self._ctx, self.primary, index)
            if rect is not None:
                self.invalidate(rect)
        self.emit("colour.changed", which="primary", rgba=self.primary, index=index)

    def set_secondary(self, rgba, index=None):
        if index is None and getattr(self, "palette_lock", False):
            rgba = self._lock_colour(tuple(rgba))
        self.secondary = tuple(rgba)
        self.secondary_index = index
        self.emit("colour.changed", which="secondary", rgba=self.secondary, index=index)

    # ---- tools -----------------------------------------------------------

    def tool_option_values(self, name):
        """What a tool's options are right now: INI, then the user's choices.

        Kept per tool and remembered between runs, because a tool switch
        builds a fresh instance -- and losing your brush size every time you
        pick the eraser is the kind of thing that makes an editor feel broken.
        """
        values = self.tools.defaults(name)
        remembered = self.session.tool_options(name) if self.session else {}
        for opt in self.tools.spec(name):
            if opt.name in remembered:
                values[opt.name] = opt.coerce(remembered[opt.name])
        values.update(self._tool_overrides.get(name, {}))
        return values

    def set_tool_option(self, key, value, name=None):
        """Change one option of the active (or a named) tool. Remembered."""
        name = name or self.tool_name
        spec = {o.name: o for o in self.tools.spec(name)}
        if key in spec and not spec[key].stores:
            return None                 # a read-out or a button, not a value
        old = None
        if key in spec:
            value = spec[key].coerce(value)
            old = self._option_now(name, key)
        self._tool_overrides.setdefault(name, {})[key] = value
        if self.session is not None:
            self.session.remember_tool_option(name, key, value)
        if name == self.tool_name and self.tool is not None:
            self.tool.set_option(key, value)
            # Mid-edit tools (a text layer being typed) redraw for the change.
            if self.tool.active and hasattr(self.tool, "options_changed") \
                    and getattr(self, "_ctx", None) is not None:
                rect = self.tool.options_changed(self._ctx)
                if rect is not None:
                    self.invalidate(rect)
        self.emit("tool.options", name=name, key=key, value=value)
        # A chained pair (a cell's width and height): the partner scales by
        # the same ratio while the chain is on. Its own call remembers it
        # and updates the bar like any other change.
        linked = spec[key].linked if key in spec else None
        if linked and old and value != old and not getattr(self, "_linking", False):
            partner, toggle = linked
            theirs = self._option_now(name, partner)
            if self._option_now(name, toggle) and partner in spec \
                    and isinstance(theirs, (int, float)) and not isinstance(theirs, bool):
                scaled = spec[partner].coerce(theirs * float(value) / float(old))
                if scaled != theirs:
                    # Once: the partner's own change must not scale this back.
                    self._linking = True
                    try:
                        self.set_tool_option(partner, scaled, name)
                    finally:
                        self._linking = False
        if name == self.tool_name:
            self._tool_state()
        return value

    def _option_now(self, name, key):
        """An option's value as the tool in hand has it -- set_tool's keyword
        options included -- else as remembered."""
        if name == self.tool_name and self.tool is not None and key in self.tool.options:
            return self.tool.option(key)
        return self.tool_option_values(name).get(key)

    def _tool_state(self):
        """Tell the options bar a live tool changed: its read-outs and its
        buttons follow. Only for tools that declare either, so a brush
        stroke does not pay for an event per mouse move."""
        if getattr(self, "_tool_live", False):
            self.emit("tool.state")

    def tool_action(self, name):
        """An options-bar button: Apply finishes the tool's pending work,
        Cancel abandons it -- the same as Enter and Escape on the canvas."""
        if self.tool is None or not self.tool.active:
            return None
        if name == "apply":
            result = self.finish_tool()
        elif name == "cancel":
            result = self.cancel_stroke()
        else:
            return None
        self._tool_state()
        return result

    def nudge_tool(self, dx, dy):
        """Arrow keys while a tool holds something live (Grid Draw's grid):
        move it by whole pixels. False when the tool has nothing to nudge."""
        tool = self.tool
        if tool is None or not tool.active or not hasattr(tool, "nudge") \
                or getattr(self, "_ctx", None) is None:
            return False
        rect = tool.nudge(self._ctx, dx, dy)
        if rect is None:
            return False
        self.invalidate(rect)
        self.dirty_since_save = True
        self._tool_state()
        return True

    def set_tool(self, name, **options):
        values = self.tool_option_values(name) if name in self.tools else {}
        values.update(options)
        tool = self.tools.create(name, **values)
        if tool is None:
            return None
        if self.tool is not None and self.tool.active:
            # A pending transform, crop or text box is WORK: switching tools
            # applies it, the way Photoshop and Paint.NET do, instead of
            # silently discarding it.
            if getattr(self.tool, "commit_on_switch", False) and hasattr(self.tool, "finish"):
                self.finish_tool()
            else:
                self.tool.cancel(self._context())
        self._settle_target()
        self.tool = tool
        self.tool_name = name
        self._tool_live = any(o.kind in (tool_options.INFO, tool_options.ACTION)
                              for o in self.tools.spec(name))
        self.emit("tool.changed", name=name, tool=tool)
        return tool

    @property
    def paint_target(self):
        """What the tools write to: the active layer, or its mask."""
        layer = self.active_layer
        if self.editing_mask and layer is not None and getattr(layer, "mask", None) is not None:
            return layer.mask
        return layer

    def _context(self):
        ctx = ToolContext(self.doc, self.paint_target, self.doc.frame,
                          self.selection, self.primary, self.secondary,
                          self.settings, self.history)
        ctx.primary_index = self.primary_index
        ctx.secondary_index = self.secondary_index
        ctx.clip = self.clip
        ctx.history_source = self.history_source
        ctx.pick_radius = self.pick_radius
        ctx.composite = self.merged
        ctx.grid = tuple(self.grid[:2])
        return ctx

    def merged(self):
        """The merged image as displayed, brought up to date."""
        self.flush()
        return self.display

    # ---- snapping -------------------------------------------------------------

    def snap_point(self, x, y):
        """(x, y) snapped to guides / grid / canvas edges, as switched on."""
        from ..engine import annotations
        guides = self.doc.guides if self.snap_guides else ()
        grid = self.grid if self.snap_grid else None
        bounds = (self.doc.width, self.doc.height) if self.snap_bounds else None
        if not guides and grid is None and bounds is None:
            return x, y
        # Twice the pick radius: a few screen pixels, whatever the zoom.
        sx, sy, _a, _b = annotations.snap(x, y, guides, grid, bounds,
                                          tolerance=2.0 * self.pick_radius)
        return sx, sy

    def _snapped(self, x, y):
        tool = self.tool
        if tool is None or not getattr(tool, "snaps", True) or tool.affects != "pixels":
            return x, y
        return self.snap_point(x, y)

    def tick_stroke(self):
        """A pointer-at-rest tick, for tools that keep working (airbrush)."""
        if self.tool is None or not self.tool.active or not hasattr(self.tool, "tick"):
            return None
        return self.tool.tick(self._ctx)

    # ---- history brush source --------------------------------------------

    # Snapshotting at open costs memory proportional to the document, so it
    # is skipped above this many pixels (layers x canvas, current frame).
    HISTORY_SOURCE_AUTO_LIMIT = 64 * 1000 * 1000

    def set_history_source(self, auto=False):
        """Capture the current frame's layers for the History Brush.

        Compressed, like the history itself. At open this happens
        automatically for documents of sane size, so the history brush works
        out of the box -- painting back to "as opened" is what it is for.
        """
        import zlib
        doc = self.doc
        if doc is None:
            return False
        if auto and doc.width * doc.height * max(1, len(doc.layers())) > self.HISTORY_SOURCE_AUTO_LIMIT:
            self._history_src = {}
            return False
        snap = {}
        frame = doc.frame
        for layer in doc.layers():
            cell = doc.cells.get((layer.id, frame.id))
            if cell is None:
                continue
            rgba = cell.plane("rgba")
            snap[(layer.id, frame.id)] = (zlib.compress(rgba.tobytes(), 1), rgba.shape)
        self._history_src = snap
        self.emit("history.source")
        return True

    def history_source(self, layer_id, frame_id):
        import zlib
        entry = getattr(self, "_history_src", {}).get((layer_id, frame_id))
        if entry is None:
            return None
        blob, shape = entry
        return np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(shape)

    def text_layer_at(self, x, y):
        """The topmost visible text layer whose text is under (x, y)."""
        from ..engine import textlayer
        pad = max(4.0, 2.0 * self.pick_radius)
        for layer in reversed(self.doc.layers()):
            if getattr(layer, "kind", "raster") == "text" and layer.effectively_visible() \
                    and textlayer.contains(layer.params, x, y, pad):
                return layer
        return None

    def _prepare_text_layer(self, x, y):
        """Text tool press: edit the text layer clicked, or start a new one
        above the active layer. True when a new one was made."""
        from ..engine.layer import TEXT
        hit = self.text_layer_at(x, y)
        if hit is not None:
            if hit is not self.active_layer:
                self.set_active_layer(hit)
            return False
        active = self.active_layer
        parent, index = None, None
        if active is not None and active.parent is not None:
            parent = active.parent if active.parent is not self.doc.root else None
            index = active.parent.index_of(active) + 1
        # Made outside history: committing the text records the layer and
        # its text as ONE undo step, and an empty click leaves no trace.
        self._text_prev = active
        layer = self.doc.add_layer("Text", parent=parent, index=index)
        layer.kind = TEXT
        layer.params = {}
        self.set_active_layer(layer)
        self.compositor.invalidate()
        self.emit("layers.changed")
        return True

    def _repair_active(self):
        """A tool may remove the layer it was working on (an empty new text
        layer, cancelled or committed blank): go back to the one before."""
        if self.active_layer is None or self.doc.layer(self.active_layer.id) is not None:
            return False
        prev = getattr(self, "_text_prev", None)
        if prev is not None and self.doc.layer(prev.id) is not None:
            self.set_active_layer(prev)
        else:
            leaves = self.doc.layers()
            self.set_active_layer(leaves[-1] if leaves else None)
        self.compositor.invalidate()
        self.invalidate()
        self.emit("layers.changed")
        return True

    def _prepare_text_target(self, x, y):
        """Text tool press, painting mode: where the text will go.

        Text under the pointer on a text layer is edited as text. Otherwise
        the text is painted INTO the active layer: a text layer is
        rasterized for it, as for any paint tool, and a layer with no pixels
        of its own -- a group, an adjustment, a fill, a shape or a smart
        object -- gets a new pixel layer above it, the one case that makes a
        layer. That layer and the text on it undo as one step."""
        from ..engine.commands import StructureDelta
        if self.editing_mask:
            return
        hit = self.text_layer_at(x, y)
        if hit is not None:
            if hit is not self.active_layer:
                self.set_active_layer(hit)
            return
        active = self.active_layer
        kind = getattr(active, "kind", "raster")
        if active is None or (kind == "raster" and not active.is_group):
            return
        if kind == "text":
            self.prepare_paint_target("Text")
            return
        parent, index = None, None
        if active.parent is not None:
            parent = active.parent if active.parent is not self.doc.root else None
            index = active.parent.index_of(active) + 1
        self._text_prev = active
        layer = self.doc.add_layer("Text", parent=parent, index=index)
        self._target_prefix = ([StructureDelta.insertion(self.doc, layer, "Text")],
                               self.history.checkpoint())
        self.set_active_layer(layer)
        self.compositor.invalidate()
        self.emit("layers.changed")
        what = "a group" if active.is_group else {
            "adjustment": "an adjustment layer", "fill": "a fill layer",
            "shape": "a shape layer", "smart": "a smart object"}.get(kind, "not a pixel layer")
        self.show_status("%s is %s, with no pixels to paint text into: the text goes on a "
                    "new layer above it." % (active.name, what))

    # ---- painting on a text layer -------------------------------------------
    # A text layer holds no pixels of its own, so a brush on one painted a
    # cell the compositor never shows: the stroke went nowhere and the user
    # could not draw. Now the first edit rasterizes the text in place (its
    # styles, mask and opacity stay) and the rasterizing undoes together with
    # that edit, as ONE step. Escape, or an edit that records nothing, puts
    # the text layer back exactly. The same pending prefix carries the pixel
    # layer the Text tool makes above a group, so that undoes with its text.

    def _rasterize_text(self, layer, label):
        """Turn a text layer into pixels, outside history. The commands
        that undo it, already applied."""
        from ..engine import textlayer
        from ..engine.commands import CellSnapshot, PixelDelta, PropertyDelta
        bounds = self.doc.bounds
        rgba = textlayer.pixels(layer.params, bounds)
        undo = []
        for frame in self.doc.frames:
            if (layer.id, frame.id) in self.doc.cells:
                undo.append(PixelDelta.capture(self.doc, layer.id, frame.id, bounds, label))
            else:
                undo.append(CellSnapshot.capture(self.doc, layer.id, frame.id, label))
            cell = self.doc.cell(layer, frame)
            cell.plane("rgba")[...] = rgba
            cell._touched(bounds)
        for attr, raster in (("kind", "raster"), ("params", {})):
            undo.append(PropertyDelta(layer.id, attr, getattr(layer, attr), label))
            setattr(layer, attr, raster)
        return undo

    def prepare_paint_target(self, label="Rasterize", message=None):
        """About to paint on (or filter) a text layer: rasterize it in place,
        pending until settle_paint_target(). True when it did."""
        target = self.paint_target
        if target is None or getattr(target, "is_mask", False) \
                or getattr(target, "kind", "raster") != "text" \
                or getattr(self, "_target_prefix", None) is not None:
            return False
        since = self.history.checkpoint()
        self._target_prefix = (self._rasterize_text(target, label), since)
        self.compositor.invalidate()
        self.invalidate()
        self.emit("layers.changed")
        self.show_status(message or "Text layer rasterized to paint on it")
        return True

    def settle_paint_target(self, done=True):
        """Fold a pending rasterize into whatever has been pushed since, so
        both undo as one step -- or, once the edit is over (`done`) with
        nothing pushed, undo it and leave the text layer as it was."""
        pending = getattr(self, "_target_prefix", None)
        if pending is None:
            return False
        undo, since = pending
        if self.history.fold(since, before=undo) is not None:
            self._target_prefix = None
            return True
        if not done:
            return False
        self._target_prefix = None
        from ..engine.commands import CompoundCommand
        CompoundCommand(undo).undo(self.doc)
        self._repair_active()
        self.compositor.invalidate()
        self.invalidate()
        self.emit("layers.changed")
        return True

    def _settle_target(self):
        tool = self.tool
        return self.settle_paint_target(done=tool is None or not tool.active)

    def _paints_target(self, tool):
        """Whether a press with this tool writes the paint target's pixels."""
        return (tool.wants_stroke and tool.affects == "pixels"
                and getattr(tool, "name", "") != "text"
                and tool.option("mode", "pixels") not in ("shape", "path"))

    def begin_stroke(self, x, y, pressure=1.0, modifiers=0, button=1):
        if self.tool is None or self.active_layer is None:
            return None
        self._settle_target()
        x, y = self._snapped(x, y)
        # A tool that is collecting clicks (polygonal lasso, scissors) keeps
        # its context and its "before" snapshot across presses.
        continuing = self.tool.active and getattr(self.tool, "multi_click", False)
        # Photoshop's Move tool with auto-select: the press first makes the
        # topmost layer with paint under the pointer the active one.
        if not continuing and getattr(self.tool, "picks_layer", False) \
                and self.tool.option("auto_select", True):
            picked = self.layer_at(x, y)
            if picked is not None and picked is not self.active_layer:
                self.set_active_layer(picked)
        if getattr(self.tool, "changes_selection", False) and not continuing:
            self._sel_before = (None if self.selection.mask is None
                                else self.selection.mask.copy())
        if continuing and getattr(self, "_ctx", None) is not None:
            self._ctx.pick_radius = self.pick_radius
            rect = self.tool.begin(self._ctx, ToolEvent(x, y, pressure, modifiers, button))
            # A press away from Grid Draw's grid commits it: a pending
            # rasterize folds into THAT step, not the next grid's.
            self._settle_target()
            self._take_request()
            self._tool_state()
            return rect
        text_new = False
        if (getattr(self.tool, "name", "") == "text" and not self.tool.active
                and not getattr(self.tool, "changes_selection", False)):
            if self.tool.option("layer", False):
                text_new = self._prepare_text_layer(x, y)
            else:
                self._prepare_text_target(x, y)
        elif self._paints_target(self.tool):
            self.prepare_paint_target(self.tools.label(self.tool_name) if self.tool_name
                                      else "Paint")
        self._ctx = self._context()
        self._ctx.text_layer_new = text_new
        if self.tool.wants_stroke:
            self.compositor.build_cache(self.active_layer)
        rect = self.tool.begin(self._ctx, ToolEvent(x, y, pressure, modifiers, button))
        self._settle_target()
        self._sync_from_context()
        self.dirty_since_save = True
        self._tool_state()
        return rect

    def motion_stroke(self, x, y, pressure=1.0, modifiers=0, button=1):
        if self.tool is None or not self.tool.active:
            return None
        x, y = self._snapped(x, y)
        rect = self.tool.motion(self._ctx, ToolEvent(x, y, pressure, modifiers, button))
        self._sync_from_context()
        self._tool_state()
        return rect

    def end_stroke(self, x, y, pressure=1.0, modifiers=0, button=1):
        if self.tool is None:
            return None
        x, y = self._snapped(x, y)
        # A tool that changes pixels AND the selection in one gesture (the
        # Patch tool's Destination mode, Content-Aware Move) must undo as one
        # step: otherwise the first Ctrl+Z only moves the marching ants back,
        # which reads as "undo did not undo what I just did".
        grouping = hasattr(self, "_sel_before")
        if grouping:
            self.history.begin_group()
        try:
            result = self.tool.end(self._ctx, ToolEvent(x, y, pressure, modifiers, button))
            if getattr(self, "palette_lock", False) and hasattr(result, "rect"):
                self._snap_stroke(result.rect)     # Palette bar: Lock to palette
            self._sync_from_context()
            if not self.tool.active:
                self._record_selection_change()
        finally:
            if grouping:
                self.history.end_group(self.tools.label(self.tool_name)
                                       if self.tool_name else "Selection")
        self._settle_target()
        if getattr(self.tool, "shows_paths", False):
            # Path tools edit the document's paths directly; the Paths dock
            # and the canvas outline follow from this.
            self.emit("paths.changed")
        if getattr(self.tool, "measurement", None) is not None:
            self.last_measure = self.tool.line
        self._take_request()
        self.emit("marks.changed")
        self.emit("history.changed")
        self._tool_state()
        return result

    def _take_request(self):
        """A tool that needs the window (the Note tool wants a text box) or
        the controller (Grid Draw made a layer to select) says so through
        `request`; it is handed on once and cleared."""
        req = getattr(self.tool, "request", None)
        if req is not None:
            self.tool.request = None
            if not self._handle_tool_request(req):
                self.emit("tool.request", request=req)

    def _handle_tool_request(self, req):
        """Requests the controller can carry out itself (no dialog needed),
        so the tools that make them stay headlessly testable."""
        kind, arg = req
        if kind == "add_region":
            adopt = self.doc.layer(arg.pop("adopt")) if arg.get("adopt") else None
            arg.pop("adopt", None)
            self.add_region(adopt=adopt, **arg)
            return True
        if kind == "move_region":
            group = self.doc.layer(arg[0])
            if group is not None:
                self.move_region(group, arg[1], arg[2])
            return True
        if kind == "add_shape":
            from ..engine import shapelayer
            path = shapelayer.path_of({"path": arg["path"]})
            if arg.get("mode") == "path":
                self.add_work_path(path)
            else:
                style = arg.get("style", "both")
                if arg.get("line"):
                    fill, stroke = None, tuple(self.primary)
                elif style == "fill":
                    fill, stroke = tuple(self.primary), None
                elif style == "outline":
                    fill, stroke = None, tuple(self.primary)
                else:
                    fill, stroke = tuple(self.secondary), tuple(self.primary)
                self.add_shape_layer(path, fill, stroke, arg.get("stroke_width", 2.0))
            return True
        if kind == "select_layer":
            node = self.doc.layer(arg)
            if node is not None:
                self.set_active_layer(node)
                self._after_structure_change()
            return True
        return False

    def _record_selection_change(self, label=None):
        """Push the selection as it was before the tool, if the tool changed it."""
        if not hasattr(self, "_sel_before"):
            return False
        before = self._sel_before
        del self._sel_before
        after = self.selection.mask
        same = (before is None and after is None) or (
            before is not None and after is not None and np.array_equal(before, after))
        if same:
            return False
        from ..engine.commands import SelectionDelta
        name = label or (self.tools.label(self.tool_name) if self.tool_name else "Selection")
        self.history.push(SelectionDelta(self.selection, before, name), name)
        self.emit("selection.changed")
        return True

    def hover_tool(self, x, y):
        """Pointer moved with no button down while a tool is mid-task."""
        tool = self.tool
        if tool is None or not tool.active or not hasattr(tool, "hover"):
            return False
        return bool(tool.hover(self._ctx, ToolEvent(x, y)))

    def finish_tool(self):
        """Double-click / Enter: complete a multi-click tool."""
        tool = self.tool
        if tool is None or not tool.active or not hasattr(tool, "finish"):
            return None
        result = tool.finish(self._ctx)
        self._settle_target()
        if self._repair_active():
            self.emit("history.changed")
        if getattr(tool, "name", "") == "text":
            self.compositor.invalidate()
            self.emit("layers.changed")
        if getattr(tool, "shows_paths", False):
            self.emit("paths.changed")
        # The tool decides whether it is done: Enter on an open cage CLOSES
        # it and the tool stays active for dragging, so forcing it inactive
        # here broke that.
        self._sync_from_context()
        self._record_selection_change()
        # Some tools finish by asking for a whole-document change they cannot
        # make themselves: a crop resizes the canvas, which only the
        # controller (display buffer, selection, history) can do.
        if isinstance(result, dict):
            if "crop" in result:
                rect = result["crop"]
                from ..engine import transform
                if rect.x < 0 or rect.y < 0 or rect.x1 > self.doc.width or rect.y1 > self.doc.height:
                    # Dragged past the edge: the canvas grows (Photoshop), the new
                    # area transparent or filled from the picture.
                    self.reframe_canvas(rect.w, rect.h, -rect.x, -rect.y,
                                        "content_aware" if result.get("fill") == "content_aware"
                                        else None)
                else:
                    self._geometry("Crop", lambda: transform.crop(self.doc, rect))
            elif "perspective_crop" in result:
                quad = result["perspective_crop"]
                from ..engine import transform
                self._geometry("Perspective Crop",
                               lambda: transform.perspective_crop(self.doc, quad))
        else:
            self.invalidate()
        self._take_request()
        self.emit("history.changed")
        self._tool_state()
        return result

    def cancel_stroke(self):
        if self.tool is None or not self.tool.active:
            return None
        rect = self.tool.cancel(self._ctx)
        if self._settle_target():
            rect = self.doc.bounds
        self._repair_active()
        if hasattr(self, "_sel_before"):
            del self._sel_before
        if rect is not None:
            self.invalidate(rect if isinstance(rect, Rect) else self.doc.bounds)
        self._tool_state()
        return rect

    def _sync_from_context(self):
        """Tools may pick colours; carry that back out."""
        ctx = getattr(self, "_ctx", None)
        if ctx is None:
            return
        if ctx.primary != self.primary or ctx.primary_index != self.primary_index:
            self.set_primary(ctx.primary, ctx.primary_index)
        if ctx.secondary != self.secondary or ctx.secondary_index != self.secondary_index:
            self.set_secondary(ctx.secondary, ctx.secondary_index)

    # ---- selection -------------------------------------------------------

    def _selection_op(self, label, fn):
        """Run a selection change as one undo entry. False if nothing changed."""
        self._sel_before = None if self.selection.mask is None else self.selection.mask.copy()
        fn(self.selection)
        self.selection._bbox = None
        if self.selection.mask is not None and self.selection.mask.min() == 255:
            self.selection.mask = None
        changed = self._record_selection_change(label)
        self.emit("history.changed")
        return changed

    # ---- vector paths -----------------------------------------------------

    def _path_change(self, label, fn):
        """Run a change to the document's paths as one undo entry."""
        from ..engine.commands import PathDelta
        before = PathDelta.capture(self.doc, label)
        result = fn()
        if not before.same_as(self.doc):
            self.history.push(before, label)
            self.dirty_since_save = True
        self.emit("paths.changed")
        self.emit("history.changed")
        self.invalidate()
        return result

    def path_names(self):
        return [p.name for p in self.doc.paths]

    def set_active_path(self, index):
        """Make a path the one the path tools edit (None: no active path)."""
        if index is not None and not (0 <= index < len(self.doc.paths)):
            index = None
        if index == self.doc.active_path:
            return False
        # Choosing a path is not an edit and is not undoable, as in the
        # Paths panel; it only changes what the tools act on.
        self.doc.active_path = index
        self.emit("paths.changed")
        self.invalidate()
        return True

    def new_path(self, name=None):
        from ..engine.paths import Path
        from ..engine.tools.pathtools import _new_name

        def run():
            self.doc.paths.append(Path(name or _new_name(self.doc)))
            self.doc.active_path = len(self.doc.paths) - 1
            return self.doc.active_path
        return self._path_change("New Path", run)

    def delete_path(self, index=None):
        index = self.doc.active_path if index is None else index
        if index is None or not (0 <= index < len(self.doc.paths)):
            return False

        def run():
            del self.doc.paths[index]
            if not self.doc.paths:
                self.doc.active_path = None
            else:
                self.doc.active_path = min(index, len(self.doc.paths) - 1)
            return True
        return self._path_change("Delete Path", run)

    def duplicate_path(self, index=None):
        index = self.doc.active_path if index is None else index
        if index is None or not (0 <= index < len(self.doc.paths)):
            return None

        def run():
            dup = self.doc.paths[index].copy()
            dup.name = dup.name + " copy"
            self.doc.paths.insert(index + 1, dup)
            self.doc.active_path = index + 1
            return index + 1
        return self._path_change("Duplicate Path", run)

    def rename_path(self, index, name):
        if not (0 <= index < len(self.doc.paths)) or not str(name).strip():
            return False

        def run():
            self.doc.paths[index].name = str(name).strip()
            return True
        return self._path_change("Rename Path", run)

    def path_to_selection(self, mode=None, index=None):
        """Select > From Path: the path's interior becomes the selection."""
        from ..engine import paths as P
        from ..engine.selection import REPLACE
        index = self.doc.active_path if index is None else index
        if index is None or not (0 <= index < len(self.doc.paths)):
            return False
        vpath = self.doc.paths[index]
        if vpath.is_empty:
            return False
        mask = P.fill_mask(vpath, self.doc.width, self.doc.height, antialias=True)
        return self._selection_op("Path to Selection",
                                  lambda sel: sel.combine(mask, mode or REPLACE))

    def selection_to_path(self, smooth=False):
        """Select > To Path: the selection's outline becomes a new path."""
        from ..engine import paths as P
        mask = self.selection.mask
        if mask is None or not mask.any():
            return None
        traced = P.from_mask(mask, smooth=smooth)
        if traced.is_empty:
            return None

        def run():
            from ..engine.tools.pathtools import _new_name
            traced.name = _new_name(self.doc) if self.doc.paths else "Selection"
            self.doc.paths.append(traced)
            self.doc.active_path = len(self.doc.paths) - 1
            return self.doc.active_path
        return self._path_change("Selection to Path", run)

    def _paint_coverage(self, label, cov, colour):
        from ..engine.commands import PixelDelta
        from ..engine.geometry import Rect
        if self.active_layer is None or self.active_layer.is_group:
            return None
        ys, xs = np.nonzero(cov)
        if ys.size == 0:
            return None
        rect = Rect.from_bounds(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        window = self.selection.combine_mask(cov[rect.slice()], rect)
        cell = self.doc.cell(self.active_layer)
        delta = PixelDelta.capture(self.doc, self.active_layer.id, self.doc.frame.id, rect, label)
        block = np.broadcast_to(np.array(colour, dtype=np.uint8), (rect.h, rect.w, 4))
        cell.apply_masked(rect, block, window)
        if delta is not None:
            self.history.push(delta, label, frame_id=self.doc.frame.id)
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def fill_path(self, colour=None, index=None, antialias=True):
        """Edit > Fill Path: paint the path's interior on the active layer."""
        from ..engine import paths as P
        index = self.doc.active_path if index is None else index
        if index is None or not (0 <= index < len(self.doc.paths)):
            return None
        cov = P.fill_mask(self.doc.paths[index], self.doc.width, self.doc.height, antialias)
        return self._paint_coverage("Fill Path", cov, colour or self.primary)

    def stroke_path(self, width=2.0, colour=None, index=None, antialias=True):
        """Edit > Stroke Path: paint along the path's outline."""
        from ..engine import paths as P
        index = self.doc.active_path if index is None else index
        if index is None or not (0 <= index < len(self.doc.paths)):
            return None
        cov = P.stroke_mask(self.doc.paths[index], self.doc.width, self.doc.height,
                            float(width), antialias)
        return self._paint_coverage("Stroke Path", cov, colour or self.primary)

    # ---- guides and marks -----------------------------------------------------

    def _marks_change(self, label, fn, attrs=None):
        from ..engine.commands import MARKS, MarksDelta
        before = MarksDelta(self.doc, label, attrs or MARKS)
        result = fn()
        if not before.same_as(self.doc):
            self.history.push(before, label)
            self.dirty_since_save = True
        self.emit("marks.changed")
        self.emit("history.changed")
        return result

    def add_guide(self, orientation, position):
        """A guide across the canvas: 'h' at a y, or 'v' at an x."""
        orientation = "h" if str(orientation).lower().startswith("h") else "v"
        pos = float(position)

        def run():
            self.doc.guides = list(self.doc.guides) + [(orientation, pos)]
            return len(self.doc.guides) - 1
        return self._marks_change("New Guide", run, ("guides",))

    def move_guide(self, index, position):
        if not (0 <= index < len(self.doc.guides)) or getattr(self, "guides_locked", False):
            return False
        limit = self.doc.height if self.doc.guides[index][0] == "h" else self.doc.width
        if position < 0 or position > limit:
            return self.remove_guide(index)     # dragged off the canvas

        def run():
            g = list(self.doc.guides)
            g[index] = (g[index][0], float(position))
            self.doc.guides = g
            return True
        return self._marks_change("Move Guide", run, ("guides",))

    def remove_guide(self, index):
        if not (0 <= index < len(self.doc.guides)) or getattr(self, "guides_locked", False):
            return False

        def run():
            self.doc.guides = self.doc.guides[:index] + self.doc.guides[index + 1:]
            return True
        return self._marks_change("Remove Guide", run, ("guides",))

    def new_guide_layout(self, columns=0, rows=0, gutter=0, margin=0, clear=True):
        """View > New Guide Layout: guides for N columns and M rows with a
        gutter between them, inside a margin. One undo step."""
        w, h = float(self.doc.width), float(self.doc.height)

        def edges(total, n, gap, m):
            out = []
            if n <= 0:
                return out
            inner = total - 2 * m
            cell = (inner - gap * (n - 1)) / float(n)
            if cell <= 0:
                return out
            x = float(m)
            for i in range(n):
                out.append(x)
                out.append(x + cell)
                x += cell + gap
            return sorted(set(round(v, 3) for v in out))

        def run():
            guides = [] if clear else list(self.doc.guides)
            guides += [("v", x) for x in edges(w, int(columns), float(gutter), float(margin))]
            guides += [("h", y) for y in edges(h, int(rows), float(gutter), float(margin))]
            self.doc.guides = guides
            return len(guides)
        return self._marks_change("New Guide Layout", run, ("guides",))

    def set_guides_locked(self, locked):
        self.guides_locked = bool(locked)
        return self.guides_locked

    # ---- History snapshots --------------------------------------------------------

    def new_snapshot(self, name=None):
        """History > New Snapshot: the document as it is now, kept for the
        session, to come back to whatever happens in between."""
        from ..engine.commands import copy_document
        name = name or "Snapshot %d" % (len(self.snapshots) + 1)
        self.snapshots.append((name, copy_document(self.doc)))
        self.emit("history.changed")
        return name

    def restore_snapshot(self, index):
        """Go back to a snapshot -- as a new, undoable history step."""
        from ..engine.commands import SnapshotDelta
        if not (0 <= index < len(self.snapshots)):
            return False
        name, state = self.snapshots[index]
        if self.tool is not None and self.tool.active:
            self.tool.cancel(self._context())
        active_id = getattr(self.active_layer, "id", None)
        before = SnapshotDelta(self.doc, "Snapshot: %s" % name)
        SnapshotDelta.restore(self.doc, state)
        self.history.push(before, "Snapshot: %s" % name)
        self._after_restore(active_id)
        return True

    def delete_snapshot(self, index):
        if 0 <= index < len(self.snapshots):
            del self.snapshots[index]
            self.emit("history.changed")
            return True
        return False

    def _after_restore(self, active_id):
        """The document's state was swapped wholesale (snapshot, or undoing
        one): re-find the active layer and rebuild what depends on the tree."""
        node = self.doc.layer(active_id) if active_id else None
        leaves = self.doc.layers()
        self.active_layer = node if node is not None else (leaves[-1] if leaves else None)
        self.compositor.invalidate()
        self._after_geometry_change()
        self._after_structure_change()

    def clear_guides(self):
        def run():
            self.doc.guides = []
            return True
        return self._marks_change("Clear Guides", run, ("guides",))

    def guide_at(self, x, y, radius=None):
        """Index of the guide within `radius` document pixels of a point."""
        r = 2.0 * self.pick_radius if radius is None else radius
        best, idx = r, None
        for i, (o, p) in enumerate(self.doc.guides):
            d = abs((y if o == "h" else x) - p)
            if d <= best:
                best, idx = d, i
        return idx

    def add_note(self, x, y, text):
        def run():
            self.doc.notes = list(self.doc.notes) + [(float(x), float(y), str(text))]
            return len(self.doc.notes) - 1
        return self._marks_change("Note", run, ("notes",))

    def set_note_text(self, index, text):
        if not (0 <= index < len(self.doc.notes)):
            return False

        def run():
            notes = list(self.doc.notes)
            x, y, _t = notes[index]
            notes[index] = (x, y, str(text))
            self.doc.notes = notes
            return True
        return self._marks_change("Edit Note", run, ("notes",))

    def clear_marks(self, attr):
        def run():
            setattr(self.doc, attr, [])
            return True
        return self._marks_change("Clear " + attr.capitalize(), run, (attr,))

    def slices_from_guides(self):
        from ..engine import annotations

        def run():
            self.doc.slices = annotations.slices_from_guides(
                self.doc.guides, self.doc.width, self.doc.height)
            return len(self.doc.slices)
        return self._marks_change("Slices From Guides", run, ("slices",))

    def export_slices(self, directory, fmt="png"):
        """File > Export Slices: each slice of the merged image to its own file."""
        from PIL import Image
        os.makedirs(directory, exist_ok=True)
        image = self.merged()
        out = []
        for name, (x, y, w, h) in self.doc.slices:
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(self.doc.width, x + w), min(self.doc.height, y + h)
            if x1 <= x0 or y1 <= y0:
                continue
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "slice"
            target = os.path.join(directory, "%s.%s" % (safe, fmt))
            save_image(Image.fromarray(np.ascontiguousarray(image[y0:y1, x0:x1])), target)
            out.append(target)
        return out

    # ---- artboards and frames ------------------------------------------------------

    def add_region(self, kind, rect, shape="rect", background=None, name=None, adopt=None):
        """A new artboard or frame (engine/regions.py) -- one undo step.

        An artboard goes on top of the stack with an empty layer inside, ready
        to paint. A frame goes above the active layer; with `adopt`, that
        layer moves into it and is cropped to the frame's shape (Photoshop:
        drawing a frame over an image layer)."""
        from ..engine import regions
        from ..engine.commands import StructureDelta
        x, y, w, h = (int(round(v)) for v in rect)
        if w < 1 or h < 1:
            return None
        if adopt is not None and (adopt.is_group or regions.frame_of(adopt) is not None):
            adopt = None
        parent, index = None, None
        if kind == regions.ARTBOARD:
            n = len(regions.groups(self.doc, regions.ARTBOARD)) + 1
            name = name or "Artboard %d" % n
            label = "New Artboard"
        else:
            name = name or "Frame"
            label = "New Frame"
            anchor = adopt or self.active_layer
            if anchor is not None and anchor.parent is not None:
                parent = anchor.parent
                index = parent.children.index(anchor) + 1
        self.history.begin_group()
        group = self.doc.add_group(name, parent=parent, index=index)
        group.region = regions.make(kind, (x, y, w, h), shape, background)
        self.history.push(StructureDelta.insertion(self.doc, group, label), label)
        active = group
        if adopt is not None:
            self.move_layer(adopt, group, 0)
            active = adopt
        elif kind == regions.ARTBOARD:
            active = self.add_layer(parent=group)
        self.history.end_group(label)
        self.set_active_layer(active)
        self._after_structure_change()
        return group

    def region_from_layer(self, kind, layer=None, shape="rect"):
        """Layer > Artboard from Layer / Convert to Frame: a region the size
        of the layer's content, with the layer moved inside."""
        from ..engine import regions
        target = layer or self.active_layer
        if target is None or target.is_group:
            return None
        if getattr(target, "kind", "raster") == "smart":
            img = self.compositor._smart_image(target)
            import numpy as _np
            ys, xs = _np.nonzero(img[..., 3])
            if not ys.size:
                return None
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1 - int(xs.min()),
                   int(ys.max()) + 1 - int(ys.min()))
        else:
            cell = self.doc.cells.get((target.id, self.doc.frame.id))
            b = None if cell is None else cell.tight_bbox()
            if b is None:
                return None
            box = (b.x, b.y, b.w, b.h)
        bg = (255, 255, 255, 255) if kind == regions.ARTBOARD else None
        return self.add_region(kind, box, shape, background=None if kind == regions.FRAME else bg,
                               adopt=target)

    def move_region(self, group, dx, dy):
        """Move an artboard or frame with everything in it. One undo step."""
        from ..engine import regions
        dx, dy = int(round(dx)), int(round(dy))
        if not getattr(group, "region", None) or (dx == 0 and dy == 0):
            return False
        label = "Move %s" % ("Artboard" if group.region["type"] == regions.ARTBOARD else "Frame")
        self.history.begin_group()
        self.set_layer_property(group, "region", regions.translated(group.region, dx, dy))
        for leaf in group.leaves():
            kind = getattr(leaf, "kind", "raster")
            if kind == "text":
                self.set_layer_params(leaf, {"x": float(leaf.params.get("x", 0)) + dx,
                                             "y": float(leaf.params.get("y", 0)) + dy})
            elif kind == "smart":
                m = list(leaf.params["matrix"])
                m[2] += dx
                m[5] += dy
                self.set_layer_params(leaf, {"matrix": m})
            elif kind == "raster":
                self.offset_layer(dx, dy, wrap=False, layer=leaf)
        self.history.end_group(label)
        self._after_structure_change()
        return True

    def set_region(self, group, **changes):
        """Change an artboard's or frame's rect / shape / background."""
        from ..engine import regions
        if not getattr(group, "region", None):
            return False
        region = dict(group.region)
        if "rect" in changes:
            region = regions.make(region["type"], changes.pop("rect"), region["shape"], region["bg"])
        region.update(changes)
        self.set_layer_property(group, "region", region)
        return True

    def render_region(self, group):
        """An artboard's (or frame's) own picture, cut to its rectangle: what
        Export Artboards writes. Layers outside it -- on the pasteboard, or on
        other artboards -- are not in it."""
        from ..engine.compositor import _Leaf
        x, y, w, h = group.region["rect"]
        r = Rect(x, y, w, h).clipped_to(self.doc.width, self.doc.height)
        if r is None:
            return None
        self.compositor._frame_for_group = self.doc.frame
        leaf = _Leaf(None, self.blends.opcode("Normal"), 255, group)
        return self.compositor._source(leaf, r)

    def export_artboards(self, directory, fmt="png"):
        """File > Export > Artboards to Files: one file per artboard."""
        from PIL import Image
        from ..engine import regions
        os.makedirs(directory, exist_ok=True)
        out, used = [], set()
        for i, group in enumerate(regions.groups(self.doc, regions.ARTBOARD)):
            img = self.render_region(group)
            if img is None:
                continue
            base = regions.safe_name(group.name, "artboard_%02d" % (i + 1))
            name, n = base, 2
            while name in used:
                name, n = "%s_%d" % (base, n), n + 1
            used.add(name)
            target = os.path.join(directory, "%s.%s" % (name, fmt))
            pic = Image.fromarray(np.ascontiguousarray(img), "RGBA")
            if fmt.lower() in ("jpg", "jpeg", "bmp"):
                flat = Image.new("RGB", pic.size, (255, 255, 255))
                flat.paste(pic, mask=pic.split()[3])
                pic = flat
            save_image(pic, target)
            out.append(target)
        return out

    # ---- vector masks -------------------------------------------------------------

    def add_vector_mask(self, source="path", layer=None):
        """Layer > Vector Mask: 'path' (the active path), 'reveal' (the whole
        canvas, to edit later), 'hide' (nothing) or 'selection' (the
        selection traced to a path). One undo step."""
        from ..engine import paths as P
        target = layer or self.active_layer
        if target is None or target.is_group:
            return None
        if source == "path":
            if self.doc.active_path is None or not (0 <= self.doc.active_path < len(self.doc.paths)):
                return None
            path = self.doc.paths[self.doc.active_path].copy()
        elif source == "selection":
            if self.selection.mask is None:
                return None
            path = P.from_mask(self.selection.mask)
        else:
            w, h = float(self.doc.width), float(self.doc.height)
            corners = [(0, 0), (w, 0), (w, h), (0, h)] if source == "reveal" else []
            path = P.Path("Vector Mask", [P.Subpath([P.Anchor(x, y) for x, y in corners], True)]
                          if corners else [])
        path.name = "Vector Mask"
        self.set_layer_property(target, "vector_mask", path)
        return path

    def delete_vector_mask(self, layer=None, apply=False):
        """Remove the vector mask; with apply, multiply it into the layer mask
        first (Photoshop's Rasterize > Vector Mask)."""
        target = layer or self.active_layer
        if target is None or getattr(target, "vector_mask", None) is None:
            return False
        label = "Rasterize Vector Mask" if apply else "Delete Vector Mask"
        self.history.begin_group()
        if apply:
            from ..engine import paths as P
            cov = P.fill_mask(target.vector_mask, self.doc.width, self.doc.height)
            if target.mask is None:
                self.add_layer_mask("reveal", target)
            from ..engine.commands import PixelDelta
            mcell = self.doc.cell(target.mask)
            d = PixelDelta.capture(self.doc, target.mask.id, self.doc.frame.id, self.doc.bounds, label)
            px = mcell.plane("rgba")
            from ..engine.compositor import mask_value
            v = (mask_value(px).astype(np.uint32) * cov.astype(np.uint32) + 127) // 255
            px[..., 0] = px[..., 1] = px[..., 2] = v.astype(np.uint8)
            px[..., 3] = 255
            mcell._touched(self.doc.bounds)
            if d is not None:
                self.history.push(d, label, frame_id=self.doc.frame.id)
        self.set_layer_property(target, "vector_mask", None)
        self.history.end_group(label)
        return True

    # ---- Edit > Fill, Edit > Stroke, Define Pattern ----------------------------------

    def _fill_block(self, contents, rect, colour=None, pattern="checker", scale=100):
        """The pixels Edit > Fill lays down over rect, or None."""
        from ..engine import patterns
        named = {"black": (0, 0, 0, 255), "grey": (128, 128, 128, 255), "white": (255, 255, 255, 255),
                 "foreground": tuple(self.primary), "background": tuple(self.secondary)}
        if contents in named or contents == "color":
            c = named.get(contents) or tuple(colour or self.primary)
            return np.broadcast_to(np.array(c, np.uint8), (rect.h, rect.w, 4)).copy()
        if contents == "pattern":
            t = patterns.tile(pattern, self.state_dir)
            return np.ascontiguousarray(patterns.fill(t, rect, max(0.05, scale / 100.0)))
        if contents == "history":
            src = self.history_source(self.active_layer.id, self.doc.frame.id)
            return None if src is None else np.ascontiguousarray(src[rect.slice()])
        return None

    def fill_with(self, contents="foreground", colour=None, pattern="checker", scale=100,
                  mode="Normal", opacity=100, preserve=False):
        """Edit > Fill: the selection (or the whole layer) filled with a
        colour, a pattern, the history state or content-aware, blended by a
        mode and opacity, optionally keeping the layer's transparency. One
        undo step."""
        from ..engine.commands import PixelDelta
        target = self.paint_target
        if target is None or target.is_group or getattr(target, "kind", "raster") not in ("raster",) \
                and not getattr(target, "is_mask", False):
            return None
        if contents == "content_aware":
            return self.inpaint_selection("content_aware")
        if self.selection.mask is None:
            rect, mask = self.doc.bounds, None
        else:
            rect, mask = self._selection_window()
            if rect is None:
                return None
        block = self._fill_block(contents, rect, colour, pattern, scale)
        if block is None:
            return None
        cell = self.doc.cell(target)
        label = "Fill"
        delta = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, rect, label)
        window = cell.plane("rgba")[rect.slice()]
        blended = accel.blend_rect(window.copy(), block, self.blends.opcode(mode),
                                   int(round(opacity * 255 / 100.0)), mask)
        if preserve:
            blended[..., 3] = window[..., 3]
        window[...] = blended
        cell._touched(rect)
        if delta is not None:
            self.history.push(delta, label, frame_id=self.doc.frame.id)
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def stroke_selection(self, width=3, colour=None, location="center", mode="Normal",
                         opacity=100, preserve=False):
        """Edit > Stroke: a band along the selection's edge (or, with nothing
        selected, the active layer's outline) -- inside, centred or outside.
        One undo step."""
        from ..engine import morph
        from ..engine.commands import PixelDelta
        target = self.paint_target
        if target is None or target.is_group:
            return None
        cell = self.doc.cell(target)
        if self.selection.mask is not None:
            m = self.selection.mask
        else:
            a = cell.plane("rgba")[..., 3]
            if not a.any():
                return None
            m = a
        w = max(1.0, float(width))
        if location == "inside":
            band = np.clip(m.astype(np.int32) - morph.shrink(m, w).astype(np.int32), 0, 255)
        elif location == "outside":
            band = np.clip(morph.grow(m, w).astype(np.int32) - m.astype(np.int32), 0, 255)
        else:
            band = np.clip(morph.grow(m, w / 2.0).astype(np.int32)
                           - morph.shrink(m, w / 2.0).astype(np.int32), 0, 255)
        band = band.astype(np.uint8)
        ys, xs = np.nonzero(band)
        if not ys.size:
            return None
        rect = Rect(int(xs.min()), int(ys.min()), int(xs.max()) - int(xs.min()) + 1,
                    int(ys.max()) - int(ys.min()) + 1)
        label = "Stroke"
        delta = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, rect, label)
        window = cell.plane("rgba")[rect.slice()]
        block = np.broadcast_to(np.array(colour or self.primary, np.uint8), (rect.h, rect.w, 4))
        blended = accel.blend_rect(window.copy(), np.ascontiguousarray(block), self.blends.opcode(mode),
                                   int(round(opacity * 255 / 100.0)),
                                   np.ascontiguousarray(band[rect.slice()]))
        if preserve:
            blended[..., 3] = window[..., 3]
        window[...] = blended
        cell._touched(rect)
        if delta is not None:
            self.history.push(delta, label, frame_id=self.doc.frame.id)
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def define_brush_tip(self):
        """Edit > Define Brush Tip (Photoshop's Define Brush Preset): the
        merged image inside the selection's box becomes the 'Defined' brush
        tip -- dark paints, light does not. True when one was made."""
        from ..engine import brushtips
        image = self.merged()
        if self.selection.mask is not None:
            r = self.selection.bbox.clipped_to(self.doc.width, self.doc.height)
            if r is None or r.is_empty:
                return False
            image = image[r.slice()]
        tip = brushtips.tip_from_image(image)
        if tip is None:
            return False
        brushtips.save_custom(self.state_dir, tip)
        return True

    def define_pattern(self, name="Pattern"):
        """Edit > Define Pattern: the merged image inside the selection's box
        (or all of it) saved as a reusable pattern. Returns its name."""
        from ..engine import patterns
        image = self.merged()
        if self.selection.mask is not None:
            r = self.selection.bbox.clipped_to(self.doc.width, self.doc.height)
            if r is None or r.is_empty:
                return None
            image = image[r.slice()]
        return patterns.save_user(self.state_dir, name, np.ascontiguousarray(image))

    # ---- Select > Color Range, Focus Area -------------------------------------------

    def select_color_range(self, mode="sampled", samples=None, fuzziness=40, invert=False,
                           merged=True):
        """Select > Color Range. samples default to the primary colour."""
        from ..engine import selectrange
        src = self.merged() if merged else self.doc.cell(self.active_layer).plane("rgba")
        m = selectrange.color_range(src, mode, samples or [tuple(self.primary)], fuzziness)
        if invert:
            m = (255 - m).astype(np.uint8)
        return self._selection_op("Color Range", lambda sel: setattr(sel, "mask", m))

    def select_focus_area(self, in_focus=50, noise=0):
        """Select > Focus Area: the sharp parts of the image."""
        from ..engine import selectrange
        m = selectrange.focus_area(self.merged(), in_focus, noise)
        return self._selection_op("Focus Area", lambda sel: setattr(sel, "mask", m))

    # ---- Image > Trim, Duplicate, Apply Image, Calculations -----------------------------

    def trim(self, based_on="transparent", top=True, bottom=True, left=True, right=True):
        """Image > Trim: cut away borders of transparent pixels, or of the
        top-left / bottom-right pixel's colour. False when there is nothing
        to trim."""
        from ..engine import transform
        img = self.merged()
        h, w = img.shape[:2]
        if based_on == "transparent":
            keep = img[..., 3] > 0
        else:
            ref = img[0, 0] if based_on == "top_left" else img[-1, -1]
            keep = (img != ref).any(axis=-1)
        ys, xs = np.nonzero(keep)
        if not ys.size:
            return False
        y0 = int(ys.min()) if top else 0
        y1 = int(ys.max()) + 1 if bottom else h
        x0 = int(xs.min()) if left else 0
        x1 = int(xs.max()) + 1 if right else w
        if (x0, y0, x1, y1) == (0, 0, w, h):
            return False
        return self._geometry("Trim", lambda: transform.crop(self.doc, Rect(x0, y0, x1 - x0, y1 - y0)))

    def duplicate_document(self, flatten=False):
        """Image > Duplicate: a copy in a new tab, every layer (or flattened)."""
        import copy as _copy
        src_doc = self.doc
        if flatten:
            flat = self.merged().copy()
            doc = Document(src_doc.width, src_doc.height, settings=self.settings)
            lay = doc.add_layer("Background")
            doc.cell(lay).plane("rgba")[...] = flat
            doc.cell(lay)._touched(doc.bounds)
        else:
            for frame in src_doc.frames:
                src_doc.ensure_warm(frame)
            memo = {id(getattr(src_doc, "_settings", None)): getattr(src_doc, "_settings", None)}
            doc = _copy.deepcopy(src_doc, memo)
        self._adopt(doc, path=None)
        return doc

    def _channel_image(self, source, channel="rgb", invert=False):
        """Pixels for Apply Image / Calculations: 'merged' or a layer id, and
        'rgb' or one of red / green / blue / alpha (as grey)."""
        from ..engine.compositor import _Leaf
        if source in (None, "merged"):
            img = self.merged().copy()
        else:
            node = self.doc.layer(source)
            if node is None or node.is_group:
                return None
            img = np.zeros((self.doc.height, self.doc.width, 4), np.uint8)
            cell = self.doc.cells.get((node.id, self.doc.frame.id))
            leaf = _Leaf(cell, self.blends.opcode("Normal"), 255, node)
            self.compositor._blend_leaf(img, leaf, self.doc.bounds, self.doc.frame)
        if channel != "rgb":
            c = {"red": 0, "green": 1, "blue": 2, "alpha": 3}[channel]
            g = img[..., c].copy()
            img[..., 0] = img[..., 1] = img[..., 2] = g
            img[..., 3] = 255
        if invert:
            img[..., :3] = 255 - img[..., :3]
        return img

    def apply_image(self, source="merged", channel="rgb", invert=False, mode="Multiply",
                    opacity=100, preserve=False):
        """Image > Apply Image: a layer (or the merged image, or one of its
        channels) blended onto the active layer, inside the selection. One
        undo step."""
        from ..engine.commands import PixelDelta
        target = self.paint_target
        if target is None or target.is_group:
            return None
        img = self._channel_image(source, channel, invert)
        if img is None:
            return None
        rect, mask = (self.doc.bounds, None) if self.selection.mask is None else self._selection_window()
        if rect is None:
            return None
        cell = self.doc.cell(target)
        label = "Apply Image"
        delta = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, rect, label)
        window = cell.plane("rgba")[rect.slice()]
        blended = accel.blend_rect(window.copy(), np.ascontiguousarray(img[rect.slice()]),
                                   self.blends.opcode(mode), int(round(opacity * 255 / 100.0)), mask)
        if preserve:
            blended[..., 3] = window[..., 3]
        window[...] = blended
        cell._touched(rect)
        if delta is not None:
            self.history.push(delta, label, frame_id=self.doc.frame.id)
        self.invalidate(rect)
        self.dirty_since_save = True
        self.emit("history.changed")
        return rect

    def calculations(self, source1="merged", channel1="red", invert1=False,
                     source2="merged", channel2="green", invert2=False,
                     mode="Multiply", opacity=100, result="channel", name=None):
        """Image > Calculations: two single channels blended into a new
        channel ('channel') or the selection ('selection')."""
        a = self._channel_image(source1, channel1 if channel1 != "rgb" else "red", invert1)
        b = self._channel_image(source2, channel2 if channel2 != "rgb" else "red", invert2)
        if a is None or b is None:
            return None
        out = accel.blend_rect(b.copy(), a, self.blends.opcode(mode), int(round(opacity * 255 / 100.0)), None)
        grey = out[..., 0].copy()
        if result == "selection":
            return self._selection_op("Calculations", lambda sel: setattr(sel, "mask", grey))
        before = self.selection.mask
        self.selection.mask = grey
        try:
            return self.save_selection(name or "Calculation")
        finally:
            self.selection.mask = before

    # ---- Auto-Align, Auto-Blend, Photomerge, Load Files into Stack ---------------------

    def _layer_pixels(self, layer):
        """A layer's own picture (mask and styles applied), canvas-sized."""
        from ..engine.compositor import _Leaf
        img = np.zeros((self.doc.height, self.doc.width, 4), np.uint8)
        cell = self.doc.cells.get((layer.id, self.doc.frame.id))
        if cell is None and getattr(layer, "kind", "raster") == "raster":
            return img
        leaf = _Leaf(cell, self.blends.opcode("Normal"), 255, layer)
        self.compositor._blend_leaf(img, leaf, self.doc.bounds, self.doc.frame)
        return img

    def _stack_layers(self):
        return [l for l in self.doc.layers() if l.visible and getattr(l, "kind", "raster") == "raster"
                and self.doc.cells.get((l.id, self.doc.frame.id)) is not None
                and not self.doc.cells[(l.id, self.doc.frame.id)].is_empty()]

    def auto_align_layers(self, model="homography", reference=None):
        """Edit > Auto-Align Layers: every visible pixel layer moved onto the
        reference (the bottom one by default) by matched features. One undo
        step. Returns {layer name: matched points}; 0 means it could not be
        matched and was left where it was."""
        from ..engine import align, transform
        from ..engine.commands import PixelDelta
        layers = self._stack_layers()
        if len(layers) < 2:
            return {}
        ref = reference or layers[0]
        ref_px = self._layer_pixels(ref)
        label = "Auto-Align Layers"
        report = {}
        self.history.begin_group()
        for lay in layers:
            if lay is ref:
                continue
            hm, n = align.register(self._layer_pixels(lay), ref_px, model)
            report[lay.name] = n
            if hm is None:
                report[lay.name] = 0
                continue
            d = PixelDelta.capture(self.doc, lay.id, self.doc.frame.id, self.doc.bounds, label)
            if d is not None:
                self.history.push(d, label, frame_id=self.doc.frame.id)
            transform.transform_layer(self.doc, lay, hm)
        self.history.end_group(label)
        self._after_structure_change()
        return report

    def auto_blend_layers(self, method="stack"):
        """Edit > Auto-Blend Layers: the visible pixel layers blended into a
        new layer on top -- 'stack' (focus stacking: the sharpest of each)
        or 'panorama' (seams dissolved by distance from each edge). One undo
        step."""
        from ..engine import align
        from ..engine.commands import PixelDelta
        layers = self._stack_layers()
        if len(layers) < 2:
            return None
        images = [self._layer_pixels(l) for l in layers]
        out = align.focus_stack(images) if method == "stack" else align.panorama_blend(images)
        label = "Auto-Blend Layers"
        self.history.begin_group()
        layer = self.add_layer("Auto-Blend (%s)" % method)
        d = PixelDelta.capture(self.doc, layer.id, self.doc.frame.id, self.doc.bounds, label)
        cell = self.doc.cell(layer)
        cell.plane("rgba")[...] = out
        cell._touched(self.doc.bounds)
        if d is not None:
            self.history.push(d, label, frame_id=self.doc.frame.id)
        self.history.end_group(label)
        self.set_active_layer(layer)
        self._after_structure_change()
        return layer

    @staticmethod
    def _read_rgba(item):
        if isinstance(item, str):
            return np.asarray(budget.open_image(item).convert("RGBA")).copy(), \
                os.path.splitext(os.path.basename(item))[0]
        return np.ascontiguousarray(item, np.uint8), None

    def load_files_into_stack(self, items, align_layers=False):
        """File > Scripts > Load Files into Stack: images as the layers of
        one new document (sized to the largest), optionally auto-aligned."""
        images = [self._read_rgba(i) for i in items]
        if not images:
            return None
        w = max(im.shape[1] for im, _ in images)
        h = max(im.shape[0] for im, _ in images)
        doc = Document(w, h, settings=self.settings)
        for k, (im, name) in enumerate(images):
            lay = doc.add_layer(name or "Layer %d" % (k + 1))
            c = doc.cell(lay)
            c.plane("rgba")[:im.shape[0], :im.shape[1]] = im
            c._touched(doc.bounds)
        self._adopt(doc, path=None)
        if align_layers:
            self.auto_align_layers()
        return doc

    def photomerge(self, items, blend=True, model="homography", max_side=12000):
        """File > Automate > Photomerge: overlapping photographs joined into a
        panorama in a new document -- one layer per photo, placed by matched
        features (chained through neighbours when a photo does not overlap
        the middle one), plus a seamlessly blended layer on top.
        Returns (document, {name: matched points}); unmatched photos are
        left out and reported with 0."""
        from ..engine import align
        from ..engine import warp as W
        images = [self._read_rgba(i) for i in items]
        names = [n or "Photo %d" % (k + 1) for k, (_im, n) in enumerate(images)]
        if len(images) < 2:
            return None, {}
        ref = len(images) // 2
        placed = {ref: np.eye(3)}
        report = {names[ref]: -1}
        pending = [k for k in range(len(images)) if k != ref]
        progress = True
        while pending and progress:
            progress = False
            for k in list(pending):
                best = None
                for j, hj in placed.items():
                    hm, n = align.register(images[k][0], images[j][0], model)
                    if hm is not None and (best is None or n > best[1]):
                        best = (hj @ hm, n)
                if best is not None and best[1] >= 8:
                    placed[k] = best[0]
                    report[names[k]] = best[1]
                    pending.remove(k)
                    progress = True
        for k in pending:
            report[names[k]] = 0
        order = sorted(placed)
        sizes = [(images[k][0].shape[1], images[k][0].shape[0]) for k in order]
        x0, y0, x1, y1 = align.canvas_for(sizes, [placed[k] for k in order])
        w, h = x1 - x0, y1 - y0
        if max(w, h) > max_side:
            raise ValueError("the panorama would be %d x %d -- too large; the photos may "
                             "not overlap the way they seem to" % (w, h))
        shift = W.translate(-x0, -y0)
        doc = Document(w, h, settings=self.settings)
        warped = []
        for k in order:
            im = W.warp_homography(images[k][0], shift @ placed[k], (0, 0, w, h))
            lay = doc.add_layer(names[k])
            c = doc.cell(lay)
            c.plane("rgba")[...] = im
            c._touched(doc.bounds)
            warped.append(im)
        if blend:
            lay = doc.add_layer("Panorama")
            c = doc.cell(lay)
            c.plane("rgba")[...] = align.panorama_blend(warped)
            c._touched(doc.bounds)
        self._adopt(doc, path=None)
        return doc, report

    # ---- shape layers -----------------------------------------------------------------

    def add_shape_layer(self, path, fill=None, stroke=(0, 0, 0, 255), stroke_width=2.0,
                        stroke_align="center", name=None):
        """A new shape layer (Photoshop's shape layer, GIMP 3.2's vector
        layer) above the active one. One undo step."""
        from ..engine import shapelayer
        from ..engine.commands import StructureDelta
        from ..engine.layer import SHAPE
        anchor = self.active_layer
        parent = anchor.parent if anchor is not None and anchor.parent is not None else None
        index = parent.children.index(anchor) + 1 if parent is not None else None
        n = sum(1 for l in self.doc.layers() if getattr(l, "kind", "raster") == SHAPE) + 1
        layer = self.doc.add_layer(name or "Shape %d" % n, parent=parent, index=index)
        layer.kind = SHAPE
        layer.params = shapelayer.make(path, fill, stroke, stroke_width, stroke_align)
        self.history.push(StructureDelta.insertion(self.doc, layer, "New Shape Layer"),
                          "New Shape Layer")
        self.set_active_layer(layer)
        self._after_structure_change()
        return layer

    def add_work_path(self, path, name=None):
        """A shape drawn in Path mode: a new path in the Paths panel."""
        def run():
            p = path.copy()
            p.name = name or "Path %d" % (len(self.doc.paths) + 1)
            self.doc.paths = list(self.doc.paths) + [p]
            self.doc.active_path = len(self.doc.paths) - 1
            return p
        return self._path_change("New Path", run)

    def set_shape_style(self, layer=None, **style):
        """Change a shape layer's fill / stroke / stroke_width / stroke_align."""
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "shape":
            return False
        clean = {}
        for k in ("fill", "stroke"):
            if k in style:
                clean[k] = None if style[k] is None else list(style[k])
        if "stroke_width" in style:
            clean["stroke_width"] = float(style["stroke_width"])
        if "stroke_align" in style:
            clean["stroke_align"] = style["stroke_align"]
        self.set_layer_params(target, clean)
        return True

    def shape_to_path(self, layer=None):
        """Layer > Shape > Edit Path: the shape's outline into the Paths panel,
        to edit with the path tools."""
        from ..engine import shapelayer
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "shape":
            return None
        return self.add_work_path(shapelayer.path_of(target.params), "%s Path" % target.name)

    def update_shape_from_path(self, layer=None):
        """Layer > Shape > Update from Active Path."""
        from ..engine import shapelayer
        target = layer or self.active_layer
        if target is None or getattr(target, "kind", "raster") != "shape" \
                or self.doc.active_path is None or not (0 <= self.doc.active_path < len(self.doc.paths)):
            return False
        self.set_layer_params(target, {"path": shapelayer.encode_path(self.doc.paths[self.doc.active_path])})
        return True

    # ---- colour management ----------------------------------------------------------

    def set_proof(self, path=None, on=None, gamut=None, bpc=None):
        """View > Proof Setup (the profile), Proof Colors (on), Gamut Warning."""
        if path is not None:
            self.proof_profile = path or None
        if on is not None:
            self.proof_on = bool(on)
        if gamut is not None:
            self.gamut_warning = bool(gamut)
        if bpc is not None:
            self.proof_bpc = bool(bpc)
        self.emit("colour.view")
        return self.view_transform()

    def view_transform(self):
        """The document-to-monitor transform the canvas should apply, or None
        when the numbers can be shown as they are (sRGB, no proof)."""
        from ..engine import colormanage as C
        monitor = self.settings.get("Color", "MonitorProfile") or ""
        proofing = (self.proof_on or self.gamut_warning) and self.proof_profile
        key = ((self.doc.meta.get("icc_data") or "")[-64:], len(self.doc.meta.get("icc_data") or ""),
               monitor, self.proof_profile if proofing else None, bool(self.gamut_warning and proofing),
               self.settings.get("Color", "ProofIntent"), self.proof_bpc)
        if self._vt_cache[0] == key:
            return self._vt_cache[1]
        vt = None
        try:
            doc_prof = C.doc_profile(self.doc)
            mon = C.open_profile(monitor) if monitor else None
            proof = C.open_profile(self.proof_profile) if proofing else None
            if not (doc_prof is None and mon is None and proof is None):
                vt = C.ViewTransform(doc_prof, mon, proof,
                                     self.settings.get("Color", "ProofIntent") or "perceptual",
                                     self.proof_bpc, self.gamut_warning and proof is not None)
                if vt.identity:
                    vt = None
        except Exception:                                   # noqa: BLE001
            vt = None
        self._vt_cache = (key, vt)
        return vt

    def assign_profile(self, path=None):
        """Edit > Assign Profile: say what the numbers mean, without changing
        them (the picture's look changes). None = sRGB. One undo step."""
        from ..engine import colormanage as C
        from ..engine.commands import DocMetaDelta
        before = DocMetaDelta(self.doc, "Assign Profile")
        prof = C.open_profile(path) if path else None
        if prof is not None and C.colour_space(prof) != "RGB":
            raise ValueError("an RGB document needs an RGB profile")
        C.set_doc_profile(self.doc, None if prof is None or C.is_srgb(prof) else prof)
        self.history.push(before, "Assign Profile")
        self.emit("colour.view")
        self.emit("history.changed")
        return True

    def convert_to_profile(self, path=None, intent="perceptual"):
        """Edit > Convert to Profile: change the numbers so the picture LOOKS
        the same in the new profile, then tag it. Pixel layers convert;
        colours inside fill, text and shape layers are settings, left as
        they are. One undo step."""
        from ..engine import colormanage as C
        from ..engine.commands import DocMetaDelta, PixelDelta
        src = C.doc_profile(self.doc)
        dst = C.open_profile(path) if path else None
        if dst is not None and C.colour_space(dst) != "RGB":
            raise ValueError("convert to an RGB profile; CMYK is an export option")
        label = "Convert to Profile"
        self.history.begin_group()
        self.history.push(DocMetaDelta(self.doc, label), label)
        for frame in self.doc.frames:
            self.doc.ensure_warm(frame)
            for lay in self.doc.layers():
                if getattr(lay, "kind", "raster") != "raster" or lay.index_locked:
                    continue
                cell = self.doc.cells.get((lay.id, frame.id))
                if cell is None or cell.is_empty():
                    continue
                d = PixelDelta.capture(self.doc, lay.id, frame.id, self.doc.bounds, label)
                if d is not None:
                    self.history.push(d, label, frame_id=frame.id)
                px = cell.plane("rgba")
                px[...] = C.convert(px, src, dst, intent)
                cell._touched(self.doc.bounds)
        C.set_doc_profile(self.doc, None if dst is None or C.is_srgb(dst) else dst)
        self.history.end_group(label)
        self.compositor.invalidate()
        self.invalidate()
        self.emit("colour.view")
        self.emit("history.changed")
        return True

    def convert_to_grayscale(self):
        """Image > Mode > Grayscale: every pixel layer to the grey of its
        lightness in the document's profile (L* kept). One undo step."""
        from ..engine import colormanage as C
        from ..engine.commands import PixelDelta
        prof = C.doc_profile(self.doc)
        label = "Grayscale"
        self.history.begin_group()
        for frame in self.doc.frames:
            self.doc.ensure_warm(frame)
            for lay in self.doc.layers():
                if getattr(lay, "kind", "raster") != "raster" or lay.index_locked:
                    continue
                cell = self.doc.cells.get((lay.id, frame.id))
                if cell is None or cell.is_empty():
                    continue
                d = PixelDelta.capture(self.doc, lay.id, frame.id, self.doc.bounds, label)
                if d is not None:
                    self.history.push(d, label, frame_id=frame.id)
                px = cell.plane("rgba")
                px[...] = C.to_gray(px, prof)
                cell._touched(self.doc.bounds)
        self.history.end_group(label)
        self.compositor.invalidate()
        self.invalidate()
        self.emit("history.changed")
        return True

    # ---- the Palette bar -------------------------------------------------------------

    def palette_folders(self):
        raw = self.settings.get("Palette", "Folders") or ""
        return [p.strip() for p in raw.split(",") if p.strip()]

    def palette_sources(self):
        """[(group, name, key)] for the Palette bar, in display order: the
        document's palette, built-ins, every palette file in the palette
        folders (read here or by an addon's palette provider), palettes
        loaded this session, and providers' own named palettes."""
        import os as _os
        from ..engine import palettefiles as PF
        out = []
        if self.swatch_key == ("generated",) and self.swatch_palette is not None:
            out.append(("Generated", self.swatch_palette.name or "Generated", ("generated",)))
        if self.doc is not None and self.doc.palette is not None:
            out.append(("Document", "Document: %s" % (self.doc.palette.name or "palette"),
                        ("document",)))
        out += [("Built-in", n, ("builtin", n)) for n in PF.BUILTIN]
        listed, paths = set(), set()
        for name, path in PF.files_in(self.palette_folders()):
            out.append(("Folders", name, ("file", path)))
            listed.add(_os.path.splitext(_os.path.basename(path))[0])
            paths.add(path)
        for path in self._loaded_palettes:
            if path not in paths:                  # loaded from elsewhere with Load...
                out.append(("Loaded", _os.path.basename(path), ("file", path)))
        for pname, provider in sorted(self.addons.registry.all("palettes").items()):
            try:
                names = provider.names()
            except Exception:                               # noqa: BLE001
                continue
            for n in names:
                if n.split("/")[-1] not in listed:
                    out.append((pname, n, ("provider", pname, n)))
        return out

    def load_palette_file(self, path):
        """A palette file -- read here (JASC, GIMP, ACT, Paint.NET, hex) or, for
        formats only an addon understands, by a palette provider."""
        from ..engine import palettefiles as PF
        if path in self._loaded_palettes:
            return self._loaded_palettes[path]
        try:
            pal = PF.read(path)
        except ValueError:
            pal = None
            for provider in self.addons.registry.all("palettes").values():
                reader = getattr(provider, "read_file", None)
                if reader is None:
                    continue
                try:
                    pal = reader(path)
                except Exception:                           # noqa: BLE001
                    pal = None
                if pal is not None:
                    break
            if pal is None:
                raise ValueError("no reader for the palette file %s" % path)
        self._loaded_palettes[path] = pal
        return pal

    def palette_for(self, key):
        from ..engine import palettefiles as PF
        kind = key[0]
        if kind == "document":
            return self.doc.palette
        if kind == "builtin":
            return PF.builtin(key[1])
        if kind == "file":
            return self.load_palette_file(key[1])
        if kind == "provider":
            provider = self.addons.registry.get("palettes", key[1])
            return provider.load(key[2], self.addons_host(self.addons.registry.owner("palettes", key[1])))
        if kind == "generated":
            return self.swatch_palette
        return None

    def set_swatch_palette(self, key_or_palette, remember=True):
        """Choose the Palette bar's palette (a source key, or a Palette)."""
        from ..engine.palette import Palette
        if isinstance(key_or_palette, Palette):
            pal, key = key_or_palette, ("generated",)
        else:
            key = tuple(key_or_palette)
            pal = self.palette_for(key)
        self.swatch_palette = pal
        self.swatch_key = key
        if remember and self.session is not None and key[0] in ("builtin", "file", "provider"):
            self.session.set_flag("_", False)          # ensure [Prefs] exists
            self.session._cp.set("Prefs", "Palette", "\t".join(key))
            self.session._write()
        self.emit("palette.swatches")
        return pal

    def restore_swatch_palette(self):
        """The palette last used (or Preferences > Palette > Default)."""
        want = None
        if self.session is not None:
            try:
                want = tuple(self.session._cp.get("Prefs", "Palette").split("\t"))
            except Exception:                               # noqa: BLE001
                want = None
        default = self.settings.get("Palette", "Default") or ""
        for group, name, key in self.palette_sources():
            if (want and key == want) or (not want and default and name == default):
                try:
                    return self.set_swatch_palette(key, remember=False)
                except Exception:                           # noqa: BLE001
                    break
        return None

    def set_palette_lock(self, on):
        """Paint with palette colours only: picked colours snap to the
        nearest entry, and each stroke is snapped when it ends."""
        self.palette_lock = bool(on)
        if self.palette_lock and self.swatch_palette is not None:
            self.set_primary(self.primary)
            self.set_secondary(self.secondary)
        return self.palette_lock

    def _lock_colour(self, rgba):
        if self.palette_lock and self.swatch_palette is not None:
            from ..engine import palettefiles as PF
            r, g, b = PF.nearest(self.swatch_palette, rgba)
            return (r, g, b, rgba[3] if len(rgba) > 3 else 255)
        return rgba

    def _snap_stroke(self, rect):
        """With the palette lock on, a finished stroke's pixels keep to the
        palette (part of the same undo step: the stroke's delta already holds
        what was there before)."""
        from ..engine import palettefiles as PF
        target = self.paint_target
        if not (self.palette_lock and self.swatch_palette is not None) or rect is None \
                or target is None or target.is_group or getattr(target, "kind", "raster") != "raster" \
                or target.index_locked or getattr(target, "is_mask", False):
            return
        r = rect.clipped_to(self.doc.width, self.doc.height)
        if r is None:
            return
        cell = self.doc.cell(target)
        win = cell.plane("rgba")[r.slice()]
        win[...] = PF.map_rgba(win, self.swatch_palette)
        cell._touched(r)
        self.invalidate(r)

    def _raster_target(self):
        t = self.paint_target
        if t is None or t.is_group or getattr(t, "kind", "raster") != "raster" or t.index_locked:
            return None
        return t

    def reduce_colours(self, n, dither="none"):
        """Limit the active layer to n colours: an n-colour palette made for
        it (median cut), the pixels mapped to it (inside the selection). The
        new palette becomes the Palette bar's. One undo step."""
        from ..engine import palettefiles as PF
        from ..engine.commands import PixelDelta
        target = self._raster_target()
        if target is None:
            return None
        cell = self.doc.cell(target)
        px = cell.plane("rgba")
        sel = self.selection.mask
        sample = px if sel is None else px * (sel[..., None] >= 128)
        pal = PF.median_cut(sample, int(n))
        label = "Reduce to %d colours" % int(n)
        d = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, self.doc.bounds, label)
        mapped = PF.map_rgba(px, pal, dither)
        cell.lerp_masked(self.doc.bounds, mapped, sel)
        cell._touched(self.doc.bounds)
        if d is not None:
            self.history.push(d, label, frame_id=self.doc.frame.id)
        self.invalidate()
        self.dirty_since_save = True
        self.emit("history.changed")
        self.set_swatch_palette(pal)
        return pal

    def apply_palette(self, dither="none", palette=None):
        """The active layer's colours replaced by the palette's nearest (inside
        the selection), still an ordinary RGB layer. One undo step."""
        from ..engine import palettefiles as PF
        from ..engine.commands import PixelDelta
        pal = palette or self.swatch_palette
        target = self._raster_target()
        if pal is None or target is None:
            return None
        cell = self.doc.cell(target)
        label = "Apply Palette"
        d = PixelDelta.capture(self.doc, target.id, self.doc.frame.id, self.doc.bounds, label)
        cell.lerp_masked(self.doc.bounds, PF.map_rgba(cell.plane("rgba"), pal, dither),
                         self.selection.mask)
        cell._touched(self.doc.bounds)
        if d is not None:
            self.history.push(d, label, frame_id=self.doc.frame.id)
        self.invalidate()
        self.dirty_since_save = True
        self.emit("history.changed")
        return True

    def _colour_layers(self):
        """Visible pixel layers whose colours are the image's own (not
        indexed, not generated), in every frame's current state."""
        return [l for l in self.doc.layers() if l.visible and getattr(l, "kind", "raster") == "raster"
                and not l.index_locked and (l.id, self.doc.frame.id) in self.doc.cells]

    def used_colours(self):
        """(colours, counts) the visible pixel layers use, most used first."""
        from ..engine import palettefiles as PF
        return PF.used_colours([self.doc.cell(l).plane("rgba") for l in self._colour_layers()])

    def plan_palette_from_image(self, target=256):
        """What Build Palette from Image would make, before making it: the
        palette and the merges of closest colours it recommends."""
        from ..engine import palettefiles as PF
        cols, counts = self.used_colours()
        return PF.plan_palette(cols, counts, target)

    def build_palette_from_image(self, target=256, apply=False, plan=None):
        """A palette from the colours the image uses (closest merged when
        there are more than `target`); it becomes the Palette bar's. With
        apply, every pixel layer is remapped to it -- merged colours take
        their group's colour -- as one undo step."""
        from ..engine import palettefiles as PF
        from ..engine.commands import PixelDelta
        plan = plan or self.plan_palette_from_image(target)
        pal = plan.palette("From image (%d)" % len(plan.colours))
        if apply and not plan.exact:
            label = "Build Palette from Image"
            mapping = plan.mapping()
            self.history.begin_group()
            for lay in self._colour_layers():
                cell = self.doc.cell(lay)
                d = PixelDelta.capture(self.doc, lay.id, self.doc.frame.id, self.doc.bounds, label)
                cell.plane("rgba")[...] = PF.remap(cell.plane("rgba"), mapping)
                cell._touched(self.doc.bounds)
                if d is not None:
                    self.history.push(d, label, frame_id=self.doc.frame.id)
            self.history.end_group(label)
            self.invalidate()
            self.dirty_since_save = True
            self.emit("history.changed")
        self.set_swatch_palette(pal)
        return pal

    def apply_palette_all(self, dither="none", palette=None):
        """Convert every visible pixel layer's colours to the palette (nearest,
        optional dither), as one undo step."""
        from ..engine import palettefiles as PF
        from ..engine.commands import PixelDelta
        pal = palette or self.swatch_palette
        layers = self._colour_layers()
        if pal is None or not layers:
            return False
        label = "Convert to Palette"
        self.history.begin_group()
        for lay in layers:
            cell = self.doc.cell(lay)
            d = PixelDelta.capture(self.doc, lay.id, self.doc.frame.id, self.doc.bounds, label)
            cell.plane("rgba")[...] = PF.map_rgba(cell.plane("rgba"), pal, dither)
            cell._touched(self.doc.bounds)
            if d is not None:
                self.history.push(d, label, frame_id=self.doc.frame.id)
        self.history.end_group(label)
        self.invalidate()
        self.dirty_since_save = True
        self.emit("history.changed")
        return True

    def convert_to_indexed(self, palette=None, dither="ordered", layer=None):
        """The active layer to an index-locked layer on a palette (the Palette
        bar's, the document's, or greys), the palette bound to the document.
        One undo step -- the conversion is lossy, so it must be undoable."""
        from ..engine.commands import IndexConvertDelta
        from ..engine.palette import grayscale
        from ..engine.quantize import FLOYD, NONE, ORDERED, convert_layer_to_indexed
        target = layer or self.active_layer
        if target is None or target.is_group or target.index_locked \
                or getattr(target, "kind", "raster") != "raster":
            return None
        pal = palette or self.swatch_palette or self.doc.palette or grayscale()
        if self.doc.palette is not None and pal is not self.doc.palette:
            # One palette per document: other indexed layers keep theirs.
            if any(l.index_locked for l in self.doc.layers()):
                pal = self.doc.palette
        label = "Convert to Indexed"
        before = IndexConvertDelta(self.doc, target, label)
        if self.doc.palette is None or self.doc.palette is not pal:
            self.doc.bind_palette(pal.copy() if pal is self.swatch_palette else pal)
        mode = {"none": NONE, "ordered": ORDERED, "floyd": FLOYD}.get(dither, ORDERED)
        report = convert_layer_to_indexed(self.doc, target, self.doc.palette, dither=mode)
        self.history.push(before, label)
        self.compositor.invalidate()
        self.invalidate()
        self._after_structure_change()
        return report

    def convert_to_rgb(self, layer=None):
        """The active index-locked layer back to plain RGBA, keeping every
        colour it shows. One undo step. False when there is nothing to do."""
        from ..engine.commands import IndexConvertDelta
        from ..engine.quantize import convert_layer_to_rgb
        target = layer or self.active_layer
        if target is None or target.is_group or not target.index_locked:
            return False
        label = "Convert to RGB"
        before = IndexConvertDelta(self.doc, target, label)
        convert_layer_to_rgb(self.doc, target)
        self.history.push(before, label)
        self.compositor.invalidate()
        self.invalidate()
        self._after_structure_change()
        return True

    def straighten(self, line=None):
        """Image > Straighten: rotate so the measured line comes out level."""
        from ..engine import annotations
        line = line or self.last_measure
        if line is None:
            return None
        angle = annotations.straighten_angle(*line)
        if abs(angle) < 1e-6:
            return 0.0
        self.rotate_image_by(angle)
        self.last_measure = None
        if getattr(self.tool, "line", None) is not None:
            self.tool.line = None
        return angle

    def sample_at(self, x, y, size=1):
        """The merged colour around a document point, for the Info dock."""
        from ..engine import annotations
        return annotations.sample(self.merged(), x, y, size)

    def histogram(self, source="image", within_selection=True):
        """256-bin counts for R, G, B and luminance, alpha-weighted.

        Over the merged image or the active layer, and over the selection
        when there is one -- what GIMP's Histogram dialog reports.
        """
        if source == "layer" and self.active_layer is not None and not self.active_layer.is_group:
            rgba = self.doc.cell(self.active_layer).plane("rgba")
        else:
            rgba = self.merged()
        weight = rgba[..., 3].astype(np.float64) / 255.0
        if within_selection and self.selection is not None and self.selection.mask is not None:
            weight = weight * (self.selection.mask.astype(np.float64) / 255.0)
        w = weight.ravel()
        out = {}
        for name, ch in (("red", 0), ("green", 1), ("blue", 2)):
            out[name] = np.bincount(rgba[..., ch].ravel(), weights=w, minlength=256)
        lum = (0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2])
        out["value"] = np.bincount(np.clip(np.rint(lum), 0, 255).astype(np.int64).ravel(),
                                   weights=w, minlength=256)
        total = float(w.sum())
        out["pixels"] = total
        if total > 0:
            levels = np.arange(256)
            v = out["value"]
            mean = float((levels * v).sum() / total)
            out["mean"] = mean
            out["std"] = float(np.sqrt(((levels - mean) ** 2 * v).sum() / total))
            c = np.cumsum(v)
            out["median"] = int(np.searchsorted(c, total / 2.0))
        else:
            out["mean"] = out["std"] = 0.0
            out["median"] = 0
        return out

    def select_all(self):
        return self._selection_op("Select All", lambda s: s.select_all())

    def deselect(self):
        return self._selection_op("Deselect", lambda s: s.select_all())

    def invert_selection(self):
        return self._selection_op("Invert Selection", lambda s: s.invert())

    def _mask_op(self, label, fn):
        """Transform the selection mask. A select-all selection is treated as
        a full mask, so 'shrink' on no selection still means something."""
        def run(sel):
            m = sel.mask if sel.mask is not None else \
                np.full((sel.height, sel.width), 255, np.uint8)
            sel.mask = np.asarray(fn(m), dtype=np.uint8)
        return self._selection_op(label, run)

    def grow_selection(self, radius):
        from ..engine import morph
        return self._mask_op("Grow Selection", lambda m: morph.grow(m, radius))

    def shrink_selection(self, radius):
        from ..engine import morph
        return self._mask_op("Shrink Selection", lambda m: morph.shrink(m, radius))

    def border_selection(self, radius):
        from ..engine import morph
        return self._mask_op("Border Selection", lambda m: morph.border(m, radius))

    def feather_selection(self, radius):
        return self._selection_op("Feather Selection", lambda s: s.feather(radius))

    def sharpen_selection(self):
        from ..engine import morph
        return self._mask_op("Sharpen Selection", morph.sharpen)

    def remove_selection_holes(self):
        from ..engine import morph
        return self._mask_op("Remove Holes", morph.remove_holes)

    def round_selection(self, radius):
        from ..engine import morph
        return self._mask_op("Rounded Selection", lambda m: morph.round_corners(m, radius))

    def alpha_to_selection(self):
        """The active layer's opacity becomes the selection. GIMP's Alpha to
        Selection; Photoshop's ctrl-click on a layer thumbnail."""
        if self.active_layer is None or self.active_layer.is_group:
            return False
        cell = self.doc.cell(self.active_layer)
        alpha = cell.plane("rgba")[..., 3].copy()
        return self._selection_op("Alpha to Selection",
                                  lambda s: setattr(s, "mask", alpha))

    def select_by_colour_at(self, x, y, tolerance=32):
        from ..engine.tools.select import SelectByColorTool
        tool = SelectByColorTool(tolerance=tolerance)
        ctx = self._context()
        return self._selection_op("Select by Color",
                                  lambda s: tool.on_begin(ctx, ToolEvent(x, y)))

    # ---- quick mask ------------------------------------------------------

    def toggle_quick_mask(self):
        """Edit the selection by PAINTING it, as a temporary layer.

        On: the selection becomes a layer on top -- white where selected,
        red where not, multiplied so the image shows through -- and the brush,
        eraser, gradient and every other tool edit it directly. Off: the
        layer's green channel becomes the selection again and the layer goes.
        GIMP's and Photoshop's Quick Mask, built on an ordinary layer so
        nothing new is needed to paint it.
        """
        if self.quick_mask is None:
            mask = self.selection.mask if self.selection.mask is not None else \
                np.full((self.doc.height, self.doc.width), 255, np.uint8)
            layer = self.doc.add_layer("Quick Mask")
            layer.blend = "Multiply"
            layer.opacity = 160
            cell = self.doc.cell(layer)
            px = cell.plane("rgba")
            px[..., 0] = 255
            px[..., 1] = mask
            px[..., 2] = mask
            px[..., 3] = 255
            cell._touched(self.doc.bounds)
            self.quick_mask = (layer, self.active_layer)
            self.set_active_layer(layer)
            # White paints "selected", black paints "not selected".
            self.set_primary((255, 255, 255, 255))
            self.set_secondary((0, 0, 0, 255))
        else:
            layer, previous = self.quick_mask
            self.quick_mask = None
            cell = self.doc.cells.get((layer.id, self.doc.frame.id))
            mask = None if cell is None else cell.plane("rgba")[..., 1].copy()
            self.doc.remove_layer(layer)
            if previous is not None and self.doc.layer(previous.id) is not None:
                self.set_active_layer(previous)
            else:
                leaves = self.doc.layers()
                self.set_active_layer(leaves[-1] if leaves else None)
            if mask is not None:
                self._selection_op("Quick Mask", lambda s: setattr(s, "mask", mask))
        self._after_structure_change()
        self.emit("quickmask.changed", on=self.quick_mask is not None)
        return self.quick_mask is not None

    # ---- history ---------------------------------------------------------

    def undo(self):
        # An open tool session IS the most recent thing the user did, and it
        # is not in history yet -- the text tool deliberately stays active
        # after mouse-up so typing can continue. Undoing past it was wrong
        # twice over: it rolled back the edit BEFORE the one on screen, and
        # the session still held a checkpoint of pixels from before that
        # rollback, so committing afterwards wrote them back. Undoing
        # everything then left pixels on the canvas that had never existed in
        # any state the user visited.
        if self.tool is not None and self.tool.active:
            rect = self.cancel_stroke()
            self.emit("history.changed")
            return rect
        self._settle_target()

        rect = self.history.undo(self.doc)
        self._after_history_step(rect)
        return rect

    def redo(self):
        # Same hazard in the other direction: redoing with a live session
        # open would reapply pixels underneath a checkpoint taken before it.
        # Discard the session first, then redo normally -- there is nothing
        # uncommitted to redo.
        if self.tool is not None and self.tool.active:
            self.cancel_stroke()
        self._settle_target()

        rect = self.history.redo(self.doc)
        self._after_history_step(rect)
        return rect

    def _after_history_step(self, rect):
        if rect is not None:
            resized = self.display.shape[:2] != (self.doc.height, self.doc.width)
            if resized:
                self._after_geometry_change()
            else:
                self.compositor.invalidate()
                self.invalidate(rect)
            self.dirty_since_save = True
            # Structure may have changed under the active layer -- or been
            # swapped wholesale (a snapshot), leaving an equal-id NEW object.
            if self.active_layer is not None:
                node = self.doc.layer(self.active_layer.id)
                if node is None:
                    leaves = self.doc.layers()
                    self.active_layer = leaves[-1] if leaves else None
                elif node is not self.active_layer:
                    self.active_layer = node
            self.emit("layers.changed")
            self.emit("frames.changed")
        self.emit("paths.changed")
        self.emit("history.changed")

    def history_labels(self):
        return self.history.labels()

    def history_goto(self, index):
        rect = self.history.goto(index, self.doc)
        self._after_history_step(rect if rect is not None else self.doc.bounds)
        return rect

    # ---- introspection ---------------------------------------------------

    def status(self):
        """A one-line summary. Handy for a status bar and for a self-test."""
        return {
            "backend": accel.BACKEND,
            "size": (self.doc.width, self.doc.height) if self.doc else None,
            "layers": len(self.doc.layers()) if self.doc else 0,
            "frames": len(self.doc.frames) if self.doc else 0,
            "history": len(self.history) if self.history else 0,
            "tool": self.tool_name,
            "indexed": self.doc.palette is not None if self.doc else False,
        }



# ---- action recording -----------------------------------------------------------
# The commands an Action may record and replay: menu-level operations whose
# arguments are plain data. Tool strokes are not among them (Photoshop
# records very few), and nothing outside this list can be invoked by an
# actions file, which is data.
RECORDABLE = (
    "apply_effect", "resize_image", "resize_canvas", "crop_to_selection", "flip_image",
    "rotate_image", "rotate_image_by", "content_aware_scale", "straighten",
    "fill_selection", "erase_selection", "inpaint_selection",
    "select_all", "deselect", "invert_selection", "grow_selection", "shrink_selection",
    "border_selection", "feather_selection", "round_selection", "remove_selection_holes",
    "add_layer", "duplicate_layer", "merge_down", "flatten", "flip_layer", "rotate_layer",
    "scale_layer", "offset_layer", "align_layer", "set_primary", "set_secondary",
    "add_layer_mask", "delete_layer_mask", "add_guide", "clear_guides", "slices_from_guides",
    "save_selection", "load_selection", "refine_selection", "select_sky",
)


def _copy_surface(surface):
    from ..engine.surface import Surface
    out = Surface(surface.width, surface.height, tuple(surface.planes), surface.authoritative,
                  surface.palette)
    for name in surface.authoritative:
        plane = surface.planes.get(name)
        if plane is not None:
            out.plane(name)[...] = plane
    out.content_bbox = surface.content_bbox
    return out


def _plain(v):
    """Arguments as JSON-friendly data (tuples become lists)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _tuples(v):
    """The reverse, for replay: lists of numbers become tuples (colours)."""
    if isinstance(v, dict):
        return {k: _tuples(x) for k, x in v.items()}
    if isinstance(v, list):
        if v and all(isinstance(x, (int, float)) for x in v):
            return tuple(v)
        return [_tuples(x) for x in v]
    return v


def _recorded(fn, name):
    import functools

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        depth = getattr(self, "_rec_depth", 0)
        if depth == 0 and getattr(self, "recording", None) is not None:
            # Layer and object arguments are not recordable data; an action
            # always works on whatever is active when it plays.
            if any(hasattr(a, "id") for a in args) or any(hasattr(a, "id") for a in kwargs.values()):
                pass
            else:
                self._record(name, args, kwargs)
        self._rec_depth = depth + 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._rec_depth = depth
    return wrapper


for _name in RECORDABLE:
    if hasattr(Controller, _name):
        setattr(Controller, _name, _recorded(getattr(Controller, _name), _name))


class NeedsIndexed(ValueError):
    """Saving to a format that stores palette indices, from a document that
    has none: the window asks which palette to convert a copy with."""

    def __init__(self, label):
        super().__init__("%s stores palette indices; convert the image to a palette to save it"
                         % label)
        self.label = label


def _covers(outer, inner):
    """Does rect `outer` contain all of rect `inner`?"""
    return (outer.x <= inner.x and outer.y <= inner.y
            and outer.x1 >= inner.x1 and outer.y1 >= inner.y1)
