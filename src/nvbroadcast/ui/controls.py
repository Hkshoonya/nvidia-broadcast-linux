# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Effect control widgets - toggles, sliders, mode selectors, and background picker."""

import os
from pathlib import Path
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Adw, GObject, Gio, GLib

from nvbroadcast.core.resources import find_bundled_backgrounds


class EffectToggle(Adw.ActionRow):
    """A toggle switch for enabling/disabling an effect."""

    __gsignals__ = {
        "toggled": (GObject.SignalFlags.RUN_FIRST, None, (bool,)),
    }

    def __init__(self, title: str, subtitle: str = "", available: bool = True):
        super().__init__(title=title, subtitle=subtitle)

        self._switch = Gtk.Switch()
        self._switch.set_valign(Gtk.Align.CENTER)
        self._switch.set_sensitive(available)
        self._switch.connect("notify::active", self._on_toggled)
        self.add_suffix(self._switch)
        self.set_activatable_widget(self._switch)

        if not available:
            self.set_subtitle("Not available")

    @property
    def active(self) -> bool:
        return self._switch.get_active()

    @active.setter
    def active(self, value: bool):
        self._switch.set_active(value)

    def set_available(self, available: bool, subtitle: str = ""):
        """Update availability state."""
        self._switch.set_sensitive(available)
        if subtitle:
            self.set_subtitle(subtitle)

    def _on_toggled(self, switch, _pspec):
        self.emit("toggled", switch.get_active())


class HotkeyRow(Adw.ActionRow):
    """A compact shortcut binding row with edit and clear commands."""

    __gsignals__ = {
        "edit-requested": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "clear-requested": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self, title: str):
        super().__init__(title=title)
        self._binding_label = Gtk.Label(label="Not set")
        self._binding_label.set_width_chars(8)
        self._binding_label.set_max_width_chars(24)
        self._binding_label.set_xalign(1)
        self._binding_label.set_ellipsize(3)
        self._binding_label.add_css_class("dim-label")
        self.add_suffix(self._binding_label)

        self._edit_button = Gtk.Button.new_from_icon_name("input-keyboard-symbolic")
        self._edit_button.set_size_request(36, 36)
        self._edit_button.set_valign(Gtk.Align.CENTER)
        self._edit_button.add_css_class("flat")
        self._edit_button.set_tooltip_text(f"Set {title} shortcut")
        self._edit_button.connect(
            "clicked",
            lambda _button: self.emit("edit-requested"),
        )
        self.add_suffix(self._edit_button)

        self._clear_button = Gtk.Button.new_from_icon_name("edit-clear-symbolic")
        self._clear_button.set_size_request(36, 36)
        self._clear_button.set_valign(Gtk.Align.CENTER)
        self._clear_button.add_css_class("flat")
        self._clear_button.set_tooltip_text(f"Clear {title} shortcut")
        self._clear_button.connect(
            "clicked",
            lambda _button: self.emit("clear-requested"),
        )
        self.add_suffix(self._clear_button)

    def set_binding(self, label: str) -> None:
        self._binding_label.set_text(label or "Not set")
        self._binding_label.set_tooltip_text(label or "Not set")
        self._clear_button.set_visible(bool(label))

    def set_inline_editable(self, editable: bool) -> None:
        self._edit_button.set_visible(editable)
        self._clear_button.set_visible(
            editable and self._binding_label.get_text() != "Not set"
        )


class EffectSlider(Gtk.Box):
    """A labeled slider for effect intensity."""

    __gsignals__ = {
        "value-changed": (GObject.SignalFlags.RUN_FIRST, None, (float,)),
    }

    def __init__(self, label: str, value: float = 0.7, min_val: float = 0.0, max_val: float = 1.0):
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.set_margin_start(16)
        self.set_margin_end(16)

        lbl = Gtk.Label(label=label)
        lbl.set_xalign(0)
        lbl.set_size_request(80, -1)
        self.append(lbl)

        self._scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, min_val, max_val, 0.05
        )
        self._scale.set_value(value)
        self._scale.set_hexpand(True)
        self._scale.set_draw_value(True)
        self._scale.set_value_pos(Gtk.PositionType.RIGHT)
        self._scale.connect("value-changed", self._on_changed)
        # Disable GtkRange's wheel input so ancestor scrollers handle axes,
        # modifiers and touchpad gestures. Snapshot once; retaining the observer
        # model would keep GTK's extra controller bookkeeping enabled.
        for controller in list(self._scale.observe_controllers()):
            if isinstance(controller, Gtk.EventControllerScroll):
                controller.set_propagation_phase(Gtk.PropagationPhase.NONE)
        self.append(self._scale)

    @property
    def value(self) -> float:
        return self._scale.get_value()

    def _on_changed(self, scale):
        self.emit("value-changed", scale.get_value())


class BackgroundModeSelector(Gtk.Box):
    """Selector for background mode: blur or replace."""

    __gsignals__ = {
        "mode-changed": (GObject.SignalFlags.RUN_FIRST, None, (str,)),
    }

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.set_margin_start(16)
        self.set_margin_end(16)

        lbl = Gtk.Label(label="Mode")
        lbl.set_xalign(0)
        lbl.set_size_request(80, -1)
        self.append(lbl)

        self._dropdown = Gtk.DropDown.new_from_strings(["Blur", "Replace with Image", "Remove (Green Screen)"])
        self._dropdown.set_hexpand(True)
        self._dropdown.connect("notify::selected", self._on_changed)
        self.append(self._dropdown)

    @property
    def mode(self) -> str:
        idx = self._dropdown.get_selected()
        if idx == 0:
            return "blur"
        elif idx == 1:
            return "replace"
        else:
            return "remove"

    def _on_changed(self, dropdown, _pspec):
        self.emit("mode-changed", self.mode)


class BackgroundImagePicker(Gtk.Box):
    """File chooser for selecting a custom background image."""

    __gsignals__ = {
        "image-selected": (GObject.SignalFlags.RUN_FIRST, None, (str,)),
    }

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.set_margin_start(16)
        self.set_margin_end(16)

        choice_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        lbl = Gtk.Label(label="Image")
        lbl.set_xalign(0)
        lbl.set_size_request(80, -1)
        choice_row.append(lbl)

        self._bundled_paths = find_bundled_backgrounds()
        self._bundled_model = ["Bundled examples"] + [
            self._background_label(path) for path in self._bundled_paths
        ]
        self._bundled_dropdown = Gtk.DropDown.new_from_strings(self._bundled_model)
        self._bundled_dropdown.set_hexpand(True)
        self._bundled_dropdown.set_selected(0)
        self._bundled_dropdown.connect("notify::selected", self._on_bundled_changed)
        choice_row.append(self._bundled_dropdown)
        self.append(choice_row)

        file_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._path_label = Gtk.Label(label="None selected")
        self._path_label.set_hexpand(True)
        self._path_label.set_xalign(0)
        self._path_label.set_ellipsize(3)  # PANGO_ELLIPSIZE_END
        self._path_label.set_opacity(0.7)
        file_row.append(self._path_label)

        btn = Gtk.Button(label="Browse")
        btn.connect("clicked", self._on_browse)
        file_row.append(btn)
        self.append(file_row)

        self._selected_path = ""
        self._native_chooser = None
        if self._bundled_paths:
            self.set_selected_path(str(self._bundled_paths[0]))

    @property
    def selected_path(self) -> str:
        return self._selected_path

    def ensure_default_selected(self) -> str:
        if self._selected_path:
            return self._selected_path
        if not self._bundled_paths:
            return ""
        path = str(self._bundled_paths[0])
        self.set_selected_path(path)
        return path

    def set_selected_path(self, path: str):
        self._selected_path = path
        self._path_label.set_text(os.path.basename(path))
        self._path_label.set_opacity(1.0)

        selected = 0
        try:
            candidate = Path(path).resolve()
        except Exception:
            candidate = None

        if candidate is not None:
            for idx, bundled in enumerate(self._bundled_paths, start=1):
                try:
                    if bundled.resolve() == candidate:
                        selected = idx
                        break
                except Exception:
                    continue

        if self._bundled_dropdown.get_selected() != selected:
            self._bundled_dropdown.set_selected(selected)

    def _background_label(self, path: Path) -> str:
        return path.stem.replace("_", " ").title()

    def _on_bundled_changed(self, dropdown, _pspec):
        idx = dropdown.get_selected()
        if idx <= 0:
            return
        path = str(self._bundled_paths[idx - 1])
        if path == self._selected_path:
            return
        self.set_selected_path(path)
        self.emit("image-selected", path)

    def _on_browse(self, button):
        """Open native file chooser dialog for image selection."""
        if self._native_chooser is not None:
            return
        window = self.get_root()
        title = "Select Background Image"

        # Image file filter
        img_filter = Gtk.FileFilter()
        img_filter.set_name("Images")
        img_filter.add_mime_type("image/png")
        img_filter.add_mime_type("image/jpeg")
        img_filter.add_mime_type("image/webp")
        img_filter.add_mime_type("image/bmp")
        img_filter.add_mime_type("image/tiff")
        img_filter.add_mime_type("image/svg+xml")
        all_filter = Gtk.FileFilter()
        all_filter.set_name("All Files")
        all_filter.add_pattern("*")

        # Start in previous directory or Pictures
        if self._selected_path:
            start_dir = Gio.File.new_for_path(os.path.dirname(self._selected_path))
        else:
            pictures = os.path.expanduser("~/Pictures")
            start_dir = Gio.File.new_for_path(pictures if os.path.isdir(pictures) else os.path.expanduser("~"))
        if hasattr(Gtk, "FileDialog"):
            dialog = Gtk.FileDialog()
            dialog.set_title(title)
            filters = Gio.ListStore.new(Gtk.FileFilter)
            filters.append(img_filter)
            filters.append(all_filter)
            dialog.set_filters(filters)
            dialog.set_default_filter(img_filter)
            dialog.set_initial_folder(start_dir)
            dialog.open(window, None, self._on_file_chosen)
            return

        chooser = Gtk.FileChooserNative.new(title, window, Gtk.FileChooserAction.OPEN, None, None)
        chooser.set_modal(True)
        chooser.add_filter(img_filter)
        chooser.add_filter(all_filter)
        chooser.set_filter(img_filter)
        try:
            chooser.set_current_folder(start_dir)
        except GLib.Error:
            pass  # Use the chooser's default if the saved folder is unavailable.
        chooser.connect("response", self._on_native_file_chosen)
        self._native_chooser = chooser
        chooser.show()

    def _on_file_chosen(self, dialog, result):
        try:
            self._apply_chosen_file(dialog.open_finish(result))
        except GLib.Error:
            pass  # User cancelled

    def _on_native_file_chosen(self, chooser, response):
        try:
            if response == Gtk.ResponseType.ACCEPT:
                self._apply_chosen_file(chooser.get_file())
        finally:
            chooser.destroy()
            self._native_chooser = None

    def _apply_chosen_file(self, gfile):
        path = gfile.get_path() if gfile else None
        if path:
            self.set_selected_path(path)
            self.emit("image-selected", path)
