# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Video preview widget using Gdk.Texture rendering."""

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gtk, Gdk


def _tally_lamp() -> Gtk.Box:
    lamp = Gtk.Box(valign=Gtk.Align.CENTER)
    lamp.add_css_class("tally")
    return lamp


class VideoPreview(Gtk.Box):
    """Widget that displays video frames as Gdk.Textures.

    Before the first frame it shows an off-air state instead of an empty
    panel; while broadcasting it marks the picture with an on-air tally.
    """

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.add_css_class("video-preview")

        self._picture = Gtk.Picture()
        self._picture.set_hexpand(True)
        self._picture.set_vexpand(True)
        self._picture.set_content_fit(Gtk.ContentFit.CONTAIN)

        overlay = Gtk.Overlay()
        overlay.set_hexpand(True)
        overlay.set_vexpand(True)
        overlay.set_child(self._picture)

        # Off air: centred lamp, state and what to do next.
        self._empty = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=4,
            halign=Gtk.Align.CENTER,
            valign=Gtk.Align.CENTER,
            can_target=False,
        )
        empty_state = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            halign=Gtk.Align.CENTER,
        )
        empty_state.append(_tally_lamp())
        empty_title = Gtk.Label(label="Off air")
        empty_title.add_css_class("preview-empty-title")
        empty_state.append(empty_title)
        self._empty.append(empty_state)
        empty_hint = Gtk.Label(label="Start Broadcast to see the processed camera here")
        empty_hint.add_css_class("preview-empty-hint")
        empty_hint.set_wrap(True)
        empty_hint.set_justify(Gtk.Justification.CENTER)
        self._empty.append(empty_hint)
        overlay.add_overlay(self._empty)

        # On air: small tally in the top-left corner of the picture.
        self._on_air = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            halign=Gtk.Align.START,
            valign=Gtk.Align.START,
            margin_start=12,
            margin_top=12,
            can_target=False,
            visible=False,
        )
        self._on_air.add_css_class("preview-on-air")
        on_air_lamp = _tally_lamp()
        on_air_lamp.add_css_class("on-air")
        self._on_air.append(on_air_lamp)
        self._on_air.append(Gtk.Label(label="On air"))
        overlay.add_overlay(self._on_air)

        self.append(overlay)

    def update_texture(self, texture: Gdk.Texture):
        """Update the displayed frame with a new texture."""
        self._picture.set_paintable(texture)
        if self._empty.get_visible():
            self._empty.set_visible(False)

    def set_on_air(self, on_air: bool):
        """Show the on-air tally while broadcasting; clear the last frame when
        the broadcast stops so a stale picture is not mistaken for live video."""
        self._on_air.set_visible(on_air)
        if not on_air:
            self._picture.set_paintable(None)
            self._empty.set_visible(True)
