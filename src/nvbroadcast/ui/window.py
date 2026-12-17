# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
# Original author: doczeus | AI Powered
#
"""Main window - NVIDIA Broadcast layout."""

import threading
import weakref
from pathlib import Path
from typing import NamedTuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Pango", "1.0")
from gi.repository import Gtk, Adw, Gio, GLib, Gdk, Pango

from nvbroadcast.audio.virtual_mic import flatpak_pulse_socket_requires_reopen
from nvbroadcast.contributors import app_credit_sections
from nvbroadcast.core.constants import APP_ID, APP_NAME, APP_SUBTITLE, VIRTUAL_CAM_DEVICE
from nvbroadcast.core.config import save_config
from nvbroadcast.core.gpu import detect_gpus, select_compute_gpu
from nvbroadcast.ui.video_preview import VideoPreview
from nvbroadcast.ui.controls import (
    EffectToggle,
    EffectSlider,
    BackgroundModeSelector,
    BackgroundImagePicker,
    HotkeyRow,
)
from nvbroadcast.ui.device_selector import DeviceSelector
from nvbroadcast.video.virtual_camera import (
    clear_camera_probe_cache, list_camera_devices, list_camera_modes,
    select_camera_mode,
    get_firefox_profiles, is_firefox_pipewire_disabled, set_firefox_pipewire,
)
from nvbroadcast.core.platform import IS_LINUX, IS_MACOS, running_in_flatpak, supports_tensorrt_python
from nvbroadcast.core.resources import find_app_icon
from nvbroadcast.core.recordings import recordings_directory, legacy_recordings_directory


# Keep project authorship and financial sponsorship separate.
_APP_SPONSORS = [
    "Mattsky — GitHub Sponsor https://github.com/Mattsky",
]

_CAMERA_REFRESH_RETRY_SECONDS = 3
_CAMERA_RETRY_STATUS = "No usable camera found. Retrying discovery..."
_RESOLUTION_LABELS = {
    (640, 360): "360p",
    (640, 480): "480p",
    (800, 600): "600p",
    (1024, 576): "576p",
    (960, 720): "720p 4:3",
    (1280, 720): "720p",
    (1280, 960): "960p",
    (1920, 1080): "1080p",
    (2560, 1440): "1440p",
    (3840, 2160): "4K",
}


class _CameraModeSnapshot(NamedTuple):
    width: int
    height: int
    fps: tuple[int, ...]


class _CameraCapabilitySnapshot(NamedTuple):
    device: str
    modes: tuple[_CameraModeSnapshot, ...]
    display_mode: tuple[int, int, int]


class _CameraRefreshSnapshot(NamedTuple):
    cameras: tuple[tuple[str, str], ...]
    capabilities: tuple[_CameraCapabilitySnapshot, ...]
    requested_mode: tuple[int, int, int]


def _probe_camera_refresh(
    requested_mode: tuple[int, int, int],
) -> _CameraRefreshSnapshot:
    """Collect immutable camera identities and capabilities off the GTK thread."""
    clear_camera_probe_cache()
    cameras = list_camera_devices()
    identities = tuple(
        (camera["name"], camera["device"])
        for camera in cameras
    )
    width, height, fps = requested_mode
    capabilities = []
    for _name, device in identities:
        probed_modes = list_camera_modes(device)
        modes = tuple(
            _CameraModeSnapshot(
                int(mode["width"]),
                int(mode["height"]),
                tuple(int(value) for value in mode["fps"]),
            )
            for mode in probed_modes
        )
        display_mode = requested_mode
        if modes:
            supported = select_camera_mode(device, width, height, fps)
            display_mode = (
                int(supported["width"]),
                int(supported["height"]),
                int(supported["fps"]),
            )
        capabilities.append(
            _CameraCapabilitySnapshot(device, modes, display_mode)
        )
    return _CameraRefreshSnapshot(
        identities,
        tuple(capabilities),
        requested_mode,
    )


def _supports_responsive_breakpoints(window):
    """Older supported libadwaita releases predate the 1.4 breakpoint API."""
    return all((
        hasattr(Adw, "Breakpoint"),
        hasattr(Adw, "BreakpointCondition"),
        hasattr(window, "add_breakpoint"),
        hasattr(window, "get_current_breakpoint"),
    ))


def _collapsible_card(
    title: str,
    content: Gtk.Widget,
    expanded: bool = True,
    on_toggled=None,
) -> tuple[Gtk.Box, Gtk.Revealer, Gtk.Image]:
    """Wrap a card in a collapsible container with a clickable header."""
    outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    outer.add_css_class("effect-card")

    # Header row: title + chevron
    header_btn = Gtk.Button()
    header_btn.add_css_class("card-header-btn")
    header_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    lbl = Gtk.Label(label=title, xalign=0, hexpand=True)
    lbl.add_css_class("card-title")
    header_box.append(lbl)
    chevron = Gtk.Image.new_from_icon_name(
        "pan-down-symbolic" if expanded else "pan-end-symbolic"
    )
    chevron.add_css_class("card-chevron")
    header_box.append(chevron)
    header_btn.set_child(header_box)
    outer.append(header_btn)

    # Content revealer
    revealer = Gtk.Revealer()
    revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
    revealer.set_transition_duration(200)
    revealer.set_reveal_child(expanded)
    revealer.set_child(content)
    outer.append(revealer)

    def _toggle(btn):
        visible = not revealer.get_reveal_child()
        revealer.set_reveal_child(visible)
        chevron.set_from_icon_name(
            "pan-down-symbolic" if visible else "pan-end-symbolic"
        )
        if on_toggled is not None:
            on_toggled(visible)

    header_btn.connect("clicked", _toggle)
    return outer, revealer, chevron


class NVBroadcastWindow(Adw.ApplicationWindow):
    """Layout: large preview on top, Camera | Audio sections below."""

    def __init__(self, app):
        super().__init__(application=app, title=APP_NAME)
        self.set_default_size(1280, 900)
        # Libadwaita breakpoints remove the inferred minimum size. Keep a
        # tested compact size that fits the controls and the folded sidebar.
        self._responsive_breakpoints = _supports_responsive_breakpoints(self)
        self.set_size_request(
            430 if self._responsive_breakpoints else 730,
            540 if self._responsive_breakpoints else 420,
        )
        self._app = app
        self._streaming = False
        self._installer = None
        self._install_pulse_id = 0
        self._pending_mode_key = ""
        self._mode_retry_in_flight = False
        self._mode_retry_generation = 0
        self._mode_retry_workers: dict[int, int] = {}
        self._mode_retry_request = None
        # Initial and later provider checks run through the app's worker.
        self._mode_availability_ready = False
        self._mode_availability_gpu = max(0, int(app.config.compute_gpu))
        self._mode_availability_snapshot = None
        self._pending_meeting_start = False
        self._shown_advisories: set[str] = set()
        self._updating_hotkeys = False
        self._card_revealers: dict[str, Gtk.Revealer] = {}
        self._card_chevrons: dict[str, Gtk.Image] = {}
        self._card_defaults: dict[str, bool] = {}
        self._active_section = "camera"
        self._compact_controls = False
        self._switching_section = False
        self._profile_name = "Default"
        self._meeting_button_state = "idle"
        self._layout_reconcile_pending = False
        self._tiny_preview_active = False
        self._preview_auto_hidden = False
        self._applying_auto_preview = False
        self._update_full_label = "Update Available"
        self._camera_refresh_source_id = 0
        self._camera_refresh_generation = 0
        self._camera_refresh_in_flight = False
        self._camera_refresh_pending_reason: str | None = None
        self._camera_refresh_mapped = False
        self._camera_refresh_shutdown = False
        self._build_ui()
        self.connect("map", self._on_camera_refresh_mapped)
        self.connect("unmap", self._on_camera_refresh_unmapped)

    def _set_profile_name(self, name: str) -> None:
        self._profile_name = name
        self._profile_text.set_text(
            name if getattr(self, "_compact_controls", False)
            else f"Profile: {name}"
        )
        self._profile_btn.set_tooltip_text(f"Current profile: {name}. Switch profile")

    def _card_expanded(self, key: str, default: bool) -> bool:
        value = self._app.config.ui_card_expanded.get(key)
        return default if value is None else bool(value)

    def _set_card_expanded(self, key: str, expanded: bool, persist: bool = False) -> None:
        revealer = self._card_revealers.get(key)
        if revealer is not None:
            revealer.set_reveal_child(expanded)
        chevron = self._card_chevrons.get(key)
        if chevron is not None:
            chevron.set_from_icon_name(
                "pan-down-symbolic" if expanded else "pan-end-symbolic"
            )
        if persist:
            self._app.config.ui_card_expanded[key] = expanded
            save_config(self._app.config)

    def _sync_card_states(self, config) -> None:
        for key, default in self._card_defaults.items():
            expanded = bool(config.ui_card_expanded.get(key, default))
            self._set_card_expanded(key, expanded, persist=False)

    def _build_collapsible_card(
        self,
        key: str,
        title: str,
        content: Gtk.Widget,
        expanded: bool = True,
    ) -> Gtk.Box:
        self._card_defaults[key] = expanded
        card, revealer, chevron = _collapsible_card(
            title,
            content,
            expanded=self._card_expanded(key, expanded),
            on_toggled=lambda visible, card_key=key: self._set_card_expanded(
                card_key, visible, persist=True
            ),
        )
        self._card_revealers[key] = revealer
        self._card_chevrons[key] = chevron
        return card

    def _build_ui(self):
        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)

        # Header
        header = Adw.HeaderBar()
        header.add_css_class("flat")
        title_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.CENTER)
        title_lbl = Gtk.Label(label=APP_NAME)
        title_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        title_lbl.set_max_width_chars(12)
        title_lbl.add_css_class("app-title")
        title_box.append(title_lbl)
        sub_lbl = Gtk.Label(label=APP_SUBTITLE)
        sub_lbl.add_css_class("app-subtitle")
        title_box.append(sub_lbl)
        title_box.set_tooltip_text(f"{APP_NAME} — {APP_SUBTITLE}")
        self._subtitle_label = sub_lbl
        header.set_title_widget(title_box)

        self._stream_btn = Gtk.Button(label="Start Broadcast")
        self._stream_btn.add_css_class("suggested-action")
        self._stream_btn.connect("clicked", self._on_stream_toggle)
        header.pack_end(self._stream_btn)

        # Meeting button (recording + transcription)
        self._meeting_btn = Gtk.Button(label="Start Meeting")
        self._meeting_btn.add_css_class("recording-btn")
        self._meeting_btn.add_css_class("idle")
        self._meeting_btn.set_tooltip_text("Record + transcribe meeting")
        self._meeting_btn.connect("clicked", self._on_meeting_toggle)

        self._notes_sidebar_btn = Gtk.ToggleButton(label="Meeting Notes")
        self._notes_sidebar_btn.add_css_class("flat")
        self._notes_sidebar_btn.set_tooltip_text("Show or hide live transcript and meeting history")
        self._notes_sidebar_btn.connect("toggled", self._on_meeting_sidebar_toggled)

        # Record button (video only)
        self._record_btn = Gtk.Button(label="Rec")
        self._record_btn.add_css_class("recording-btn")
        self._record_btn.add_css_class("idle")
        self._record_btn.set_tooltip_text("Record to MP4")
        self._record_btn.connect("clicked", self._on_record_toggle)

        # Profile selector
        self._profile_btn = Gtk.MenuButton()
        profile_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self._profile_text = Gtk.Label()
        self._profile_text.set_ellipsize(Pango.EllipsizeMode.END)
        self._profile_text.set_max_width_chars(15)
        profile_content.append(self._profile_text)
        profile_content.append(Gtk.Image.new_from_icon_name("pan-down-symbolic"))
        self._profile_btn.set_child(profile_content)
        self._set_profile_name("Default")
        self._profile_popover = Gtk.Popover()
        self._profile_popover_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._profile_popover_box.set_margin_top(8)
        self._profile_popover_box.set_margin_bottom(8)
        self._profile_popover_box.set_margin_start(8)
        self._profile_popover_box.set_margin_end(8)
        self._profile_popover.set_child(self._profile_popover_box)
        self._rebuild_profile_popover()
        self._profile_btn.set_popover(self._profile_popover)
        header.pack_start(self._profile_btn)

        # Quit button
        quit_btn = Gtk.Button(icon_name="application-exit-symbolic",
                              tooltip_text="Quit NVIDIA Broadcast")
        quit_btn.connect("clicked", lambda _: self._app.quit())
        header.pack_end(quit_btn)

        # About button
        about_btn = Gtk.Button(icon_name="help-about-symbolic",
                               tooltip_text="About")
        about_btn.connect("clicked", self._show_about)
        header.pack_end(about_btn)

        self._update_url = ""
        self._update_btn = Gtk.Button(label="Update Available")
        self._update_btn.add_css_class("suggested-action")
        self._update_btn.set_visible(False)
        self._update_btn.set_tooltip_text("Open the recommended upgrade target")
        self._update_btn.connect("clicked", self._open_update_release)

        gpu_btn = Gtk.MenuButton(icon_name="applications-graphics-symbolic",
                                 tooltip_text="GPU Information")
        self._gpu_popover = Gtk.Popover()
        self._gpu_label = Gtk.Label()
        self._gpu_label.add_css_class("gpu-label")
        self._gpu_label.set_margin_top(8)
        self._gpu_label.set_margin_bottom(8)
        self._gpu_label.set_margin_start(12)
        self._gpu_label.set_margin_end(12)
        self._gpu_popover.set_child(self._gpu_label)
        gpu_btn.set_popover(self._gpu_popover)
        header.pack_start(gpu_btn)
        # Keep the desktop header intact. On a narrow window the secondary
        # icons move into one menu, leaving the profile and broadcast action
        # at readable sizes instead of imposing the desktop header's width.
        compact_menu = Gtk.MenuButton(
            icon_name="open-menu-symbolic", tooltip_text="More options"
        )
        compact_menu.set_visible(False)
        compact_popover = Gtk.Popover()
        compact_items = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        compact_items.set_margin_top(10)
        compact_items.set_margin_bottom(10)
        compact_items.set_margin_start(10)
        compact_items.set_margin_end(10)
        self._compact_gpu_label = Gtk.Label(xalign=0)
        self._compact_gpu_label.add_css_class("gpu-label")
        self._compact_gpu_label.set_wrap(True)
        self._compact_gpu_label.set_max_width_chars(32)
        compact_items.append(self._compact_gpu_label)
        compact_items.append(Gtk.Separator())
        compact_about = Gtk.Button(label="About")
        def show_compact_about(button):
            compact_popover.popdown()
            self._show_about(button)
        compact_about.connect("clicked", show_compact_about)
        compact_items.append(compact_about)
        compact_quit = Gtk.Button(label="Quit")
        compact_quit.connect("clicked", lambda _: self._app.quit())
        compact_items.append(compact_quit)
        compact_popover.set_child(compact_items)
        compact_menu.set_popover(compact_popover)
        self._compact_menu = compact_menu
        self._compact_popover = compact_popover
        header.pack_end(compact_menu)

        self._update_gpu_info()
        main_box.append(header)

        # Keep secondary actions in the existing row on desktop. The primary
        # broadcast button gets its own row on compact screens; update status
        # gets a separate row only when present, so neither widens the window.
        header_actions = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        header_actions.set_margin_start(16)
        header_actions.set_margin_end(16)
        header_actions.set_margin_top(4)
        header_actions.set_margin_bottom(4)
        compact_stream_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        compact_stream_row.set_halign(Gtk.Align.END)
        compact_stream_row.set_visible(False)
        header_actions.append(compact_stream_row)
        secondary_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        secondary_actions.set_halign(Gtk.Align.END)
        secondary_actions.append(self._record_btn)
        secondary_actions.append(self._notes_sidebar_btn)
        secondary_actions.append(self._meeting_btn)
        header_actions.append(secondary_actions)
        update_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        update_row.set_halign(Gtk.Align.END)
        update_row.set_visible(False)
        update_row.append(self._update_btn)
        self._update_btn.connect(
            "notify::visible",
            lambda button, _pspec: update_row.set_visible(button.get_visible()),
        )
        header_actions.append(update_row)
        main_box.append(header_actions)

        paned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        self._preview_paned = paned
        self._responsive_preview_position = 450
        self._preview_restore_position = 450
        paned.set_vexpand(True)
        paned.set_shrink_start_child(True)
        paned.set_shrink_end_child(False)
        paned.set_resize_start_child(True)
        paned.set_resize_end_child(True)

        # Top: Preview + controls bar
        preview_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)

        preview_frame = Gtk.Frame()
        preview_frame.set_margin_start(16)
        preview_frame.set_margin_end(16)
        preview_frame.set_margin_top(8)
        self._preview = VideoPreview()
        self._preview.set_vexpand(True)
        self._preview.set_size_request(-1, 160)
        preview_frame.set_child(self._preview)
        self._preview_frame = preview_frame
        preview_box.append(preview_frame)

        # Preview controls bar
        preview_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        preview_bar.set_hexpand(True)
        preview_bar.set_margin_start(16)
        preview_bar.set_margin_end(16)
        preview_bar.set_margin_top(2)
        self._settings_open = False
        self._settings_btn = Gtk.ToggleButton()
        self._settings_btn.set_child(Adw.ButtonContent(
            icon_name="emblem-system-symbolic", label="Settings",
        ))
        self._settings_btn.add_css_class("flat")
        self._settings_btn.set_tooltip_text("Show all camera and audio settings")
        self._settings_btn.connect("toggled", self._on_settings_toggled)
        preview_bar.append(self._settings_btn)
        preview_bar.append(Gtk.Box(hexpand=True))

        self._freeze_btn = Gtk.ToggleButton(label="Pause View")
        self._freeze_btn.set_tooltip_text("Freeze/resume camera preview")
        self._freeze_btn.add_css_class("flat")
        self._freeze_btn.connect("toggled", self._on_freeze_toggled)
        self._preview_frozen = False
        preview_bar.append(self._freeze_btn)

        self._hide_btn = Gtk.ToggleButton(label="Hide Preview")
        self._hide_btn.set_tooltip_text("Show/hide camera preview")
        self._hide_btn.add_css_class("flat")
        self._hide_btn.connect("toggled", self._on_hide_toggled)
        preview_bar.append(self._hide_btn)

        preview_box.append(preview_bar)
        paned.set_start_child(preview_box)

        # Bottom: Scrollable controls
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)

        # Desktop keeps both sections in columns. At compact widths, switch
        # directly between Camera and Audio instead of scrolling past every
        # Camera card to reach the first Audio control.
        controls = Gtk.FlowBox()
        controls.set_selection_mode(Gtk.SelectionMode.NONE)
        controls.set_min_children_per_line(1)
        controls.set_max_children_per_line(2)
        controls.set_column_spacing(16)
        controls.set_row_spacing(16)
        controls.set_margin_start(16)
        controls.set_margin_end(16)
        controls.set_margin_top(12)
        controls.set_margin_bottom(8)
        self._controls_flow = controls

        # Every card is built once for the Settings page. The controls used
        # during a call are then moved out of those cards onto the main page,
        # so each widget keeps a single owner and its existing handlers.
        cam_settings = self._build_camera_section()
        aud_settings = self._build_audio_section()
        cam = self._build_quick_camera_section()
        cam.set_hexpand(True)
        controls.append(cam)
        aud = self._build_quick_audio_section()
        aud.set_hexpand(True)
        controls.append(aud)
        self._camera_flow_child = controls.get_child_at_index(0)
        self._audio_flow_child = controls.get_child_at_index(1)
        self._camera_flow_child.set_focusable(False)
        self._audio_flow_child.set_focusable(False)
        self._camera_flow_child.set_hexpand(True)
        self._audio_flow_child.set_hexpand(True)

        scroll.set_child(controls)
        self._controls_scroll = scroll
        section_nav = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        section_nav.set_homogeneous(True)
        section_nav.set_margin_start(16)
        section_nav.set_margin_end(16)
        section_nav.set_margin_top(6)
        section_nav.set_margin_bottom(2)
        self._camera_section_btn = Gtk.ToggleButton(label="Camera")
        self._camera_section_btn.add_css_class("section-tab")
        self._camera_section_btn.set_active(True)
        self._camera_section_btn.connect(
            "toggled", self._on_section_selected, "camera"
        )
        section_nav.append(self._camera_section_btn)
        self._audio_section_btn = Gtk.ToggleButton(label="Audio")
        self._audio_section_btn.add_css_class("section-tab")
        self._audio_section_btn.set_group(self._camera_section_btn)
        self._audio_section_btn.connect(
            "toggled", self._on_section_selected, "audio"
        )
        section_nav.append(self._audio_section_btn)
        section_nav.set_visible(False)
        self._section_nav = section_nav
        controls_pane = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        controls_pane.append(section_nav)
        controls_pane.append(scroll)

        # Settings page: the full cards, in place of the main controls while
        # the preview stays visible above for live tuning.
        settings_flow = Gtk.FlowBox()
        settings_flow.set_selection_mode(Gtk.SelectionMode.NONE)
        settings_flow.set_min_children_per_line(1)
        settings_flow.set_max_children_per_line(2)
        settings_flow.set_column_spacing(16)
        settings_flow.set_row_spacing(16)
        settings_flow.set_margin_start(16)
        settings_flow.set_margin_end(16)
        settings_flow.set_margin_top(12)
        settings_flow.set_margin_bottom(8)
        for section in (cam_settings, aud_settings):
            section.set_hexpand(True)
            settings_flow.append(section)
        for index in (0, 1):
            child = settings_flow.get_child_at_index(index)
            child.set_focusable(False)
            child.set_hexpand(True)
        self._settings_flow = settings_flow
        settings_scroll = Gtk.ScrolledWindow()
        settings_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        settings_scroll.set_vexpand(True)
        settings_scroll.set_child(settings_flow)
        settings_scroll.set_visible(False)
        self._settings_scroll = settings_scroll
        controls_pane.append(settings_scroll)
        paned.set_end_child(controls_pane)

        paned.set_position(450)
        # These regions are mutually exclusive, so a resize cannot leave an
        # old header state or divider position active. Portrait and short
        # windows reserve space for controls; wide landscape keeps the large
        # desktop preview and the user can still drag the divider in any mode.
        layout_regions = (
            ("max-width: 960sp and min-height: 701px", True, 300),
            (
                "min-width: 960sp and min-height: 701px "
                "and max-aspect-ratio: 4/3", False, 300,
            ),
            ("max-height: 700px and min-width: 960sp", False, 220),
            (
                "min-height: 601px and max-height: 700px "
                "and max-width: 960sp", True, 220,
            ),
            ("max-height: 600px and max-width: 960sp", True, 160),
        )
        breakpoints = []
        if self._responsive_breakpoints:
            for condition, compact, preview_position in layout_regions:
                breakpoint = Adw.Breakpoint.new(Adw.BreakpointCondition.parse(condition))
                self.add_breakpoint(breakpoint)
                breakpoints.append((breakpoint, compact, preview_position))
        self._meeting_sidebar = self._build_meeting_sidebar()
        # Flap folds the notes over the content below their combined minimum
        # width and remains available on older libadwaita installations.
        self._body_flap = Adw.Flap()
        self._body_flap.set_content(paned)
        self._body_flap.set_flap(self._meeting_sidebar)
        self._body_flap.set_flap_position(Gtk.PackType.END)
        self._body_flap.set_fold_policy(Adw.FlapFoldPolicy.AUTO)
        self._body_flap.set_fold_threshold_policy(Adw.FoldThresholdPolicy.MINIMUM)
        self._body_flap.set_locked(True)
        self._body_flap.set_modal(True)
        self._body_flap.set_reveal_flap(False)
        self._body_flap.connect("notify::reveal-flap", self._sync_meeting_flap_state)
        self._body_flap.connect("notify::folded", self._sync_meeting_flap_state)
        main_box.append(self._body_flap)

        footer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        self._install_revealer = Gtk.Revealer()
        self._install_revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_UP)
        self._install_revealer.set_transition_duration(180)
        self._install_revealer.set_reveal_child(False)

        install_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        install_box.add_css_class("status-bar")
        install_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        install_text.set_hexpand(True)

        self._install_title = Gtk.Label(label="")
        self._install_title.set_xalign(0)
        self._install_title.add_css_class("device-label")
        install_text.append(self._install_title)

        self._install_detail = Gtk.Label(label="")
        self._install_detail.set_xalign(0)
        self._install_detail.set_wrap(True)
        self._install_detail.set_ellipsize(3)
        install_text.append(self._install_detail)
        install_box.append(install_text)

        self._install_progress = Gtk.ProgressBar()
        self._install_progress.set_hexpand(True)
        install_box.append(self._install_progress)

        self._install_close_btn = Gtk.Button(label="Dismiss")
        self._install_close_btn.add_css_class("flat")
        self._install_close_btn.set_sensitive(False)
        self._install_close_btn.connect("clicked", self._dismiss_install_banner)
        install_box.append(self._install_close_btn)

        self._install_revealer.set_child(install_box)
        footer_box.append(self._install_revealer)

        status_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        status_box.add_css_class("status-bar")

        # Studio tally: grey "Off air", red "On air" while broadcasting.
        tally_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._tally_lamp = Gtk.Box(valign=Gtk.Align.CENTER)
        self._tally_lamp.add_css_class("tally")
        tally_box.append(self._tally_lamp)
        self._tally_label = Gtk.Label(label="Off air")
        self._tally_label.add_css_class("tally-label")
        tally_box.append(self._tally_label)
        status_box.append(tally_box)
        # Every start/stop path sets the broadcast button label, so the tally
        # follows the label instead of each of those paths.
        self._stream_btn.connect("notify::label", self._sync_tally)

        self._status_bar = Gtk.Label(label="Ready")
        self._status_bar.set_xalign(0)
        self._status_bar.set_hexpand(True)
        self._status_bar.set_ellipsize(3)
        status_box.append(self._status_bar)

        self._recordings_menu = Gtk.MenuButton(icon_name="folder-open-symbolic")
        self._recordings_menu.add_css_class("recordings-menu")
        self._recordings_menu.add_css_class("flat")
        self._recordings_menu.set_tooltip_text("Recordings — open saved files and folder")
        self._recordings_menu.set_popover(self._build_recordings_popover())
        status_box.append(self._recordings_menu)

        self._perf_label = Gtk.Label(label="")
        self._perf_label.add_css_class("status-gpu")
        # Live GPU/VRAM text can be wider than the compact window. Allow the
        # label to give that space back instead of making every row overflow;
        # the tooltip below retains the complete reading.
        self._perf_label.set_ellipsize(Pango.EllipsizeMode.END)
        status_box.append(self._perf_label)

        credit = Gtk.Label(label="by doczeus")
        credit.add_css_class("app-subtitle")
        status_box.append(credit)

        footer_box.append(status_box)
        main_box.append(footer_box)

        def _update_perf():
            if self.get_mapped():
                pm = self._app.perf_monitor
                status = pm.format_status()
                self._perf_label.set_text(status)
                self._perf_label.set_tooltip_text(status or None)
                self._refresh_eye_contact_status()
                self._refresh_flatpak_pulse_note()
            return True
        GLib.timeout_add_seconds(1, _update_perf)

        self.set_content(main_box)

        # Reconcile from libadwaita's current breakpoint. The callbacks do
        # not infer state from apply/unapply order, so a late unapply cannot
        # restore an obsolete header or divider state during resizing.
        def apply_layout():
            current = self.get_current_breakpoint()
            compact, preview_position = next(
                (
                    (compact, preview_position)
                    for breakpoint, compact, preview_position in breakpoints
                    if breakpoint == current
                ),
                (False, 450),
            )
            self._set_compact_header(
                compact, header, compact_stream_row, secondary_actions,
                gpu_btn, about_btn, quit_btn, compact_menu,
            )
            self._set_compact_sections(compact)
            # The tiny-preview transition may toggle the hide button while
            # the compact flag is changing. Refresh once more after the
            # section state is settled so its short label cannot be replaced
            # by the desktop label during that signal batch.
            self._refresh_freeze_button_label(compact)
            self._refresh_hide_button_label(compact)
            tiny_preview = compact and preview_position == 160
            self._preview.set_size_request(-1, 100 if tiny_preview else 160)
            if tiny_preview:
                self._preview.add_css_class("compact-tiny")
            else:
                self._preview.remove_css_class("compact-tiny")
            if preview_position != self._responsive_preview_position:
                self._preview_restore_position = preview_position
            self._responsive_preview_position = preview_position
            self._set_tiny_preview(tiny_preview)
            paned.set_position(40 if self._hide_btn.get_active() else preview_position)

        def reconcile_layout(*_args):
            apply_layout()
            if self._layout_reconcile_pending:
                return
            # Apply/unapply may run before the selected breakpoint changes.
            # Re-read it after the signal batch so the final resize cannot
            # retain the previous divider position.
            self._layout_reconcile_pending = True

            def after_signal_batch():
                self._layout_reconcile_pending = False
                apply_layout()
                return GLib.SOURCE_REMOVE

            GLib.idle_add(after_signal_batch)

        if self._responsive_breakpoints:
            self.connect("notify::current-breakpoint", reconcile_layout)
            self.connect("map", reconcile_layout)
            for breakpoint, _compact, _position in breakpoints:
                breakpoint.connect("apply", reconcile_layout)
                breakpoint.connect("unapply", reconcile_layout)

    def _set_tiny_preview(self, tiny):
        if tiny == self._tiny_preview_active:
            return
        self._tiny_preview_active = tiny
        if tiny and not self._hide_btn.get_active():
            # A short window needs the first selector more than a 100px video
            # thumbnail. The visible Show Preview control lets users opt in.
            self._applying_auto_preview = True
            try:
                self._hide_btn.set_active(True)
            finally:
                self._applying_auto_preview = False
            self._preview_auto_hidden = True
        elif not tiny and self._preview_auto_hidden:
            self._applying_auto_preview = True
            try:
                self._hide_btn.set_active(False)
            finally:
                self._applying_auto_preview = False
            self._preview_auto_hidden = False

    def _set_compact_header(
        self, compact, header, stream_row, secondary_actions,
        gpu_btn, about_btn, quit_btn, menu_btn
    ):
        if compact and self._stream_btn.get_parent() is not stream_row:
            header.remove(self._stream_btn)
            stream_row.append(self._stream_btn)
        elif not compact and self._stream_btn.get_parent() is stream_row:
            stream_row.remove(self._stream_btn)
            header.pack_end(self._stream_btn)
        stream_row.set_visible(compact)
        stream_row.set_halign(Gtk.Align.FILL if compact else Gtk.Align.END)
        self._stream_btn.set_hexpand(compact)
        secondary_actions.set_halign(Gtk.Align.FILL if compact else Gtk.Align.END)
        self._notes_sidebar_btn.set_label("Notes" if compact else "Meeting Notes")
        self._subtitle_label.set_visible(not compact)
        self._profile_text.set_text(
            self._profile_name if compact else f"Profile: {self._profile_name}"
        )
        self._refresh_update_button_label(compact)
        self._refresh_meeting_button_label(compact)
        for button in (
            self._record_btn, self._notes_sidebar_btn, self._meeting_btn
        ):
            # Let the compact row use each button's natural width. Expanding
            # all three buttons makes their combined minimum exceed the
            # 430px content target under newer GTK font metrics, clipping the
            # right edge of the Meeting action on a portrait window.
            button.set_hexpand(False)
        self._refresh_freeze_button_label(compact)
        self._refresh_hide_button_label(compact)
        for button in (gpu_btn, about_btn, quit_btn):
            button.set_visible(not compact)
        menu_btn.set_visible(compact)

    def _refresh_freeze_button_label(self, compact=None):
        if compact is None:
            compact = self._compact_controls
        self._freeze_btn.set_label(
            ("Resume" if self._preview_frozen else "Pause")
            if compact
            else ("Resume View" if self._preview_frozen else "Pause View")
        )

    def _refresh_hide_button_label(self, compact=None):
        # Keep the action name explicit even in compact mode; the companion
        # Pause button uses the short label when space is tight, leaving this
        # primary control unambiguous and still inside the preview bar.
        self._hide_btn.set_label(
            "Show Preview" if self._hide_btn.get_active() else "Hide Preview"
        )

    def _refresh_meeting_button_label(self, compact):
        labels = {
            "idle": ("Start Meeting", "Meeting", "Start meeting recording and transcription"),
            "active": ("End Meeting", "End", "End meeting and save the transcript"),
            "finalizing": ("Finalizing...", "Saving", "Saving meeting transcript"),
        }
        full, short, description = labels[self._meeting_button_state]
        self._meeting_btn.set_label(short if compact else full)
        self._meeting_btn.set_tooltip_text(description)
        self._meeting_btn.update_property(
            [Gtk.AccessibleProperty.LABEL], [description]
        )

    def _set_meeting_button_state(self, state):
        self._meeting_button_state = state
        self._refresh_meeting_button_label(self._compact_controls)

    def _refresh_update_button_label(self, compact):
        self._update_btn.set_label("Update" if compact else self._update_full_label)
        self._update_btn.update_property(
            [Gtk.AccessibleProperty.LABEL], [self._update_full_label]
        )

    def _set_compact_sections(self, compact):
        previous_focus = self.get_focus()
        entering_compact = compact and not self._compact_controls
        if compact and not self._compact_controls:
            if previous_focus is not None and previous_focus.is_ancestor(
                self._audio_flow_child
            ):
                self._active_section = "audio"
            elif previous_focus is not None and previous_focus.is_ancestor(
                self._camera_flow_child
            ):
                self._active_section = "camera"
        self._compact_controls = compact
        self._controls_flow.set_margin_start(4 if compact else 16)
        self._controls_flow.set_margin_end(4 if compact else 16)
        self._controls_flow.set_min_children_per_line(1 if compact else 2)
        self._controls_flow.set_max_children_per_line(1 if compact else 2)
        # A hidden Audio child can still contribute its natural width to a
        # homogeneous FlowBox on newer GTK. Compact mode shows one section at
        # a time, so avoid homogeneous measurement there and let the active
        # section use the available row width.
        self._controls_flow.set_homogeneous(False)
        self._switching_section = True
        try:
            self._camera_section_btn.set_active(self._active_section == "camera")
            self._audio_section_btn.set_active(self._active_section == "audio")
        finally:
            self._switching_section = False
        self._section_nav.set_visible(compact and not self._settings_open)
        self._settings_flow.set_margin_start(4 if compact else 16)
        self._settings_flow.set_margin_end(4 if compact else 16)
        self._settings_flow.set_min_children_per_line(1 if compact else 2)
        self._settings_flow.set_max_children_per_line(1 if compact else 2)
        self._camera_flow_child.set_visible(
            not compact or self._active_section == "camera"
        )
        self._audio_flow_child.set_visible(
            not compact or self._active_section == "audio"
        )
        if entering_compact and previous_focus is not None:
            selected_child = (
                self._audio_flow_child if self._active_section == "audio"
                else self._camera_flow_child
            )
            if previous_focus.is_ancestor(selected_child):
                # The section tab remains visible through reallocation and
                # gives keyboard users a direct next stop in their section.
                selected_tab = (
                    self._audio_section_btn if self._active_section == "audio"
                    else self._camera_section_btn
                )
                selected_tab.grab_focus()

    def _on_section_selected(self, button, section):
        if self._switching_section or not button.get_active():
            return
        self._active_section = section
        if self._compact_controls:
            self._set_compact_sections(True)
            self._controls_scroll.get_vadjustment().set_value(0)

    def _on_settings_toggled(self, button):
        self._settings_open = button.get_active()
        self._controls_scroll.set_visible(not self._settings_open)
        self._settings_scroll.set_visible(self._settings_open)
        self._section_nav.set_visible(
            self._compact_controls and not self._settings_open
        )
        scroll = self._settings_scroll if self._settings_open else self._controls_scroll
        scroll.get_vadjustment().set_value(0)
        button.set_tooltip_text(
            "Back to the main controls" if self._settings_open
            else "Show all camera and audio settings"
        )

    @staticmethod
    def _quick_section(title: str, widgets) -> Gtk.Widget:
        """A main-page section: a label and one card holding existing rows."""
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        hdr = Gtk.Label(label=title)
        hdr.add_css_class("section-header")
        hdr.set_xalign(0)
        box.append(hdr)
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        card.add_css_class("effect-card")
        card.add_css_class("quick-card")
        for widget in widgets:
            if widget is None:
                continue
            parent = widget.get_parent()
            if parent is not None:
                parent.remove(widget)
            card.append(widget)
        box.append(card)
        return box

    def _build_quick_camera_section(self) -> Gtk.Widget:
        return self._quick_section("Camera", (
            self._camera_selector.get_parent(),  # source + refresh
            self._bg_toggle,
            self._bg_mode,
            self._autoframe_toggle,
            self._eye_contact_toggle,
            self._relighting_toggle,
            self._beauty_toggle,
        ))

    def _build_quick_audio_section(self) -> Gtk.Widget:
        return self._quick_section("Audio", (
            self._mic_selector,
            self._audio_note,
            self._vu_meter.get_parent(),  # level meter row
            self._noise_toggle,
            self._vfx_toggle,
            self._speaker_toggle,
        ))

    def _build_camera_section(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)

        hdr = Gtk.Label(label="Camera")
        hdr.add_css_class("section-header")
        hdr.set_xalign(0)
        box.append(hdr)

        # Input settings in a compact card
        input_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)

        camera_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self._camera_selector = DeviceSelector("Source")
        self._camera_selector.set_hexpand(True)
        self._camera_selector.connect("device-changed", self._on_camera_changed)
        camera_row.append(self._camera_selector)
        self._camera_refresh_btn = Gtk.Button(
            icon_name="view-refresh-symbolic",
            tooltip_text="Refresh cameras",
        )
        self._camera_refresh_btn.add_css_class("flat")
        self._camera_refresh_btn.connect("clicked", self._on_camera_refresh_clicked)
        camera_row.append(self._camera_refresh_btn)
        input_card.append(camera_row)

        # Query camera capabilities
        cam_device = self._app.config.video.camera_device
        self._camera_modes = list_camera_modes(cam_device)
        self._updating_ui = False  # Guard against signal cascades

        # Resolution selector (from camera capabilities)
        self._res_selector = DeviceSelector("Resolution")
        res_devices = self._camera_resolution_devices()
        self._res_selector.set_devices(res_devices)
        # Select current resolution
        current_res = f"{self._app.config.video.width}x{self._app.config.video.height}"
        self._res_selector.set_selected_device(current_res)
        self._res_selector.connect("device-changed", self._on_resolution_changed)
        input_card.append(self._res_selector)

        self._format_selector = DeviceSelector("Format")
        self._format_selector.set_devices([
            {"name": "YUY2 — Chrome, Edge, Zoom, Discord, Meet", "device": "YUY2"},
            {"name": "I420 — Firefox, Teams, WebRTC (most compatible)", "device": "I420"},
            {"name": "NV12 — OBS, VLC, GStreamer apps", "device": "NV12"},
        ])
        self._format_selector.connect("device-changed", self._on_format_changed)
        input_card.append(self._format_selector)

        self._vcam_entry = None
        if IS_LINUX:
            vcam_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            vcam_label = Gtk.Label(label="Output")
            vcam_label.set_xalign(0)
            vcam_label.add_css_class("field-label")
            vcam_row.append(vcam_label)
            self._vcam_entry = Gtk.Entry()
            self._vcam_entry.set_hexpand(True)
            self._vcam_entry.set_placeholder_text(VIRTUAL_CAM_DEVICE)
            self._vcam_entry.set_text(self._app.config.video.vcam_device)
            self._vcam_entry.set_tooltip_text("Virtual camera device path")
            self._vcam_entry.connect("activate", self._on_vcam_device_activate)
            vcam_focus = Gtk.EventControllerFocus()
            vcam_focus.connect("leave", self._on_vcam_device_focus_leave)
            self._vcam_entry.add_controller(vcam_focus)
            vcam_row.append(self._vcam_entry)
            input_card.append(vcam_row)

        # Firefox compatibility toggle (only shown if Firefox is installed)
        if get_firefox_profiles():
            self._firefox_toggle = EffectToggle(
                "Firefox Mode", "Auto-configure Firefox for virtual camera"
            )
            pw_disabled = is_firefox_pipewire_disabled()
            self._firefox_toggle.active = pw_disabled if pw_disabled else False
            self._firefox_toggle.connect("toggled", self._on_firefox_toggled)
            input_card.append(self._firefox_toggle)
        else:
            self._firefox_toggle = None

        # FPS selector — show what the current resolution supports
        self._fps_selector = DeviceSelector("FPS")
        self._refresh_fps_options()
        self._fps_selector.connect("device-changed", self._on_fps_changed)
        input_card.append(self._fps_selector)

        box.append(self._build_collapsible_card("input", "Input", input_card, expanded=True))

        # Processing card (mode, GPU, mirror, edge refine)
        proc_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)

        self._compute_focus_selector = DeviceSelector("Compute")
        self._compute_focus_selector.set_devices([
            {"name": "Auto - adapt CPU/GPU/FPS", "device": "auto"},
            {"name": "GPU Focused - prefer CUDA/GPU modes", "device": "gpu"},
            {"name": "CPU Focused - avoid GPU workload", "device": "cpu"},
        ])
        self._compute_focus_selector.connect("device-changed", self._on_compute_focus_changed)
        proc_card.append(self._compute_focus_selector)

        self._mode_devices = self._build_mode_devices()

        self._profile_selector = DeviceSelector("Mode")
        self._profile_selector.set_devices(self._mode_devices)

        # Map current config to the right index
        comp = self._app.config.compositing
        prof = self._app.config.performance_profile
        current_key = self._app.config.mode_key or self._profile_and_comp_to_mode(prof, comp)
        for i, d in enumerate(self._mode_devices):
            if d["device"] == current_key:
                self._profile_selector.set_selected_index(i)
                break

        self._profile_selector.connect("device-changed", self._on_mode_changed_selector)
        proc_card.append(self._profile_selector)

        # GPU selector
        from nvbroadcast.core.gpu import detect_gpus
        gpus = detect_gpus()
        if len(gpus) > 1:
            self._gpu_selector = DeviceSelector("GPU")
            gpu_devices = [
                {"name": f"GPU {g.index}: {g.name} ({g.memory_total_mb}MB)", "device": str(g.index)}
                for g in gpus
            ]
            self._gpu_selector.set_devices(gpu_devices)
            self._gpu_selector.set_selected_index(self._app.config.compute_gpu)
            self._gpu_selector.connect("device-changed", self._on_gpu_changed)
            proc_card.append(self._gpu_selector)
        else:
            self._gpu_selector = None

        # Mirror toggle
        self._mirror_toggle = EffectToggle(
            "Mirror", "Flip video horizontally"
        )
        self._mirror_toggle.active = True
        self._mirror_toggle.connect("toggled", self._on_mirror_toggled)
        proc_card.append(self._mirror_toggle)

        # Camera power save toggle
        self._power_save_toggle = EffectToggle(
            "Power Save",
            "Pause camera while hidden and no app is using it"
        )
        self._power_save_toggle.active = True
        self._power_save_toggle.connect("toggled", self._on_power_save_toggled)
        proc_card.append(self._power_save_toggle)

        # Edge Refine toggle (visible only for Zeus/Killer)
        self._edge_refine_toggle = EffectToggle(
            "Edge Refine", "Neural edge refinement (Zeus/Killer)"
        )
        self._edge_refine_toggle.set_sensitive(False)
        self._edge_refine_toggle.set_visible(False)
        self._edge_refine_toggle.connect("toggled", self._on_edge_refine_toggled)
        proc_card.append(self._edge_refine_toggle)

        box.append(self._build_collapsible_card("processing", "Processing", proc_card, expanded=True))

        self._hotkey_toggle = None
        self._hotkey_rows = {}
        self._hotkey_configure_row = None
        self._hotkey_configure_button = None
        if IS_LINUX:
            box.append(self._build_hotkey_card())

        # Background effect card
        bg_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._bg_toggle = EffectToggle("Background", "Remove, blur, or replace background")
        self._bg_toggle.connect("toggled", self._on_bg_toggled)
        bg_card.append(self._bg_toggle)

        # Model selector
        self._model_selector = DeviceSelector("Model")
        self._model_selector.set_devices([
            {"name": "RVM - Person Matting (fastest)", "device": "rvm"},
            {"name": "IS-Net - General Objects", "device": "isnet"},
            {"name": "BiRefNet - Best Quality (heavy, CPU fallback)", "device": "birefnet"},
        ])
        self._model_selector.set_sensitive(False)
        self._model_selector.set_selected_index(0)
        self._model_selector.connect("device-changed", self._on_model_changed)
        bg_card.append(self._model_selector)

        # Quality selector
        self._quality_selector = DeviceSelector("Quality")
        self._quality_selector.set_devices([
            {"name": "Performance (fastest)", "device": "performance"},
            {"name": "Balanced (fast, better edges)", "device": "balanced"},
            {"name": "Quality (detailed edges)", "device": "quality"},
            {"name": "Ultra (best, sharpest edges)", "device": "ultra"},
        ])
        self._quality_selector.set_sensitive(False)
        self._quality_selector.set_selected_index(2)  # Default: Quality
        self._quality_selector.connect("device-changed", self._on_quality_changed)
        bg_card.append(self._quality_selector)

        self._bg_mode = BackgroundModeSelector()
        self._bg_mode.set_sensitive(False)
        self._bg_mode.connect("mode-changed", self._on_bg_mode_changed)
        bg_card.append(self._bg_mode)
        self._bg_image_picker = BackgroundImagePicker()
        self._bg_image_picker.set_sensitive(False)
        self._bg_image_picker.connect("image-selected", self._on_bg_image_selected)
        bg_card.append(self._bg_image_picker)
        self._blur_slider = EffectSlider("Strength", 0.7)
        self._blur_slider.set_sensitive(False)
        self._blur_slider.connect("value-changed", self._on_blur_changed)
        bg_card.append(self._blur_slider)
        self._blur_dim_slider = EffectSlider("Dim", 0.0)
        self._blur_dim_slider.set_sensitive(False)
        self._blur_dim_slider.connect("value-changed", self._on_blur_dim_changed)
        bg_card.append(self._blur_dim_slider)
        self._blur_desat_slider = EffectSlider("Desaturate", 0.0)
        self._blur_desat_slider.set_sensitive(False)
        self._blur_desat_slider.connect("value-changed", self._on_blur_desat_changed)
        bg_card.append(self._blur_desat_slider)

        # Advanced Edge Tuning (collapsible)
        adv_expander = Gtk.Expander(label="Advanced Edge Tuning")
        adv_expander.set_margin_top(4)
        adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)

        self._edge_dilate = EffectSlider("Dilate", 5.0, 0.0, 15.0)
        self._edge_dilate.set_sensitive(False)
        self._edge_dilate.connect("value-changed", self._on_edge_dilate)
        adv_box.append(self._edge_dilate)

        self._edge_blur = EffectSlider("Softness", 9.0, 1.0, 25.0)
        self._edge_blur.set_sensitive(False)
        self._edge_blur.connect("value-changed", self._on_edge_blur)
        adv_box.append(self._edge_blur)

        self._edge_strength = EffectSlider("Sharpness", 12.0, 1.0, 30.0)
        self._edge_strength.set_sensitive(False)
        self._edge_strength.connect("value-changed", self._on_edge_strength)
        adv_box.append(self._edge_strength)

        self._edge_midpoint = EffectSlider("Midpoint", 0.5, 0.1, 0.9)
        self._edge_midpoint.set_sensitive(False)
        self._edge_midpoint.connect("value-changed", self._on_edge_midpoint)
        adv_box.append(self._edge_midpoint)

        # Separator
        sep = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
        sep.set_margin_top(6)
        sep.set_margin_bottom(2)
        adv_box.append(sep)

        perf_lbl = Gtk.Label(label="Performance")
        perf_lbl.set_xalign(0)
        perf_lbl.add_css_class("device-label")
        adv_box.append(perf_lbl)

        self._skip_interval = EffectSlider("Frame Skip", 1.0, 1.0, 5.0)
        self._skip_interval.set_sensitive(False)
        self._skip_interval.connect("value-changed", self._on_skip_interval)
        adv_box.append(self._skip_interval)

        self._ema_weight = EffectSlider("Smoothing", 0.15, 0.0, 0.5)
        self._ema_weight.set_sensitive(False)
        self._ema_weight.connect("value-changed", self._on_ema_weight)
        adv_box.append(self._ema_weight)

        adv_expander.set_child(adv_box)
        bg_card.append(adv_expander)
        self._adv_expander = adv_expander

        box.append(self._build_collapsible_card("background", "Background", bg_card, expanded=False))

        # Auto Frame card
        af_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._autoframe_toggle = EffectToggle("Auto Frame", "Track face and auto-zoom")
        self._autoframe_toggle.connect("toggled", self._on_autoframe_toggled)
        af_card.append(self._autoframe_toggle)
        self._autoframe_mode_selector = DeviceSelector("Framing")
        self._autoframe_mode_selector.set_devices([
            {"name": "Center Face", "device": "center"},
            {"name": "Stable Background", "device": "stable"},
        ])
        self._autoframe_mode_selector.set_sensitive(False)
        self._autoframe_mode_selector.connect("device-changed", self._on_autoframe_mode_changed)
        af_card.append(self._autoframe_mode_selector)
        self._zoom_slider = EffectSlider("Zoom", 1.5, 1.0, 3.0)
        self._zoom_slider.set_sensitive(False)
        self._zoom_slider.connect("value-changed", self._on_zoom_changed)
        af_card.append(self._zoom_slider)
        box.append(self._build_collapsible_card("auto_frame", "Auto Frame", af_card, expanded=False))

        # Eye Contact card
        ec_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._eye_contact_toggle = EffectToggle(
            "Eye Contact", "Redirect gaze to look at camera"
        )
        self._eye_contact_toggle.connect("toggled", self._on_eye_contact_toggled)
        ec_card.append(self._eye_contact_toggle)
        self._eye_contact_mode_selector = DeviceSelector("Mode")
        self._eye_contact_mode_selector.set_devices([
            {"name": "Natural", "device": "natural"},
            {"name": "Gaze Lock", "device": "gaze_lock"},
        ])
        self._eye_contact_mode_selector.set_sensitive(False)
        self._eye_contact_mode_selector.connect(
            "device-changed", self._on_eye_contact_mode_changed
        )
        ec_card.append(self._eye_contact_mode_selector)
        self._eye_contact_slider = EffectSlider("Intensity", 0.35, 0.0, 1.0)
        self._eye_contact_slider.set_sensitive(False)
        self._eye_contact_slider.connect("value-changed", self._on_eye_contact_intensity)
        ec_card.append(self._eye_contact_slider)
        box.append(self._build_collapsible_card("eye_contact", "Eye Contact", ec_card, expanded=False))

        # Face Relighting card
        rl_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._relighting_toggle = EffectToggle(
            "Face Relighting", "Fill light guided by the scene"
        )
        self._relighting_toggle.connect("toggled", self._on_relighting_toggled)
        rl_card.append(self._relighting_toggle)
        self._relighting_slider = EffectSlider("Intensity", 0.6, 0.0, 1.0)
        self._relighting_slider.set_sensitive(False)
        self._relighting_slider.connect("value-changed", self._on_relighting_intensity)
        rl_card.append(self._relighting_slider)
        box.append(self._build_collapsible_card("face_relighting", "Face Relighting", rl_card, expanded=False))

        # Video Enhancement card
        beauty_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._beauty_toggle = EffectToggle(
            "Video Enhancement", "Skin smooth, denoise, enhance, sharpen, vignette"
        )
        self._beauty_toggle.connect("toggled", self._on_beauty_toggled)
        beauty_card.append(self._beauty_toggle)

        # Preset dropdown
        self._beauty_preset = DeviceSelector("Preset")
        self._beauty_preset.set_devices([
            {"name": "Natural (subtle)", "device": "natural"},
            {"name": "Broadcast (professional)", "device": "broadcast"},
            {"name": "Glamour (strong)", "device": "glamour"},
            {"name": "Custom", "device": "custom"},
        ])
        self._beauty_preset.set_sensitive(False)
        self._beauty_preset.set_selected_index(0)
        self._beauty_preset.connect("device-changed", self._on_beauty_preset)
        beauty_card.append(self._beauty_preset)

        # Individual effect rows: each has a toggle + slider
        self._beauty_controls = {}
        beauty_effects = [
            ("skin_smooth", "Skin Smooth", "Bilateral filter — smooths skin, preserves edges", 0.5),
            ("denoise", "Denoise", "Temporal + spatial noise reduction", 0.3),
            ("enhance", "Enhance", "Brightness, contrast, warmth on face", 0.4),
            ("sharpen", "Sharpen", "Unsharp mask — crisper eyes and lips", 0.3),
            ("edge_darken", "Edge Darken", "Vignette centered on face — studio look", 0.3),
        ]

        for key, title, subtitle, default_val in beauty_effects:
            row_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)

            toggle = EffectToggle(title, subtitle)
            toggle.set_sensitive(False)
            toggle.connect("toggled", self._on_beauty_effect_toggled, key)
            row_box.append(toggle)

            slider = EffectSlider("Intensity", default_val)
            slider.set_sensitive(False)
            slider.connect("value-changed", self._on_beauty_effect_value, key)
            row_box.append(slider)

            beauty_card.append(row_box)
            self._beauty_controls[key] = {"toggle": toggle, "slider": slider, "default": default_val}

        box.append(self._build_collapsible_card("video_enhancement", "Video Enhancement", beauty_card, expanded=False))

        return box

    def _build_hotkey_card(self) -> Gtk.Widget:
        from nvbroadcast.core.global_hotkeys import HOTKEY_ACTIONS

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self._hotkey_toggle = EffectToggle(
            "Global Hotkeys",
            "System-wide effect shortcuts",
        )
        self._hotkey_toggle.connect("toggled", self._on_hotkeys_toggled)
        card.append(self._hotkey_toggle)

        self._hotkey_configure_row = Adw.ActionRow(
            title="System Shortcuts",
            subtitle="Managed by the desktop portal",
        )
        self._hotkey_configure_button = Gtk.Button.new_from_icon_name(
            "input-keyboard-symbolic"
        )
        self._hotkey_configure_button.set_size_request(36, 36)
        self._hotkey_configure_button.set_valign(Gtk.Align.CENTER)
        self._hotkey_configure_button.add_css_class("flat")
        self._hotkey_configure_button.set_tooltip_text(
            "Configure global hotkeys"
        )
        self._hotkey_configure_button.connect(
            "clicked",
            self._on_configure_hotkeys,
        )
        self._hotkey_configure_row.add_suffix(
            self._hotkey_configure_button
        )
        card.append(self._hotkey_configure_row)

        for action in HOTKEY_ACTIONS:
            row = HotkeyRow(action.title)
            row.connect(
                "edit-requested",
                self._on_hotkey_edit_requested,
                action.config_key,
                action.title,
            )
            row.connect(
                "clear-requested",
                self._on_hotkey_clear_requested,
                action.config_key,
            )
            self._hotkey_rows[action.config_key] = row
            card.append(row)

        self.sync_hotkey_settings()
        return self._build_collapsible_card(
            "global_hotkeys",
            "Hotkeys",
            card,
            expanded=False,
        )

    def _build_audio_section(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)

        hdr = Gtk.Label(label="Audio")
        hdr.add_css_class("section-header")
        hdr.set_xalign(0)
        box.append(hdr)

        # Mic card — now with device selector + VU meter
        mic_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)

        # Mic device selector
        self._mic_selector = DeviceSelector("Microphone")
        self._mic_selector.connect("device-changed", self._on_mic_changed)
        mic_card.append(self._mic_selector)
        self._flatpak_pulse_note = None
        self._audio_note = None
        if IS_MACOS or running_in_flatpak():
            if IS_MACOS:
                note_text = (
                    "Recordings and Mic Test use the original microphone on macOS. "
                    "Processed virtual microphone output and speaker noise removal are unavailable."
                )
            else:
                note_text = (
                    "Broadcast lost its connection to system audio. Once system audio is running again, "
                    "fully quit Broadcast, then reopen it to restore the virtual microphone."
                )
            audio_note = Gtk.Label(label=note_text)
            audio_note.set_wrap(True)
            audio_note.set_xalign(0)
            audio_note.add_css_class("device-label")
            if not IS_MACOS:
                self._flatpak_pulse_note = audio_note
                self._refresh_flatpak_pulse_note()
            mic_card.append(audio_note)
            self._audio_note = audio_note

        # VU meter (progress bar showing mic level)
        vu_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        vu_lbl = Gtk.Label(label="Level")
        vu_lbl.set_xalign(0)
        vu_lbl.set_size_request(80, -1)
        vu_lbl.add_css_class("field-label")
        vu_box.append(vu_lbl)
        self._vu_meter = Gtk.LevelBar()
        self._vu_meter.set_min_value(0.0)
        self._vu_meter.set_max_value(1.0)
        self._vu_meter.set_value(0.0)
        self._vu_meter.set_hexpand(True)
        self._vu_meter.add_css_class("vu-meter")
        vu_box.append(self._vu_meter)
        self._vu_db_label = Gtk.Label(label="Off")
        # Wide enough for "Not plugged in" without the bar jumping.
        self._vu_db_label.set_size_request(104, -1)
        self._vu_db_label.set_xalign(1)
        self._vu_db_label.add_css_class("device-label")
        vu_box.append(self._vu_db_label)
        mic_card.append(vu_box)

        # Noise removal toggle + strength
        self._noise_toggle = EffectToggle("Noise Removal", "Remove background noise from mic")
        self._noise_toggle.connect("toggled", self._on_noise_toggled)
        mic_card.append(self._noise_toggle)
        self._noise_slider = EffectSlider("Strength", 1.0)
        self._noise_slider.set_sensitive(False)
        self._noise_slider.connect("value-changed", self._on_noise_intensity_changed)
        mic_card.append(self._noise_slider)
        self._noise_ai_toggle = EffectToggle(
            "AI Denoiser", "DeepFilterNet neural noise removal (better quality)")
        self._noise_ai_toggle.active = True
        self._noise_ai_toggle.set_sensitive(False)
        self._noise_ai_toggle.connect("toggled", self._on_noise_engine_toggled)
        mic_card.append(self._noise_ai_toggle)
        box.append(self._build_collapsible_card("microphone", "Microphone", mic_card, expanded=True))

        # Voice Effects card
        vfx_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)

        self._vfx_toggle = EffectToggle("Voice Effects", "Bass, treble, warmth, compression")
        self._vfx_toggle.connect("toggled", self._on_vfx_toggled)
        vfx_card.append(self._vfx_toggle)

        # Preset selector
        self._vfx_preset = DeviceSelector("Preset")
        self._vfx_preset.set_devices([
            {"name": "Studio (recommended)", "device": "Studio"},
            {"name": "Podcast (balanced)", "device": "Podcast"},
            {"name": "Radio (warm + compressed)", "device": "Radio"},
            {"name": "Deep Voice (bass heavy)", "device": "Deep Voice"},
            {"name": "Bright (treble boost)", "device": "Bright"},
            {"name": "Flat (no color)", "device": "Flat"},
        ])
        self._vfx_preset.set_sensitive(False)
        self._vfx_preset.connect("device-changed", self._on_vfx_preset)
        vfx_card.append(self._vfx_preset)

        # GPU/CPU mode
        self._vfx_gpu_toggle = EffectToggle("GPU Acceleration", "Use CUDA for audio processing")
        self._vfx_gpu_toggle.set_sensitive(False)
        self._vfx_gpu_toggle.connect("toggled", self._on_vfx_gpu_toggled)
        vfx_card.append(self._vfx_gpu_toggle)

        # Individual sliders
        self._vfx_sliders = {}
        for key, label, default in [
            ("bass_boost", "Bass", 0.0),
            ("treble", "Treble", 0.0),
            ("warmth", "Warmth", 0.0),
            ("compression", "Compression", 0.0),
            ("gate_threshold", "Noise Gate", 0.0),
            ("gain", "Output Gain", 0.0),
        ]:
            slider = EffectSlider(label, default, -1.0 if key in ("bass_boost", "treble", "gain") else 0.0, 1.0)
            slider.set_sensitive(False)
            slider.connect("value-changed", self._on_vfx_slider, key)
            vfx_card.append(slider)
            self._vfx_sliders[key] = slider

        box.append(self._build_collapsible_card("voice_effects", "Voice Effects", vfx_card, expanded=False))

        # Mic Test card
        test_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        test_row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)

        self._test_duration_selector = DeviceSelector("Duration")
        self._test_duration_selector.set_devices([
            {"name": "30 sec", "device": "30"},
            {"name": "45 sec", "device": "45"},
            {"name": "60 sec", "device": "60"},
        ])
        self._test_duration_selector.set_selected_index(0)
        self._test_duration_selector.connect("device-changed", self._on_test_duration_changed)
        test_row.append(self._test_duration_selector)

        self._test_source_selector = DeviceSelector("Source")
        test_sources = [
            {"name": "Processed", "device": "processed"},
            {"name": "Original", "device": "original"},
        ]
        self._test_source_selector.set_devices(test_sources[1:] if IS_MACOS else test_sources)
        self._test_source_selector.set_selected_index(0)
        self._test_source_selector.connect("device-changed", self._on_test_source_changed)
        test_row.append(self._test_source_selector)

        self._test_rec_btn = Gtk.Button(label="Record 30s")
        self._test_rec_btn.add_css_class("flat")
        self._test_rec_btn.connect("clicked", self._on_test_record)
        test_buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        test_buttons.append(self._test_rec_btn)

        self._test_play_btn = Gtk.Button(label="Play Back")
        self._test_play_btn.add_css_class("flat")
        self._test_play_btn.set_sensitive(False)
        self._test_play_btn.connect("clicked", self._on_test_play)
        test_buttons.append(self._test_play_btn)
        test_row.append(test_buttons)

        self._test_status = Gtk.Label(label="Ready")
        self._test_status.add_css_class("device-label")
        self._test_status.set_hexpand(True)
        self._test_status.set_xalign(0)
        test_row.append(self._test_status)

        test_card.append(test_row)
        box.append(self._build_collapsible_card("mic_test", "Mic Test", test_card, expanded=False))

        # Speaker card
        spk_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)

        # Speaker device selector
        self._speaker_selector = DeviceSelector("Speaker")
        self._speaker_selector.connect("device-changed", self._on_speaker_changed)
        spk_card.append(self._speaker_selector)

        self._speaker_toggle = EffectToggle(
            "Speaker Noise Removal",
            "Unavailable on macOS" if IS_MACOS else "Remove noise from incoming audio"
        )
        self._speaker_toggle.set_sensitive(not IS_MACOS)
        self._speaker_toggle.connect("toggled", self._on_speaker_toggled)
        spk_card.append(self._speaker_toggle)
        box.append(self._build_collapsible_card("speakers", "Speakers", spk_card, expanded=True))

        box.append(Gtk.Box(vexpand=True))  # spacer

        # Populate audio devices
        self._populate_mics()
        self._populate_speakers()

        return box

    def _build_meeting_sidebar(self) -> Gtk.Widget:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        outer.set_margin_top(8)
        outer.set_margin_bottom(8)
        outer.set_margin_end(12)
        outer.set_margin_start(8)
        outer.set_size_request(360, -1)
        outer.add_css_class("effect-card")

        title = Gtk.Label(label="Meeting Assistant")
        title.add_css_class("card-title")
        title.set_xalign(0)
        outer.append(title)

        subtitle = Gtk.Label(
            label="Live on-device transcript, notes preview, and meeting history. Sessions are kept for 7 days."
        )
        subtitle.set_wrap(True)
        subtitle.set_xalign(0)
        subtitle.add_css_class("dim-label")
        outer.append(subtitle)

        self._meeting_summary_label = Gtk.Label(label="No live meeting yet")
        self._meeting_summary_label.set_xalign(0)
        self._meeting_summary_label.set_wrap(True)
        outer.append(self._meeting_summary_label)

        self._meeting_live_view = Gtk.TextView()
        self._meeting_live_view.set_editable(False)
        self._meeting_live_view.set_cursor_visible(False)
        self._meeting_live_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._meeting_live_view.set_vexpand(True)
        live_scroll = Gtk.ScrolledWindow()
        live_scroll.set_vexpand(True)
        live_scroll.set_child(self._meeting_live_view)
        outer.append(live_scroll)

        history_title = Gtk.Label(label="Recent Meetings")
        history_title.add_css_class("device-label")
        history_title.set_xalign(0)
        outer.append(history_title)

        self._meeting_history = Gtk.ListBox()
        self._meeting_history.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self._meeting_history.connect("row-selected", self._on_meeting_history_selected)
        history_scroll = Gtk.ScrolledWindow()
        history_scroll.set_min_content_height(220)
        history_scroll.set_child(self._meeting_history)
        outer.append(history_scroll)

        sidebar_scroll = Gtk.ScrolledWindow()
        sidebar_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        sidebar_scroll.set_min_content_width(380)
        sidebar_scroll.set_max_content_width(380)
        sidebar_scroll.set_child(outer)
        return sidebar_scroll

    # --- Signals ---
    def _on_stream_toggle(self, btn):
        if self._streaming:
            self._app.stop_pipeline()
            self._streaming = False
            btn.set_label("Start Broadcast")
            btn.remove_css_class("destructive-action")
            btn.add_css_class("suggested-action")
            self.set_status("Stopped")
        else:
            fmt = self._format_selector.get_selected_device() or "YUY2"
            cam = self._camera_selector.get_selected_device() or "/dev/video0"
            # Only flip window state when the pipeline actually started, so a
            # failed start (busy/missing camera) leaves window._streaming
            # aligned with app._streaming.
            if self._app.start_pipeline(cam, fmt):
                self._streaming = True
                btn.set_label("Stop Broadcast")
                btn.remove_css_class("suggested-action")
                btn.add_css_class("destructive-action")

    def _sync_background_controls(self, enabled=None, mode=None):
        """Keep background controls aligned with the active effect mode."""
        if enabled is None:
            enabled = self._bg_toggle.active
        if mode is None:
            mode = self._bg_mode.mode

        enabled = bool(enabled)
        blur_enabled = enabled and mode == "blur"
        self._bg_mode.set_sensitive(enabled)
        self._blur_slider.set_sensitive(blur_enabled)
        self._blur_dim_slider.set_sensitive(blur_enabled)
        self._blur_desat_slider.set_sensitive(blur_enabled)
        self._bg_image_picker.set_sensitive(enabled and mode == "replace")

        for control in (
            self._quality_selector,
            self._model_selector,
            self._edge_dilate,
            self._edge_blur,
            self._edge_strength,
            self._edge_midpoint,
            self._skip_interval,
            self._ema_weight,
        ):
            control.set_sensitive(enabled)

    def _on_bg_toggled(self, t, active):
        self._app.set_bg_removal(active)
        self._sync_background_controls(enabled=active)

    def _on_hotkeys_toggled(self, toggle, active):
        if (
            self._updating_hotkeys
            or getattr(self._app, "_restoring", False)
        ):
            return
        if not self._app.set_hotkeys_enabled(active):
            self._updating_hotkeys = True
            try:
                toggle.active = self._app.config.hotkeys.enabled
            finally:
                self._updating_hotkeys = False
            self.set_status(self._app._hotkey_status)

    def _on_hotkey_edit_requested(self, _row, config_key, title):
        dialog = Gtk.Dialog(
            title=f"{title} Shortcut",
            transient_for=self,
            modal=True,
        )
        dialog.set_default_size(420, 150)
        dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        status = Gtk.Label(label="Waiting for shortcut")
        status.set_margin_top(28)
        status.set_margin_bottom(28)
        status.set_margin_start(20)
        status.set_margin_end(20)
        dialog.get_content_area().append(status)

        controller = Gtk.EventControllerKey()
        controller.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)

        def _capture(_controller, keyval, _keycode, modifiers):
            from nvbroadcast.core.global_hotkeys import normalize_accelerator

            if keyval == Gdk.KEY_Escape:
                dialog.destroy()
                return True
            if keyval in (Gdk.KEY_BackSpace, Gdk.KEY_Delete):
                ok, message = self._app.set_hotkey_binding(config_key, "")
                if ok:
                    dialog.destroy()
                else:
                    status.set_text(message)
                return True
            accelerator = Gtk.accelerator_name(
                keyval,
                modifiers & Gtk.accelerator_get_default_mod_mask(),
            )
            normalized = normalize_accelerator(accelerator or "")
            if not normalized:
                status.set_text(
                    "Use Control, Alt, Super, or a function key"
                )
                return True
            ok, message = self._app.set_hotkey_binding(
                config_key,
                normalized,
            )
            if ok:
                dialog.destroy()
            else:
                status.set_text(message)
            return True

        controller.connect("key-pressed", _capture)
        dialog.add_controller(controller)
        dialog.connect("response", lambda window, _response: window.destroy())
        dialog.present()

    def _on_hotkey_clear_requested(self, _row, config_key):
        ok, message = self._app.set_hotkey_binding(config_key, "")
        if not ok:
            self.set_status(message)

    def _on_configure_hotkeys(self, _button):
        if not self._app.configure_global_hotkeys():
            self.set_status("Desktop shortcut settings are not available")

    def sync_hotkey_settings(self):
        if self._hotkey_toggle is None:
            return
        from nvbroadcast.core.global_hotkeys import (
            HOTKEY_ACTIONS,
            accelerator_label,
        )

        manager = self._app._hotkey_manager
        available = bool(manager and manager.available)
        requested = bool(self._app.config.hotkeys.enabled)
        if available and requested:
            subtitle = self._app._hotkey_status
        elif available:
            subtitle = f"{manager.backend_title} system shortcuts"
        else:
            subtitle = self._app._hotkey_status

        self._updating_hotkeys = True
        try:
            self._hotkey_toggle.set_available(available, subtitle)
            self._hotkey_toggle.active = requested if available else False
        finally:
            self._updating_hotkeys = False

        portal = bool(manager and manager.backend_name == "portal")
        inline_editable = bool(
            available and manager and manager.inline_editable
        )
        display = self._app._hotkey_display
        for action in HOTKEY_ACTIONS:
            row = self._hotkey_rows.get(action.config_key)
            if row is None:
                continue
            configured = getattr(
                self._app.config.hotkeys,
                action.config_key,
                "",
            )
            label = (
                display.get(action.config_key, "")
                if portal
                else accelerator_label(configured)
            )
            row.set_binding(label)
            row.set_inline_editable(inline_editable)
            row.set_sensitive(available)

        self._hotkey_configure_row.set_visible(portal)
        self._hotkey_configure_button.set_sensitive(
            bool(
                portal
                and requested
                and self._app._hotkey_active
                and manager.can_configure
            )
        )

    @staticmethod
    def _profile_and_comp_to_mode(profile, compositing):
        """Map profile+compositing config to unified mode key."""
        if compositing in ("cupy", "gstreamer_gl"):
            if profile == "max_quality":
                return "doczeus"
            if profile == "balanced":
                return "cuda_balanced"
            return "cuda_perf"
        if profile == "max_quality":
            return "cpu_quality"
        if profile in ("performance", "balanced"):
            return "cpu_light"
        if profile == "potato":
            return "cpu_low"
        return "cpu_quality"

    # (profile, compositing, use_tensorrt, use_fused_kernel, use_nvdec)
    _MODE_MAP = {
        "doczeus":      ("max_quality", "cupy", False, True,  False),
        "cuda_max":     ("max_quality", "cupy", False, False, False),
        "cuda_balanced": ("balanced",   "cupy", False, False, False),
        "zeus":         ("balanced",    "cupy", True,  False, False),
        "killer":       ("performance", "cupy", True,  True,  True),
        "cuda_perf":    ("performance", "cupy", False, True,  False),
        "cpu_quality":  ("max_quality", "cpu",  False, False, False),
        "cpu_light":    ("performance", "cpu",  False, False, False),
        "cpu_low":      ("potato",      "cpu",  False, False, False),
    }

    @staticmethod
    def _mode_status_message(mode_key: str) -> str:
        messages = {
            "auto": "Auto: adapt to the current device and step down when live FPS stays low",
            "doczeus": "DocZeus: best GPU quality for background replacement",
            "cuda_max": "CUDA High Quality: strong quality without fused compositing",
            "cuda_balanced": "CUDA Balanced: good quality with lighter GPU load",
            "zeus": "Zeus: fast GPU mode with TensorRT and edge refine",
            "killer": "Killer: fastest GPU mode, softer edges under motion",
            "cuda_perf": "CUDA Fast: fused compositor with fresher 480p replace matting",
            "cpu_quality": "CPU High Quality: most compatible, highest CPU cost",
            "cpu_light": "CPU Fast: reduced CPU cost with lower quality",
            "cpu_low": "CPU Low End: fallback mode for weaker systems",
        }
        return messages.get(mode_key, "")

    def _build_mode_devices(
        self,
        availability_snapshot: dict[str, object] | None = None,
    ) -> list[dict[str, str]]:
        mode_rows = [
            ("doczeus", "DocZeus - Best Quality GPU"),
            ("cuda_max", "CUDA - High Quality"),
            ("cuda_balanced", "CUDA - Balanced"),
            ("zeus", "Zeus - Fast GPU Mode"),
            ("killer", "Killer - Fastest GPU Mode"),
            ("cuda_perf", "CUDA - Fast"),
            ("cpu_quality", "CPU - High Quality"),
            ("cpu_light", "CPU - Fast"),
            ("cpu_low", "CPU - Low End"),
        ]
        gpu_modes = {
            "doczeus", "cuda_max", "cuda_balanced", "zeus", "killer",
            "cuda_perf",
        }
        if availability_snapshot is None and self._mode_availability_ready:
            availability_snapshot = self._mode_availability_snapshot
        if (
            not isinstance(availability_snapshot, dict)
            or availability_snapshot.get("gpu_index")
            != max(0, int(self._app.config.compute_gpu))
        ):
            availability_snapshot = None
        if availability_snapshot is None:
            cpu_devices = [
                {"name": label, "device": mode_key}
                for mode_key, label in mode_rows
                if mode_key not in gpu_modes
            ]
            checking_devices = [
                {
                    "name": f"{label} (checking selected GPU...)",
                    "device": mode_key,
                }
                for mode_key, label in mode_rows
                if mode_key in gpu_modes
            ]
            return [
                {"name": "Auto - Adaptive", "device": "auto"},
                *cpu_devices,
                *checking_devices,
            ]

        has_cuda = bool(availability_snapshot.get("has_cuda", False))
        has_trt = bool(availability_snapshot.get("has_tensorrt", False))
        mode_states = availability_snapshot.get("modes", {})
        if not isinstance(mode_states, dict):
            mode_states = {}
        available_devices: list[dict[str, str]] = []
        unavailable_devices: list[dict[str, str]] = []
        for mode_key, label in mode_rows:
            state = mode_states.get(mode_key, {})
            if not isinstance(state, dict):
                state = {}
            unsupported = str(state.get("unsupported", "") or "")
            temporary = str(state.get("temporary", "") or "")
            missing = list(state.get("missing", ()) or ())
            if unsupported:
                if temporary:
                    label += " (GPU busy - select to retry)"
                elif mode_key in ("zeus", "killer") and not has_trt and not supports_tensorrt_python():
                    label += " (requires Python 3.11-3.14)"
                else:
                    label += " (not available on this system)"
                unavailable_devices.append({"name": label, "device": mode_key})
                continue
            if not has_cuda and mode_key.startswith(("doczeus", "cuda_", "zeus", "killer")):
                missing = sorted(set(missing + ["cupy"]))
            if mode_key in ("zeus", "killer") and not has_trt:
                missing = sorted(set(missing + ["tensorrt"]))
            if missing:
                readable = ", ".join(
                    self._app.dependency_installer.describe(dep)["title"] for dep in missing
                )
                label += f" (installs {readable})"
            available_devices.append({"name": label, "device": mode_key})
        return [
            {"name": "Auto - Adaptive", "device": "auto"},
            *available_devices,
            *unavailable_devices,
        ]

    def _sync_mode_selector(self):
        if self._app.config.auto_mode:
            for i, d in enumerate(self._mode_devices):
                if d["device"] == "auto":
                    self._profile_selector.set_selected_index(i)
                    return
        mode_key = self._app.config.mode_key or self._profile_and_comp_to_mode(
            self._app.config.performance_profile,
            self._app.config.compositing,
        )
        for i, d in enumerate(self._mode_devices):
            if d["device"] == mode_key:
                self._profile_selector.set_selected_index(i)
                break

    def _sync_compute_focus_selector(self):
        focus = getattr(self._app.config, "compute_focus", "auto")
        if focus not in {"auto", "gpu", "cpu"}:
            focus = "auto"
        for i, d in enumerate(getattr(self._compute_focus_selector, "_devices", [])):
            if d["device"] == focus:
                self._compute_focus_selector.set_selected_index(i)
                break

    def _sync_quality_selector(self):
        quality_map = {"performance": 0, "balanced": 1, "quality": 2, "ultra": 3}
        idx = quality_map.get(self._app.config.video.quality_preset)
        if idx is not None:
            self._quality_selector.set_selected_index(idx)

    def _on_compute_focus_changed(self, selector, focus):
        if getattr(self._app, '_restoring', False):
            return
        self._cancel_mode_runtime_retry()
        self._pending_mode_key = ""
        if not self._mode_availability_ready:
            self._app._pending_compute_focus = (
                focus,
                max(0, int(self._app.config.compute_gpu)),
            )
            self._app._pending_auto_mode_gpu = None
            self._sync_compute_focus_selector()
            self.set_status("Selected GPU runtime check is already in progress")
            return
        self._app._pending_auto_mode_gpu = None
        self._app._pending_compute_focus = None
        self._app.set_compute_focus(focus)

    def _snapshot_mode_state(self, mode_key: str) -> dict[str, object] | None:
        snapshot = getattr(self, "_mode_availability_snapshot", None)
        if (
            not self._mode_availability_ready
            or not isinstance(snapshot, dict)
            or int(snapshot.get("gpu_index", -1))
            != max(0, int(self._app.config.compute_gpu))
        ):
            return None
        modes = snapshot.get("modes", {})
        if not isinstance(modes, dict):
            return None
        state = modes.get(mode_key)
        return state if isinstance(state, dict) else None

    def _on_mode_changed_selector(self, selector, mode_key):
        if getattr(self._app, '_restoring', False):
            return
        request = self._mode_retry_request
        if (
            self._mode_retry_in_flight
            and request is not None
            and request[0] == mode_key
            and request[2] == max(0, int(self._app.config.compute_gpu))
        ):
            self._sync_mode_selector()
            self.set_status("GPU runtime check is already in progress")
            return
        self._cancel_mode_runtime_retry()
        if mode_key == "auto" and not self._mode_availability_ready:
            self._pending_mode_key = ""
            self._app._pending_auto_mode_gpu = max(
                0, int(self._app.config.compute_gpu)
            )
            self._app._pending_compute_focus = None
            self._sync_mode_selector()
            self.set_status("Selected GPU runtime check is already in progress")
            return
        if mode_key == "auto":
            self._pending_mode_key = ""
            self._app._pending_auto_mode_gpu = None
            self._app._pending_compute_focus = None
            self._app.set_auto_mode_enabled(True)
            msg = self._mode_status_message(mode_key)
            if msg:
                self.set_status(msg)
            return
        # A concrete mode is the newest user intent.  Do not let a deferred
        # Auto/focus choice or optional-install continuation override it when
        # the selected-GPU worker finishes.
        self._app._pending_auto_mode_gpu = None
        self._app._pending_compute_focus = None
        if getattr(self, "_pending_mode_key", "") != mode_key:
            self._pending_mode_key = ""
        if (
            mode_key in self._MODE_MAP
            and mode_key not in {"cpu_quality", "cpu_light", "cpu_low"}
            and not self._mode_availability_ready
        ):
            self._sync_mode_selector()
            self.set_status("Selected GPU runtime check is already in progress")
            return
        state = self._snapshot_mode_state(mode_key)
        if state is None:
            unsupported = self._app.dependency_installer.unsupported_reason_for_mode(
                mode_key
            )
            temporary = (
                self._app.dependency_installer.temporary_unavailable_reason_for_mode(
                    mode_key
                )
                if unsupported
                else None
            )
            missing = self._app.dependency_installer.missing_for_mode(mode_key)
        else:
            unsupported = str(state.get("unsupported", "") or "")
            temporary = str(state.get("temporary", "") or "")
            missing = list(state.get("missing", ()) or ())
        if unsupported:
            if temporary:
                self._retry_temporarily_unavailable_mode(mode_key)
                return
            self._sync_mode_selector()
            self.set_status(unsupported)
            return
        if set(missing) == {"cupy", "tensorrt"}:
            install_key = "premium_gpu_stack"
        elif len(missing) == 1:
            install_key = missing[0]
        else:
            install_key = None
        if install_key:
            self._pending_mode_key = mode_key
            self._sync_mode_selector()
            meta = self._app.dependency_installer.describe(install_key)
            self._prompt_dependency_install(
                install_key,
                title="Install required runtime?",
                reason=(
                    f"{self._mode_status_message(mode_key)}\n\n"
                    f"This mode needs {meta['title']} ({meta['size']}). "
                    "The download runs in the background and the rest of the app stays usable."
                ),
            )
            return
        self._app.set_compute_focus(self._app._mode_compute_focus(mode_key), apply_mode=False)
        self._app.set_auto_mode_enabled(False)
        if mode_key in self._MODE_MAP:
            self._app.apply_mode_key(mode_key)

    def _cancel_mode_runtime_retry(self) -> None:
        if getattr(self, "_mode_retry_in_flight", False):
            self._mode_retry_generation += 1
            self._mode_retry_in_flight = False
        self._mode_retry_request = None

    def _retry_temporarily_unavailable_mode(self, mode_key: str) -> None:
        """Retry a transient provider probe without blocking GTK."""
        if self._app._mode_availability_closed or self is not self._app._window:
            return
        self._sync_mode_selector()
        if self._mode_retry_in_flight:
            self.set_status("GPU runtime check is already in progress")
            return

        self._mode_retry_in_flight = True
        self._mode_retry_generation += 1
        retry_generation = self._mode_retry_generation
        gpu_index = max(0, int(self._app.config.compute_gpu))
        self._mode_retry_request = (mode_key, retry_generation, gpu_index)
        self.set_status("Rechecking selected GPU runtime...")
        self._resume_mode_runtime_retry()

    def _resume_mode_runtime_retry(self) -> None:
        request = self._mode_retry_request
        if (
            request is not None
            and not self._app._mode_availability_closed
            and self is self._app._window
            and request[2] == max(0, int(self._app.config.compute_gpu))
            and request[2] not in self._mode_retry_workers
            and request[2] not in self._app._mode_availability_workers
            and not self._app.dependency_installer.busy
        ):
            self._start_mode_runtime_retry(*request)

    def _start_mode_runtime_retry(self, mode_key, retry_generation, gpu_index):
        self._mode_retry_workers[gpu_index] = retry_generation
        window_ref = weakref.ref(self)
        app = self._app
        installer = app.dependency_installer

        def _probe() -> None:
            snapshot = None
            capabilities = None
            try:
                with app._mode_probe_scope.activate():
                    reason = installer.retry_mode_runtime(
                        mode_key,
                        gpu_index=gpu_index,
                    )
                    snapshot = installer.mode_availability_snapshot(gpu_index)
                    from nvbroadcast.core.config import detect_system_capabilities
                    capabilities = detect_system_capabilities(
                        gpu_index, probe_cuda=not installer.restart_pending("cupy")
                    )
            except Exception as exc:
                snapshot = None
                capabilities = None
                reason = f"GPU runtime check failed: {exc}"
            window = window_ref()
            if window is not None and not app._mode_availability_closed:
                GLib.idle_add(
                    window._finish_mode_runtime_retry,
                    mode_key,
                    reason or "",
                    retry_generation,
                    gpu_index,
                    snapshot,
                    capabilities,
                )

        try:
            threading.Thread(
                target=_probe,
                name="nvbroadcast-mode-runtime-retry",
                daemon=True,
            ).start()
        except Exception as exc:
            self._finish_mode_runtime_retry(
                mode_key, f"Could not start GPU runtime check: {exc}",
                retry_generation, gpu_index,
            )

    def _finish_mode_runtime_retry(
        self,
        mode_key: str,
        reason: str,
        retry_generation: int,
        gpu_index: int,
        availability_snapshot: dict[str, object] | None = None,
        capabilities: dict[str, object] | None = None,
    ) -> bool:
        if self._mode_retry_workers.get(gpu_index) == retry_generation:
            self._mode_retry_workers.pop(gpu_index)
        request = self._mode_retry_request
        if not self._app._mode_availability_closed and self is self._app._window:
            self._app._resume_mode_availability()
        if (
            self._app._mode_availability_closed
            or self is not self._app._window
            or request is None
        ):
            return False
        if (
            retry_generation != request[1]
            or max(0, int(self._app.config.compute_gpu)) != gpu_index
        ):
            self._resume_mode_runtime_retry()
            return False
        self._mode_retry_in_flight = False
        self._mode_retry_request = None
        if availability_snapshot is None or capabilities is None:
            self._mode_availability_ready = False
            self._mode_availability_snapshot = None
            self._app._mode_availability_snapshot = None
            self._app._mode_capabilities_snapshot = None
            self.set_status(reason or "GPU runtime check did not complete")
            return False
        self._mode_availability_ready = True
        self._mode_availability_gpu = gpu_index
        self._mode_availability_snapshot = availability_snapshot
        self._app._mode_availability_snapshot = availability_snapshot
        if capabilities is not None:
            self._app._mode_capabilities_snapshot = (gpu_index, capabilities)
        self.rebuild_mode_selector(
            self._app.config.compositing,
            self._app.config.performance_profile,
            availability_snapshot=availability_snapshot,
        )
        if reason:
            self._sync_mode_selector()
            self.set_status(reason)
            return False

        for index, device in enumerate(self._mode_devices):
            if device["device"] == mode_key:
                self._profile_selector.set_selected_index(index)
                break
        self._on_mode_changed_selector(self._profile_selector, mode_key)
        return False

    def _on_gpu_changed(self, selector, gpu_str):
        gpu_index = max(0, int(gpu_str))
        if gpu_index != max(0, int(self._app.config.compute_gpu)):
            # Invalidate a probe for the previous GPU.  Its worker may finish,
            # but the generation/device guard prevents it from changing UI or
            # activating a mode for the newly selected device.
            self._mode_retry_generation += 1
            self._mode_retry_in_flight = False
            self._mode_retry_request = None
            self._mode_availability_ready = False
            self._mode_availability_gpu = gpu_index
        self._app.set_compute_gpu(gpu_index)

    def _on_camera_changed(self, selector, device):
        if self._updating_ui or getattr(self._app, "_restoring", False):
            return
        self._app.switch_camera(device)

    def _camera_resolution_devices(self) -> list[dict[str, str]]:
        devices = []
        for mode in self._camera_modes:
            width, height = mode["width"], mode["height"]
            label = _RESOLUTION_LABELS.get(
                (width, height),
                f"{width}x{height}",
            )
            max_fps = max(mode["fps"]) if mode["fps"] else 30
            devices.append({
                "name": f"{label} ({width}x{height}) {max_fps}fps",
                "device": f"{width}x{height}",
            })
        return devices or [{"name": "1280x720", "device": "1280x720"}]

    def _refresh_fps_options(
        self,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ):
        """Rebuild FPS dropdown for the current resolution. Blocks signal cascade."""
        w = self._app.config.video.width if width is None else width
        h = self._app.config.video.height if height is None else height
        available_fps = [30]
        for mode in self._camera_modes:
            if mode["width"] == w and mode["height"] == h:
                available_fps = mode["fps"]
                break
        was_updating = self._updating_ui
        self._updating_ui = True  # Block signal cascade
        try:
            devices = [
                {"name": f"{fps} fps", "device": str(fps)}
                for fps in available_fps
            ]
            self._fps_selector.set_devices(devices)
            # Select current fps or highest available
            current = self._app.config.video.fps if fps is None else fps
            best_idx = len(devices) - 1  # Default to highest
            for i, d in enumerate(devices):
                if int(d["device"]) == current:
                    best_idx = i
                    break
            self._fps_selector.set_selected_index(best_idx)
        finally:
            self._updating_ui = was_updating

    def _on_resolution_changed(self, selector, res_str):
        if self._updating_ui:
            return
        w, h = res_str.split("x")
        self._app.set_resolution(int(w), int(h))
        # Update FPS options for new resolution (guarded — won't cascade)
        self._refresh_fps_options()

    def _on_fps_changed(self, selector, fps_str):
        if self._updating_ui:
            return
        self._app.set_fps(int(fps_str))

    def _on_format_changed(self, selector, fmt):
        if self._updating_ui:
            return
        self._app.set_output_format(fmt)

    def _on_vcam_device_activate(self, entry):
        self._apply_vcam_device_entry()

    def _on_vcam_device_focus_leave(self, controller):
        self._apply_vcam_device_entry()

    def _apply_vcam_device_entry(self):
        if self._updating_ui or self._vcam_entry is None:
            return
        device = self._vcam_entry.get_text().strip() or VIRTUAL_CAM_DEVICE
        if self._app.set_vcam_device(device):
            self._vcam_entry.set_text(self._app.config.video.vcam_device)

    def _on_model_changed(self, selector, model):
        self._app.set_model(model)

    def _on_quality_changed(self, selector, quality):
        self._app.set_quality(quality)

    def _on_bg_mode_changed(self, s, mode):
        self._sync_background_controls(mode=mode)
        if getattr(self._app, '_restoring', False):
            return
        self._app.set_bg_mode(mode)
        if mode == "replace":
            path = self._bg_image_picker.ensure_default_selected()
            if path:
                self._app.set_bg_image(path)

    def _on_bg_image_selected(self, p, path):
        if getattr(self._app, '_restoring', False):
            return
        self._app.set_bg_image(path)

    def _on_blur_changed(self, s, v):
        self._app.set_blur_intensity(v)

    def _on_blur_dim_changed(self, s, v):
        self._app.set_blur_dim(v)

    def _on_blur_desat_changed(self, s, v):
        self._app.set_blur_desaturate(v)

    def _on_edge_dilate(self, s, v):
        self._app.set_edge_param("dilate_size", int(v))

    def _on_edge_blur(self, s, v):
        self._app.set_edge_param("blur_size", int(v))

    def _on_edge_strength(self, s, v):
        self._app.set_edge_param("sigmoid_strength", v)

    def _on_edge_midpoint(self, s, v):
        self._app.set_edge_param("sigmoid_midpoint", v)

    def _on_skip_interval(self, s, v):
        self._app.set_skip_interval(int(v))

    def _on_ema_weight(self, s, v):
        self._app.set_ema_weight(v)

    def _on_firefox_toggled(self, t, active):
        ok, msg = set_firefox_pipewire(disabled=active)
        if ok:
            self.set_status(msg)
            # Auto-switch format to I420 for Firefox when enabled
            if active:
                for i, d in enumerate(self._format_selector._devices):
                    if d["device"] == "I420":
                        self._format_selector.set_selected_index(i)
                        break
        else:
            self.set_status(f"Firefox config failed: {msg}")

    def _on_mirror_toggled(self, t, active):
        self._app.set_mirror(active)

    def _on_power_save_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_auto_idle(active)

    def _on_edge_refine_toggled(self, t, active):
        self._app.set_edge_refine(active)

    # Beauty presets: (skin_smooth, denoise, enhance, sharpen, edge_darken)
    _BEAUTY_PRESETS = {
        "natural":   {"skin_smooth": 0.3, "denoise": 0.2, "enhance": 0.2, "sharpen": 0.2, "edge_darken": 0.15},
        "broadcast": {"skin_smooth": 0.5, "denoise": 0.3, "enhance": 0.4, "sharpen": 0.3, "edge_darken": 0.3},
        "glamour":   {"skin_smooth": 0.8, "denoise": 0.4, "enhance": 0.6, "sharpen": 0.4, "edge_darken": 0.5},
        "custom":    None,  # Don't change sliders
    }

    def _on_beauty_toggled(self, t, active):
        self._app.set_beautify(active)
        self._beauty_preset.set_sensitive(active)
        for ctrl in self._beauty_controls.values():
            ctrl["toggle"].set_sensitive(active)
            # Slider enabled only if master + individual toggle both on
            ctrl["slider"].set_sensitive(active and ctrl["toggle"].active)
        if active:
            # Apply current preset
            self._on_beauty_preset(None, self._beauty_preset.get_selected_device() or "natural")

    def _on_beauty_preset(self, selector, preset_key):
        self._app.config.video.beauty.preset = preset_key
        save_config(self._app.config)
        values = self._BEAUTY_PRESETS.get(preset_key)
        if values is None:
            return  # Custom — don't touch sliders
        for key, val in values.items():
            ctrl = self._beauty_controls.get(key)
            if ctrl:
                ctrl["toggle"].active = val > 0
                ctrl["slider"]._scale.set_value(val)
                ctrl["slider"].set_sensitive(val > 0 and self._beauty_toggle.active)
                self._app.set_beautify_param(key, val)

    def _on_beauty_effect_toggled(self, toggle, active, key):
        ctrl = self._beauty_controls[key]
        ctrl["slider"].set_sensitive(active and self._beauty_toggle.active)
        if active:
            self._app.set_beautify_param(key, ctrl["slider"].value)
        else:
            self._app.set_beautify_param(key, 0.0)
        # Switch preset to Custom when user manually toggles
        self._beauty_preset.set_selected_index(3)  # Custom

    def _on_beauty_effect_value(self, slider, value, key):
        self._app.set_beautify_param(key, value)
        # Switch preset to Custom when user manually adjusts
        self._beauty_preset.set_selected_index(3)  # Custom

    def _on_autoframe_toggled(self, t, active):
        self._app.set_autoframe(active)
        self._autoframe_mode_selector.set_sensitive(active)
        self._zoom_slider.set_sensitive(active)

    def _on_zoom_changed(self, s, v):
        self._app.set_autoframe_zoom(v)

    def _on_autoframe_mode_changed(self, selector, mode):
        self._app.set_autoframe_mode(mode)

    # --- Meeting ---
    def _on_meeting_toggle(self, btn):
        if self._app.meeting_finalizing:
            self.set_status("Meeting is still finalizing. Please wait...")
            return

        if self._app.meeting_active:
            self._set_meeting_button_state("finalizing")
            self._meeting_btn.set_sensitive(False)
            self.set_status("Finalizing high-accuracy meeting transcript...")

            def _on_finished(notes_path: str, status: str):
                self._meeting_btn.set_sensitive(True)
                self._set_meeting_button_state("idle")
                self._meeting_btn.add_css_class("idle")
                self._meeting_btn.remove_css_class("recording-btn")
                self.set_status(status)

            if not self._app.stop_meeting_async(_on_finished):
                self._meeting_btn.set_sensitive(True)
                self._set_meeting_button_state("idle")
                self._meeting_btn.add_css_class("idle")
                self._meeting_btn.remove_css_class("recording-btn")
                self.set_status("Meeting ended")
        else:
            if self._app.is_recording or self._app.recording_finalizing:
                self.set_status("Stop or finish Rec before starting a meeting")
                return
            if not self._app.dependency_installer.is_available("whisper"):
                block_reason = self._app.dependency_installer.install_block_reason("whisper")
                if block_reason:
                    self.set_status(block_reason)
                    return
                self._pending_meeting_start = True
                self._prompt_dependency_install(
                    "whisper",
                    title="Install meeting transcription files?",
                    reason=(
                        "Meeting transcription is optional and runs locally. "
                        "Install Whisper now to enable Start Meeting with transcription."
                    ),
                )
                return
            filepath = self._app.start_meeting()
            if not filepath:
                self.set_status(self._app.recording_start_error or "Meeting could not start")
                return
            self._set_meeting_button_state("active")
            self._meeting_btn.remove_css_class("idle")
            self._meeting_btn.add_css_class("recording-btn")
            self.set_status(self._meeting_recording_status(filepath))

    def _meeting_recording_status(self, filepath: str) -> str:
        if not self._app.meeting_audio_capture_present:
            return "Meeting started without transcription audio; check audio devices"
        if not self._app.recording_has_audio:
            status = "Meeting MP4 is video only; verify the separate audio capture"
            if self._app.meeting_audio_route_warning:
                status += f"; {self._app.meeting_audio_route_warning}"
            return status
        if self._app.meeting_audio_route_warning:
            return f"Meeting audio: {self._app.meeting_audio_route_warning}"
        return f"Meeting MP4 recording: {filepath}; transcription audio unverified"

    # --- Mic Selection ---
    def _refresh_flatpak_pulse_note(self):
        if self._flatpak_pulse_note is not None:
            self._flatpak_pulse_note.set_visible(flatpak_pulse_socket_requires_reopen())

    def _populate_mics(self):
        try:
            mics = self._app.list_microphones()
            saved = self._app.config.audio.mic_device
            selected_index = next(
                (i for i, mic in enumerate(mics) if mic["device"] == saved),
                None,
            )
            if selected_index is None:
                selected_index = 0
                if IS_LINUX and saved and not saved.isdigit():
                    # Keep this explicit route when discovery cannot see it.
                    # Reopening with a device unplugged must not switch inputs.
                    mics = [mic for mic in mics if mic["device"]]
                    selected_index = len(mics)
                    mics.append({"name": "Saved microphone unavailable", "device": saved})

            self._mic_selector.set_devices(mics)
            if not mics:
                return

            selected_device = mics[selected_index]["device"]
            self._mic_selector.set_selected_index(selected_index)

            # Gtk selects the first row while the dropdown model is installed,
            # before DeviceSelector can observe a change. Keep the persisted and
            # runtime device aligned with what the user sees in that case.
            if selected_device != saved:
                self._app.set_microphone(selected_device)
        except Exception as e:
            print(f"[NV Broadcast] Mic enumeration failed: {e}")

    def _on_mic_changed(self, selector, device):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_microphone(device)
        self.set_status(f"Microphone: {device}")

    def _populate_speakers(self):
        try:
            from nvbroadcast.audio.devices import list_speakers
            spk = list_speakers()
            self._speaker_selector.set_devices(spk)
            saved = self._app.config.audio.speaker_device
            if saved:
                for i, speaker in enumerate(spk):
                    if speaker["device"] == saved:
                        self._speaker_selector.set_selected_index(i)
                        break
        except Exception as e:
            print(f"[NV Broadcast] Speaker enumeration failed: {e}")

    def _on_speaker_changed(self, selector, device):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_speaker_device(device)
        self.set_status(f"Speaker: {device}")

    def _on_meeting_sidebar_toggled(self, btn):
        self._body_flap.set_reveal_flap(btn.get_active())

    def _sync_meeting_flap_state(self, flap, _param):
        self._notes_sidebar_btn.set_active(flap.get_reveal_flap())
        # Libadwaita's modal overlay blocks pointer input, but GTK can still
        # tab to covered controls unless the content is insensitive.
        flap.get_content().set_sensitive(not (
            flap.get_folded() and flap.get_reveal_flap()
        ))

    def reset_live_meeting_view(self):
        self._notes_sidebar_btn.set_active(True)
        self._meeting_summary_label.set_text("Meeting in progress. Transcript updates below.")
        buf = self._meeting_live_view.get_buffer()
        buf.set_text("")

    def update_live_meeting_summary(self, summary: str, transcript: str):
        self._notes_sidebar_btn.set_active(True)
        self._meeting_summary_label.set_text(summary or "Listening...")
        buf = self._meeting_live_view.get_buffer()
        buf.set_text(transcript)

    def load_meeting_sessions(self, sessions):
        while True:
            row = self._meeting_history.get_row_at_index(0)
            if row is None:
                break
            self._meeting_history.remove(row)

        for session in sessions:
            row_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            row_box.set_margin_top(6)
            row_box.set_margin_bottom(6)
            row_box.set_margin_start(6)
            row_box.set_margin_end(6)

            title = Gtk.Label(label=session.title[:80] or session.session_id)
            title.set_xalign(0)
            title.add_css_class("device-label")
            row_box.append(title)

            summary = Gtk.Label(label=session.summary[:140] or "No summary")
            summary.set_xalign(0)
            summary.set_wrap(True)
            summary.add_css_class("dim-label")
            row_box.append(summary)

            row = Gtk.ListBoxRow()
            row.set_child(row_box)
            row._meeting_session = session
            self._meeting_history.append(row)

    def show_meeting_session(self, session):
        self._notes_sidebar_btn.set_active(True)
        self._meeting_summary_label.set_text(session.summary or session.title)
        contents = self._app.load_meeting_file(session.notes_path) or self._app.load_meeting_file(session.transcript_path)
        buf = self._meeting_live_view.get_buffer()
        buf.set_text(contents)

    def _on_meeting_history_selected(self, _listbox, row):
        if row is None or not hasattr(row, "_meeting_session"):
            return
        self.show_meeting_session(row._meeting_session)

    # --- Voice Effects ---
    def _on_vfx_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_voice_fx_enabled(active)
        self._vfx_preset.set_sensitive(active)
        self._vfx_gpu_toggle.set_sensitive(active)
        for slider in self._vfx_sliders.values():
            slider.set_sensitive(active)
        if active:
            self._sync_voice_fx_ui_from_config()

    def _on_vfx_preset(self, selector, preset_name):
        if getattr(self._app, "_restoring", False):
            return
        from nvbroadcast.audio.voice_fx import get_voice_fx_preset
        preset = get_voice_fx_preset(preset_name)
        if preset is not None:
            self._app.set_voice_fx_preset(preset_name)
            # Update sliders
            for key, slider in self._vfx_sliders.items():
                slider._scale.set_value(getattr(preset, key, 0.0))

    def _on_vfx_gpu_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_voice_fx_use_gpu(active)

    def _on_vfx_slider(self, slider, value, key):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_voice_fx_param(key, value)

    # --- Mic Test ---
    def _on_test_source_changed(self, selector, source):
        if hasattr(self, "_mic_test") and self._mic_test.is_recording:
            return
        if source == "processed":
            self._test_status.set_text("Processed test records the meeting mic output.")
        else:
            self._test_status.set_text("Original test records the raw microphone.")

    def _on_test_duration_changed(self, selector, duration):
        if hasattr(self, "_mic_test") and self._mic_test.is_recording:
            return
        label = duration or "30"
        self._test_rec_btn.set_label(f"Record {label}s")

    def _on_test_record(self, btn):
        from nvbroadcast.audio.mic_test import MicTest
        if not hasattr(self, '_mic_test'):
            self._mic_test = MicTest()

        if self._mic_test.is_recording:
            self._test_rec_btn.set_sensitive(False)
            self._test_status.set_text("Finalizing recording...")
            self._mic_test.stop_recording()
            return

        mic = self._mic_selector.get_selected_device() or ""
        duration = int(self._test_duration_selector.get_selected_device() or "30")
        source_mode = self._test_source_selector.get_selected_device() or "processed"
        if source_mode == "processed":
            if IS_MACOS:
                self._test_status.set_text("Processed microphone output is unavailable on macOS. Select Original.")
                return
            if not (self._app.config.audio.noise_removal or self._app.config.audio.voice_fx_enabled):
                self._test_status.set_text("Enable Noise Removal or Voice Effects for Processed test.")
                return
            mic = "nvbroadcast_mic"
        self._test_rec_btn.set_sensitive(True)
        self._test_rec_btn.set_label("Stop Recording")
        self._test_play_btn.set_sensitive(False)
        label = "Processed" if source_mode == "processed" else "Original"
        self._test_status.set_text(f"Recording {label.lower()} sample for up to {duration}s...")

        def on_done():
            self._test_rec_btn.set_sensitive(True)
            self._test_rec_btn.set_label(f"Record {duration}s")
            error = self._mic_test.last_error
            self._test_play_btn.set_sensitive(not error)
            self._test_status.set_text(
                f"Recording failed: {error}" if error else f"{label} sample ready. Click Play."
            )

        self._mic_test.start_recording(mic, duration=duration, on_complete=on_done)
        if not self._mic_test.is_recording:
            self._test_rec_btn.set_label(f"Record {duration}s")
            self._test_status.set_text(f"Recording failed: {self._mic_test.last_error}")

    def _on_test_play(self, btn):
        if not hasattr(self, '_mic_test'):
            return

        speaker = self._speaker_selector.get_selected_device() or self._app.config.audio.speaker_device or ""
        self._test_rec_btn.set_sensitive(False)
        self._test_play_btn.set_sensitive(False)
        self._test_status.set_text("Playing...")

        def on_done():
            current_duration = self._test_duration_selector.get_selected_device() or "30"
            self._test_rec_btn.set_sensitive(True)
            self._test_rec_btn.set_label(f"Record {current_duration}s")
            self._test_play_btn.set_sensitive(True)
            error = self._mic_test.last_error
            self._test_status.set_text(f"Playback failed: {error}" if error else "Ready")

        self._mic_test.play_recording(speaker_device=speaker, on_complete=on_done)
        if not self._mic_test.is_playing:
            on_done()

    def _sync_voice_fx_ui_from_config(self):
        a = self._app.config.audio
        for i, preset in enumerate(getattr(self._vfx_preset, "_devices", [])):
            if preset["device"] == a.voice_fx_preset:
                self._vfx_preset.set_selected_index(i)
                break
        voice_values = {
            "bass_boost": a.voice_fx_bass_boost,
            "treble": a.voice_fx_treble,
            "warmth": a.voice_fx_warmth,
            "compression": a.voice_fx_compression,
            "gate_threshold": a.voice_fx_gate_threshold,
            "gain": a.voice_fx_gain,
        }
        for key, slider in self._vfx_sliders.items():
            slider._scale.set_value(voice_values.get(key, 0.0))

    # --- VU Meter ---
    def _start_vu_meter(self):
        """Poll audio level and update VU meter every 100ms.

        When the bar is empty the label says why, if that is known: the
        selected input's jack is empty ("Not plugged in", checked every 3 s
        off the UI thread) or nothing has come through for a while ("No
        signal"), instead of a silent "-60 dB".
        """
        import threading
        import time
        from gi.repository import GLib
        from nvbroadcast.audio.devices import source_plug_state
        from nvbroadcast.audio.level_monitor import describe_level

        state = {"plug": "", "checking": False, "checked_at": 0.0,
                 "heard_at": time.monotonic()}

        def _check_plug(source):
            try:
                state["plug"] = source_plug_state(source)
            except Exception:
                state["plug"] = ""
            finally:
                state["checking"] = False

        def _update():
            now = time.monotonic()
            if not state["checking"] and now - state["checked_at"] >= 3.0:
                state["checking"] = True
                state["checked_at"] = now
                source = getattr(getattr(self._app.config, "audio", None), "mic_device", "") or ""
                threading.Thread(target=_check_plug, args=(source,), daemon=True).start()

            mon = None
            pipeline = self._app._audio_pipeline
            if pipeline and hasattr(pipeline, '_level_monitor'):
                mon = pipeline._level_monitor
            level_db = None
            if mon:
                level_db = mon.level_db
                if level_db > -59.5:
                    state["heard_at"] = now
                self._vu_meter.set_value(mon.level_normalized)
            else:
                state["heard_at"] = now
                self._vu_meter.set_value(0.0)
            self._vu_db_label.set_text(
                describe_level(level_db, state["plug"], now - state["heard_at"]))
            return True  # Keep polling
        GLib.timeout_add(100, _update)

    # --- Eye Contact ---
    def _refresh_eye_contact_status(self):
        subtitle = {
            "disabled": "Redirect gaze to look at camera",
            "stopped": "Start Broadcast to track eyes",
            "intensity_zero": "Intensity is zero",
            "waiting": "Waiting for eye tracking",
            "tracker_unavailable": "Eye tracking unavailable",
            "no_face": "Waiting for a face",
            "tracking_error": "Eye tracking error",
            "eyes_unclear": "Eyes not clear enough to adjust",
            "outside_range": "Gaze outside adjustment range",
            "adjustment_small": "Tracking; adjustment is small",
            "correcting": "Correction active",
            "invalid_frame": "Waiting for a camera frame",
        }.get(self._app.eye_contact_status.state, "Waiting for eye tracking")
        if self._eye_contact_toggle.get_subtitle() != subtitle:
            self._eye_contact_toggle.set_subtitle(subtitle)

    def _on_eye_contact_toggled(self, t, active):
        self._app.set_eye_contact(active)
        self._eye_contact_mode_selector.set_sensitive(active)
        self._eye_contact_slider.set_sensitive(active)
        self._app.config.video.eye_contact = active
        save_config(self._app.config)
        self._refresh_eye_contact_status()

    def _on_eye_contact_mode_changed(self, selector, mode):
        self._app.set_eye_contact_mode(mode)
        self._refresh_eye_contact_status()

    def _on_eye_contact_intensity(self, s, v):
        self._app.set_eye_contact_intensity(v)
        self._app.config.video.eye_contact_intensity = v
        save_config(self._app.config)
        self._refresh_eye_contact_status()

    # --- Face Relighting ---
    def _on_relighting_toggled(self, t, active):
        self._app.set_relighting(active)
        self._relighting_slider.set_sensitive(active)
        self._app.config.video.relighting = active
        save_config(self._app.config)

    def _on_relighting_intensity(self, s, v):
        self._app.set_relighting_intensity(v)
        self._app.config.video.relighting_intensity = v
        save_config(self._app.config)

    # --- Recording ---
    def _build_recordings_popover(self):
        popover = Gtk.Popover()
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        for edge in ("top", "bottom", "start", "end"):
            getattr(box, f"set_margin_{edge}")(12)
        title = Gtk.Label(label="Recordings", xalign=0)
        title.add_css_class("heading")
        box.append(title)
        location = Gtk.Label(label=str(recordings_directory()), xalign=0)
        location.set_wrap(True)
        location.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        location.set_max_width_chars(28)
        location.set_selectable(True)
        box.append(location)
        self._saved_recording_path = ""
        self._open_recording_btn = Gtk.Button(label="Open last recording")
        self._open_recording_btn.set_sensitive(False)
        self._open_recording_btn.connect(
            "clicked", lambda _: self._open_recording_location(self._saved_recording_path)
        )
        box.append(self._open_recording_btn)
        folder = Gtk.Button(label="Open recordings folder")
        folder.connect("clicked", lambda _: self._open_recording_location(
            str(recordings_directory()), create_directory=True
        ))
        box.append(folder)
        legacy = legacy_recordings_directory()
        if legacy:
            previous = Gtk.Button(label="Open previous Snap recordings")
            previous.connect("clicked", lambda _: self._open_recording_location(str(legacy)))
            box.append(previous)
        popover.set_child(box)
        return popover

    def _open_recording_location(self, path: str, *, create_directory=False):
        self._recordings_menu.popdown()
        if not path:
            return
        try:
            if create_directory:
                Path(path).mkdir(parents=True, exist_ok=True)
            if not Path(path).exists():
                self.set_status(f"Recording location no longer exists: {path}")
                return
            launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(path))
            launcher.launch(self, None, self._on_recording_location_opened)
        except (OSError, GLib.Error) as exc:
            self.set_status(f"Could not open recording location: {exc}")

    def _on_recording_location_opened(self, launcher, result):
        try:
            launcher.launch_finish(result)
        except GLib.Error as exc:
            self.set_status(f"Could not open recording location: {exc.message}")

    def on_recording_error(self, _message: str):
        if self._app.meeting_active:
            self.set_status("Meeting video failed; end the meeting to save available audio")
            return
        self._record_btn.set_label("Rec")
        self._record_btn.add_css_class("idle")
        self._record_btn.remove_css_class("recording-btn")
        self.set_status(
            "Recording stopped after an audio/video error; "
            "restart the app if Rec remains unavailable"
        )

    def on_recording_finalized(self, success: bool, _error: str):
        path = self._app.last_recording_path
        if success and path:
            self._saved_recording_path = path
            self._open_recording_btn.set_sensitive(True)
            self._open_recording_btn.set_tooltip_text(path)
            self.set_status(f"Saved: {path}")
        else:
            self.set_status("Recording saved" if success else "Recording may be incomplete")

    def _on_record_toggle(self, btn):
        if self._app.meeting_active or self._app.meeting_finalizing:
            self.set_status("End the meeting before using Rec")
            return
        if self._app.recording_finalizing:
            self.set_status("Recording is still finalizing")
            return
        if self._app.is_recording:
            finalized = self._app.stop_recording()
            self._record_btn.set_label("Rec")
            self._record_btn.add_css_class("idle")
            self._record_btn.remove_css_class("recording-btn")
            if finalized:
                self.on_recording_finalized(True, "")
            else:
                self.set_status(
                    "Finalizing recording" if self._app.recording_finalizing else
                    "Recording may be incomplete"
                )
        else:
            filepath = self._app.start_recording()
            if not filepath:
                self.set_status(self._app.recording_start_error or "Recording could not start")
                return
            self._record_btn.set_label("Stop Rec")
            self._record_btn.remove_css_class("idle")
            self._record_btn.add_css_class("recording-btn")
            if self._app.recording_has_audio:
                self.set_status(f"Recording to {filepath}")
            else:
                self.set_status("Recording video only; audio unavailable")

    # --- Profiles ---
    def _rebuild_profile_popover(self):
        """(Re)build the profile popover from built-in and saved profiles.

        Called at startup and after saving a profile so a newly saved profile
        appears immediately. Saved profiles with the auto-start opt-in enabled
        are marked with a lightning indicator, keeping the opt-in visible per
        profile.
        """
        from nvbroadcast.core.config import (
            get_builtin_profiles,
            list_profiles,
            load_profile,
        )

        popover = self._profile_popover
        box = self._profile_popover_box
        while box.get_first_child() is not None:
            box.remove(box.get_first_child())

        # Built-in profiles
        for name, info in get_builtin_profiles().items():
            btn = Gtk.Button(label=f"{name}")
            btn.set_tooltip_text(info["description"])
            btn.add_css_class("flat")
            btn.connect("clicked", self._on_profile_selected, name, popover)
            box.append(btn)

        # Separator
        box.append(Gtk.Separator())

        # User profiles
        for name in list_profiles():
            loaded = load_profile(name)
            label = f"{name} ⚡" if (loaded and loaded.auto_start_on_select) else name
            btn = Gtk.Button(label=label)
            btn.add_css_class("flat")
            btn.connect("clicked", self._on_user_profile_selected, name, popover)
            box.append(btn)

        # Save current as profile / Reset to Defaults
        save_btn = Gtk.Button(label="Save Current as Profile...")
        save_btn.add_css_class("flat")
        save_btn.connect("clicked", self._on_save_profile, popover)
        reset_btn = Gtk.Button(label="Reset to Defaults")
        reset_btn.add_css_class("flat")
        reset_btn.connect("clicked", self._on_reset_defaults, popover)
        box.append(Gtk.Separator())
        box.append(save_btn)
        box.append(reset_btn)

    def _on_profile_selected(self, btn, name, popover):
        from nvbroadcast.core.config import apply_builtin_profile, save_config
        if not apply_builtin_profile(self._app.config, name):
            return
        self._app.config.current_profile = name
        save_config(self._app.config)
        self._app.restore_current_config()
        self._set_profile_name(name)
        popover.popdown()
        self.set_status(f"Switched to {name} profile")

    def _on_user_profile_selected(self, btn, name, popover):
        from copy import deepcopy

        from nvbroadcast.core.config import load_profile, save_config
        loaded = load_profile(name)
        if loaded:
            loaded.ui_card_expanded = dict(self._app.config.ui_card_expanded)
            loaded.hotkeys = deepcopy(self._app.config.hotkeys)
            self._app.config = loaded
            self._app.config.current_profile = name
            save_config(self._app.config)
            self._app.restore_current_config()
            if loaded.auto_mode:
                self._app.set_auto_mode_enabled(True)
            self._set_profile_name(name)
            popover.popdown()
            self.set_status(f"Switched to {name} profile")
            # The application owns pipeline state. Keep the controls aligned
            # before deciding whether this profile should start a stopped app.
            if self._app._streaming:
                self._streaming = True
                self._stream_btn.set_label("Stop Broadcast")
                self._stream_btn.remove_css_class("suggested-action")
                self._stream_btn.add_css_class("destructive-action")
            elif loaded.auto_start_on_select:
                self._on_stream_toggle(self._stream_btn)

    def _on_save_profile(self, btn, popover):
        popover.popdown()
        # Show a simple dialog to get profile name
        dialog = Gtk.MessageDialog(
            transient_for=self,
            modal=True,
            message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.OK_CANCEL,
            text="Save Profile",
            secondary_text="Enter a name for this profile:",
        )
        entry = Gtk.Entry()
        entry.set_placeholder_text("e.g. My Meeting Setup")
        dialog.get_content_area().append(entry)
        # Explicit per-profile opt-in (default off). Selecting this profile
        # later starts the broadcast only when this is checked.
        optin = Gtk.CheckButton(label="Start broadcast when this profile is selected")
        # New profiles always default off; never inherit the current config's
        # opt-in (prefill only when explicitly editing an existing profile).
        optin.set_active(False)
        dialog.get_content_area().append(optin)
        dialog.connect("response", self._on_save_profile_response, entry, optin)
        dialog.present()

    def _on_save_profile_response(self, dialog, response, entry, optin):
        if response == Gtk.ResponseType.OK:
            name = entry.get_text().strip()
            if name:
                from nvbroadcast.core.config import save_profile, save_config
                # Explicit opt-in chosen in the dialog; never inferred from
                # transient runtime state (self._streaming is not consulted).
                self._app.config.auto_start_on_select = optin.get_active()
                save_profile(name, self._app.config)
                self._app.config.current_profile = name
                save_config(self._app.config)
                self._set_profile_name(name)
                self.set_status(f"Profile saved: {name}")
                self._rebuild_profile_popover()
        dialog.destroy()

    def _on_reset_defaults(self, btn, popover):
        from nvbroadcast.core.config import build_default_config, save_config
        reset = build_default_config(self._app.config)
        reset.current_profile = "Default"
        self._app.config = reset
        save_config(reset)
        self._app.restore_current_config()
        if reset.auto_mode:
            self._app.set_auto_mode_enabled(True)
        self._set_profile_name("Default")
        popover.popdown()
        self.set_status("Settings reset to defaults")

    def _apply_config_to_ui(self, config):
        """Apply a config to all UI controls (after profile switch)."""
        v = config.video
        a = config.audio
        # Eye contact
        self._eye_contact_toggle.active = v.eye_contact
        eye_mode_map = {"natural": 0, "gaze_lock": 1}
        self._eye_contact_mode_selector.set_selected_index(
            eye_mode_map.get(v.eye_contact_mode, 0)
        )
        self._eye_contact_mode_selector.set_sensitive(v.eye_contact)
        self._eye_contact_slider.set_sensitive(v.eye_contact)
        self._eye_contact_slider._scale.set_value(v.eye_contact_intensity)
        # Relighting
        self._relighting_toggle.active = v.relighting
        self._relighting_slider.set_sensitive(v.relighting)
        self._relighting_slider._scale.set_value(v.relighting_intensity)
        # Background
        self._bg_toggle.active = v.background_removal
        # Mirror
        self._mirror_toggle.active = v.mirror
        self._power_save_toggle.active = getattr(config, "auto_idle", True)
        # Auto frame
        self._autoframe_toggle.active = v.auto_frame
        self._zoom_slider._scale.set_value(v.auto_frame_zoom)
        mode_map = {"center": 0, "stable": 1}
        self._autoframe_mode_selector.set_selected_index(mode_map.get(v.auto_frame_mode, 0))
        self._autoframe_mode_selector.set_sensitive(v.auto_frame)
        self._zoom_slider.set_sensitive(v.auto_frame)
        # Beauty
        self._beauty_toggle.active = v.beauty.enabled
        self._beauty_preset.set_sensitive(v.beauty.enabled)
        preset_map = {"natural": 0, "broadcast": 1, "glamour": 2, "custom": 3}
        if v.beauty.preset in preset_map:
            self._beauty_preset.set_selected_index(preset_map[v.beauty.preset])
        for key, ctrl in self._beauty_controls.items():
            value = float(getattr(v.beauty, key))
            ctrl["toggle"].active = value > 0.0
            ctrl["toggle"].set_sensitive(v.beauty.enabled)
            ctrl["slider"]._scale.set_value(value)
            ctrl["slider"].set_sensitive(v.beauty.enabled and value > 0.0)
        # Apply effects to backend
        self._app._eye_contact.enabled = v.eye_contact
        self._app._eye_contact.intensity = v.eye_contact_intensity
        self._app._eye_contact.mode = v.eye_contact_mode
        self._app._relighter.enabled = v.relighting
        self._app._relighter.intensity = v.relighting_intensity
        self._app._mirror = v.mirror
        self._app._video_effects.enabled = v.background_removal
        self._app._beautifier.enabled = v.beauty.enabled
        self._app._beautifier.skin_smooth = v.beauty.skin_smooth
        self._app._beautifier.denoise = v.beauty.denoise
        self._app._beautifier.enhance = v.beauty.enhance
        self._app._beautifier.sharpen = v.beauty.sharpen
        self._app._beautifier.edge_darken = v.beauty.edge_darken
        self._app._autoframe.enabled = v.auto_frame
        self._app._autoframe.mode = v.auto_frame_mode
        self._noise_toggle.active = a.noise_removal
        self._noise_slider.set_sensitive(a.noise_removal)
        self._noise_slider._scale.set_value(a.noise_intensity)
        # Toggle on = "auto" (prefer DeepFilterNet, fall back to RNNoise);
        # toggle off = pin the classic RNNoise engine.
        self._noise_ai_toggle.active = a.noise_engine in ("auto", "deepfilter")
        self._noise_ai_toggle.set_sensitive(a.noise_removal)
        self._speaker_toggle.active = a.speaker_denoise and not IS_MACOS
        self._vfx_toggle.active = a.voice_fx_enabled
        self._vfx_preset.set_sensitive(a.voice_fx_enabled)
        self._vfx_gpu_toggle.active = a.voice_fx_use_gpu
        self._vfx_gpu_toggle.set_sensitive(a.voice_fx_enabled)
        self._sync_voice_fx_ui_from_config()
        for slider in self._vfx_sliders.values():
            slider.set_sensitive(a.voice_fx_enabled)
        if a.mic_device:
            for i, mic in enumerate(getattr(self._mic_selector, "_devices", [])):
                if mic["device"] == a.mic_device:
                    self._mic_selector.set_selected_index(i)
                    break
        if a.speaker_device:
            for i, speaker in enumerate(getattr(self._speaker_selector, "_devices", [])):
                if speaker["device"] == a.speaker_device:
                    self._speaker_selector.set_selected_index(i)
                    break
        self._set_profile_name(config.current_profile or "Default")
        self._app._update_pipeline_mode()
        print(f"[NV Broadcast] Profile applied: bg={v.background_removal}, eye={v.eye_contact}, relight={v.relighting}, beauty={v.beauty.enabled}")

    def _on_noise_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_noise_removal(active)
        self._noise_slider.set_sensitive(active)
        self._noise_ai_toggle.set_sensitive(active)

    def _on_noise_engine_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_noise_engine("auto" if active else "rnnoise")

    def _on_noise_intensity_changed(self, s, v):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_noise_intensity(v)

    def _on_speaker_toggled(self, t, active):
        if getattr(self._app, "_restoring", False):
            return
        self._app.set_speaker_denoise(active)

    # --- Public ---
    def _apply_camera_devices(self, snapshot: _CameraRefreshSnapshot) -> bool:
        """Reconcile a completed camera probe on the GTK main thread."""
        cameras = [
            {"name": name, "device": device}
            for name, device in snapshot.cameras
        ]
        capabilities = {
            capability.device: capability
            for capability in snapshot.capabilities
        }
        selected = self._camera_selector.get_selected_device()
        self._camera_selector.set_devices(cameras)
        available = {camera["device"] for camera in cameras}

        desired = ""
        if selected in available:
            desired = selected
        elif self._app.config.video.camera_device in available:
            desired = self._app.config.video.camera_device
        elif cameras:
            desired = cameras[0]["device"]

        if desired:
            self._camera_selector.set_selected_device(desired)
            # Replacing a selector model intentionally blocks its callback, so
            # synchronize camera capabilities here instead of switching the
            # live pipeline or overwriting the user's saved preferred camera.
            capability = capabilities[desired]
            self.sync_video_input_controls(
                self._app.config,
                camera_device=desired,
                camera_modes=capability.modes,
                supported_mode=capability.display_mode,
            )
        return bool(cameras)

    def _request_camera_refresh(self, reason: str) -> bool:
        """Start one serialized camera probe outside the GTK main thread."""
        if self._camera_refresh_shutdown or not self._camera_refresh_mapped:
            return False
        if self._camera_refresh_in_flight:
            # Preserve an explicit user request when map/retry requests overlap.
            if self._camera_refresh_pending_reason != "manual" or reason == "manual":
                self._camera_refresh_pending_reason = reason
            return False

        self._camera_refresh_in_flight = True
        generation = self._camera_refresh_generation
        requested_mode = (
            int(self._app.config.video.width),
            int(self._app.config.video.height),
            int(self._app.config.video.fps),
        )
        window_ref = weakref.ref(self)

        def _probe() -> None:
            try:
                snapshot = _probe_camera_refresh(requested_mode)
            except Exception as exc:
                print(f"[NV Broadcast] Camera enumeration failed: {exc}")
                snapshot = _CameraRefreshSnapshot((), (), requested_mode)

            window = window_ref()
            if window is not None:
                GLib.idle_add(
                    window._finish_camera_refresh,
                    generation,
                    reason,
                    snapshot,
                )

        threading.Thread(
            target=_probe,
            name="nvbroadcast-camera-refresh",
            daemon=True,
        ).start()
        return True

    def _finish_camera_refresh(
        self,
        generation: int,
        reason: str,
        snapshot: _CameraRefreshSnapshot,
    ) -> bool:
        """Apply a worker result unless its window lifecycle is stale."""
        self._camera_refresh_in_flight = False
        pending_reason = self._camera_refresh_pending_reason
        self._camera_refresh_pending_reason = None

        current = (
            generation == self._camera_refresh_generation
            and self._camera_refresh_mapped
            and not self._camera_refresh_shutdown
        )
        requested_mode = (
            int(self._app.config.video.width),
            int(self._app.config.video.height),
            int(self._app.config.video.fps),
        )
        if current and snapshot.requested_mode != requested_mode:
            # A control change made this worker's capability choice obsolete.
            # Queue a fresh worker instead of probing from GTK or applying an
            # old supported-mode choice to the current controls.
            current = False
            pending_reason = pending_reason or reason
        found = False
        had_cameras = bool(getattr(self._camera_selector, "_devices", []))
        if current:
            found = self._apply_camera_devices(snapshot)
            if reason == "manual":
                if found:
                    self.set_status("Camera list refreshed")
                else:
                    self.set_status(_CAMERA_RETRY_STATUS)
            elif (
                found
                and not had_cameras
                and (
                    reason == "retry"
                    or (
                        reason == "map"
                        and self._status_bar.get_text() == _CAMERA_RETRY_STATUS
                    )
                )
            ):
                self.set_status("Camera detected. Source list refreshed.")

        if (
            pending_reason is not None
            and self._camera_refresh_mapped
            and not self._camera_refresh_shutdown
        ):
            self._request_camera_refresh(pending_reason)
        elif current and not found:
            self._schedule_camera_refresh()
        return False

    def _schedule_camera_refresh(self) -> None:
        if (
            self._camera_refresh_source_id
            or self._camera_refresh_shutdown
            or not self._camera_refresh_mapped
        ):
            return

        window_ref = weakref.ref(self)

        def _retry() -> bool:
            window = window_ref()
            if window is None:
                return False
            window._camera_refresh_source_id = 0
            return window._retry_camera_refresh()

        self._camera_refresh_source_id = GLib.timeout_add_seconds(
            _CAMERA_REFRESH_RETRY_SECONDS,
            _retry,
        )

    def _retry_camera_refresh(self) -> bool:
        self._request_camera_refresh("retry")
        return False

    def _on_camera_refresh_mapped(self, *_args) -> None:
        if self._camera_refresh_shutdown:
            return
        self._camera_refresh_mapped = True
        self._camera_refresh_generation += 1
        self._cancel_camera_refresh_timer()
        self._request_camera_refresh("map")

    def _on_camera_refresh_unmapped(self, *_args) -> None:
        self._camera_refresh_mapped = False
        self.stop_camera_refresh()

    def _on_camera_refresh_clicked(self, _button) -> None:
        self._cancel_camera_refresh_timer()
        if self._camera_refresh_shutdown or not self._camera_refresh_mapped:
            return
        self.set_status("Refreshing camera list...")
        self._request_camera_refresh("manual")

    def _cancel_camera_refresh_timer(self) -> None:
        if self._camera_refresh_source_id:
            GLib.source_remove(self._camera_refresh_source_id)
            self._camera_refresh_source_id = 0

    def stop_camera_refresh(self, *, shutdown: bool = False) -> None:
        """Invalidate scheduled and in-flight discovery for this lifecycle."""
        self._cancel_camera_refresh_timer()
        self._camera_refresh_generation += 1
        self._camera_refresh_pending_reason = None
        if shutdown:
            self._camera_refresh_shutdown = True
            self._camera_refresh_mapped = False

    def _update_gpu_info(self):
        gpus = detect_gpus()
        if gpus:
            compute = select_compute_gpu(gpus, self._app.config.compute_gpu)
            lines = [
                f"GPU {g.index}: {g.name}"
                f"{' [Compute]' if compute and g.index == compute.index else ' [Display]'}"
                for g in gpus
            ]
            self._gpu_label.set_text("\n".join(lines))
        else:
            self._gpu_label.set_text("No NVIDIA GPUs detected")
        self._compact_gpu_label.set_text(self._gpu_label.get_text())

    def restore_settings(self, config):
        """Restore saved settings to all UI controls."""
        v = config.video
        a = config.audio
        mode_key = "auto" if config.auto_mode else (
            config.mode_key or self._profile_and_comp_to_mode(
                config.performance_profile, config.compositing
            )
        )

        self.sync_video_input_controls(config)
        self._sync_card_states(config)
        self._sync_compute_focus_selector()
        if self._gpu_selector is not None:
            self._gpu_selector.set_selected_index(config.compute_gpu)
        self._update_gpu_info()

        # Model (0=rvm, 1=isnet, 2=birefnet)
        model_map = {"rvm": 0, "isnet": 1, "birefnet": 2}
        if v.model in model_map:
            self._model_selector.set_selected_index(model_map[v.model])

        # Quality preset (0=perf, 1=balanced, 2=quality, 3=ultra)
        quality_map = {"performance": 0, "balanced": 1, "quality": 2, "ultra": 3}
        if v.quality_preset in quality_map:
            self._quality_selector.set_selected_index(quality_map[v.quality_preset])

        for i, d in enumerate(self._mode_devices):
            if d["device"] == mode_key:
                self._profile_selector.set_selected_index(i)
                break

        resolved_mode = config.mode_key or self._profile_and_comp_to_mode(
            config.performance_profile, config.compositing
        )
        is_premium = resolved_mode in ("killer", "zeus")
        self._edge_refine_toggle.set_visible(is_premium)
        self._edge_refine_toggle.set_sensitive(is_premium)
        desired = is_premium and config.premium_edge_refine
        if self._edge_refine_toggle.active != desired:
            self._edge_refine_toggle.active = desired

        # Background mode (0=blur, 1=replace, 2=remove)
        mode_map = {"blur": 0, "replace": 1, "remove": 2}
        if v.background_mode in mode_map:
            self._bg_mode._dropdown.set_selected(mode_map[v.background_mode])

        # Background image path
        if v.background_image:
            self._bg_image_picker.set_selected_path(v.background_image)

        # Sliders
        self._blur_slider._scale.set_value(v.blur_intensity)
        self._blur_dim_slider._scale.set_value(getattr(v, "blur_dim", 0.0))
        self._blur_desat_slider._scale.set_value(getattr(v, "blur_desaturate", 0.0))
        self._zoom_slider._scale.set_value(v.auto_frame_zoom)
        mode_map = {"center": 0, "stable": 1}
        self._autoframe_mode_selector.set_selected_index(mode_map.get(v.auto_frame_mode, 0))
        self._autoframe_mode_selector.set_sensitive(v.auto_frame)
        self._zoom_slider.set_sensitive(v.auto_frame)

        # Advanced edge tuning
        self._edge_dilate._scale.set_value(v.edge.dilate_size)
        self._edge_blur._scale.set_value(v.edge.blur_size)
        self._edge_strength._scale.set_value(v.edge.sigmoid_strength)
        self._edge_midpoint._scale.set_value(v.edge.sigmoid_midpoint)

        # Apply toggle and mode sensitivity together so restored non-blur
        # modes never expose sliders that have no effect.
        self._bg_toggle.active = v.background_removal
        self._sync_background_controls(
            enabled=v.background_removal,
            mode=v.background_mode,
        )

        if v.auto_frame:
            self._autoframe_toggle.active = True
            self._autoframe_mode_selector.set_sensitive(True)
            self._zoom_slider.set_sensitive(True)

        if a.noise_removal:
            self._noise_toggle.active = True
            self._noise_slider.set_sensitive(True)

        if a.speaker_denoise and not IS_MACOS:
            self._speaker_toggle.active = True
        self._vfx_toggle.active = a.voice_fx_enabled
        self._vfx_preset.set_sensitive(a.voice_fx_enabled)
        self._vfx_gpu_toggle.active = a.voice_fx_use_gpu
        self._vfx_gpu_toggle.set_sensitive(a.voice_fx_enabled)
        self._sync_voice_fx_ui_from_config()
        for slider in self._vfx_sliders.values():
            slider.set_sensitive(a.voice_fx_enabled)
        if a.speaker_device:
            for i, speaker in enumerate(getattr(self._speaker_selector, "_devices", [])):
                if speaker["device"] == a.speaker_device:
                    self._speaker_selector.set_selected_index(i)
                    break

        # Eye contact
        self._eye_contact_toggle.active = v.eye_contact
        self._eye_contact_mode_selector.set_sensitive(v.eye_contact)
        self._eye_contact_slider.set_sensitive(v.eye_contact)
        eye_mode_map = {"natural": 0, "gaze_lock": 1}
        self._eye_contact_mode_selector.set_selected_index(
            eye_mode_map.get(v.eye_contact_mode, 0)
        )
        self._eye_contact_slider._scale.set_value(v.eye_contact_intensity)

        # Relighting
        if v.relighting:
            self._relighting_toggle.active = True
            self._relighting_slider.set_sensitive(True)
        self._relighting_slider._scale.set_value(v.relighting_intensity)

        # Beauty
        self._beauty_toggle.active = v.beauty.enabled
        self._beauty_preset.set_sensitive(v.beauty.enabled)
        preset_map = {"natural": 0, "broadcast": 1, "glamour": 2, "custom": 3}
        if v.beauty.preset in preset_map:
            self._beauty_preset.set_selected_index(preset_map[v.beauty.preset])
        for key, ctrl in self._beauty_controls.items():
            value = float(getattr(v.beauty, key))
            ctrl["toggle"].active = value > 0.0
            ctrl["toggle"].set_sensitive(v.beauty.enabled)
            ctrl["slider"]._scale.set_value(value)
            ctrl["slider"].set_sensitive(v.beauty.enabled and value > 0.0)

        # Mirror
        self._mirror_toggle.active = v.mirror
        self._power_save_toggle.active = getattr(config, "auto_idle", True)
        self._set_profile_name(config.current_profile or "Default")
        self.sync_hotkey_settings()

    def sync_video_input_controls(
        self,
        config,
        camera_device: str | None = None,
        *,
        camera_modes: tuple[_CameraModeSnapshot, ...] | None = None,
        supported_mode: tuple[int, int, int] | None = None,
    ):
        """Sync camera, resolution, FPS, and format selectors from config."""
        self._updating_ui = True
        try:
            camera_device = camera_device or config.video.camera_device
            self._camera_selector.set_selected_device(camera_device)

            if camera_modes is None:
                self._camera_modes = list_camera_modes(camera_device)
            else:
                self._camera_modes = [
                    {
                        "width": mode.width,
                        "height": mode.height,
                        "fps": list(mode.fps),
                    }
                    for mode in camera_modes
                ]
            control_width = config.video.width
            control_height = config.video.height
            control_fps = config.video.fps
            if supported_mode is not None:
                control_width, control_height, control_fps = supported_mode
            elif self._camera_modes:
                supported = select_camera_mode(
                    camera_device,
                    control_width,
                    control_height,
                    control_fps,
                )
                control_width = supported["width"]
                control_height = supported["height"]
                control_fps = supported["fps"]

            res_devices = self._camera_resolution_devices()
            self._res_selector.set_devices(res_devices)
            self._res_selector.set_selected_device(
                f"{control_width}x{control_height}"
            )

            self._refresh_fps_options(
                width=control_width,
                height=control_height,
                fps=control_fps,
            )
            self._fps_selector.set_selected_device(str(control_fps))

            fmt_map = {"YUY2": 0, "I420": 1, "NV12": 2}
            if config.video.output_format in fmt_map:
                self._format_selector.set_selected_index(fmt_map[config.video.output_format])
            if self._vcam_entry is not None:
                self._vcam_entry.set_text(config.video.vcam_device)
        finally:
            self._updating_ui = False

    def _show_about(self, button):
        # Load app icon from installed assets or source tree.
        icon_path = find_app_icon()
        icon_name = APP_ID
        if icon_path is not None and icon_path.exists():
            # Register the icon with GTK's icon theme so AboutWindow can find it
            display = self.get_display()
            if display:
                icon_theme = Gtk.IconTheme.get_for_display(display)
                icon_theme.add_search_path(str(icon_path.parent))

        about = Adw.AboutWindow(
            transient_for=self,
            application_name=APP_NAME,
            application_icon=icon_name,
            version=__import__("nvbroadcast").__version__,
            developer_name="doczeus",
            website="https://nvbroadcast.com",
            support_url="https://github.com/sponsors/Hkshoonya",
            issue_url="https://github.com/Hkshoonya/nvidia-broadcast-linux/issues",
            license_type=Gtk.License.GPL_3_0,
            copyright="Copyright (c) 2026 doczeus",
            developers=["Code by doczeus https://github.com/Hkshoonya"],
            comments=(
                "Unofficial NVIDIA Broadcast for Linux and other OS.\n\n"
                "AI-powered virtual camera with background removal, blur, "
                "replacement, auto-framing, video enhancement, and noise "
                "cancellation using GPU-accelerated deep learning.\n\n"
                "9 processing modes including Killer, Zeus, and DocZeus "
                "with fused CUDA kernels and edge refinement.\n\n"
                "Code and original app by doczeus | AI Powered"
            ),
        )
        if hasattr(about, "add_credit_section"):
            maintainers, *contributions = app_credit_sections()
            about.add_credit_section(*maintainers)
            about.add_credit_section("Project Sponsors", _APP_SPONSORS)
            for title, credits in contributions:
                about.add_credit_section(title, credits)
        about.add_link("Sponsor on GitHub", "https://github.com/sponsors/Hkshoonya")
        about.present()

    def _open_update_release(self, button):
        if not self._update_url:
            return
        Gio.AppInfo.launch_default_for_uri(self._update_url, None)

    def set_update_available(self, version: str, label: str, tooltip: str, url: str):
        self._update_url = url
        if version and version not in label:
            self._update_full_label = f"{label} v{version}"
        else:
            self._update_full_label = label
        self._refresh_update_button_label(self._compact_controls)
        self._update_btn.set_tooltip_text(f"{self._update_full_label}. {tooltip}")
        self._update_btn.set_visible(True)

    def rebuild_mode_selector(
        self,
        compositing: str,
        profile: str,
        *,
        availability_snapshot: dict[str, object] | None = None,
    ):
        """Rebuild the Mode dropdown with currently available backends."""
        _ = compositing, profile
        if availability_snapshot is not None:
            self._mode_availability_snapshot = availability_snapshot
            self._mode_availability_ready = True
        snapshot = self._mode_availability_snapshot if self._mode_availability_ready else None
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("gpu_index") != max(0, int(self._app.config.compute_gpu))
        ):
            snapshot = None
            self._mode_availability_snapshot = None
            self._mode_availability_ready = False
        self._mode_devices = self._build_mode_devices(snapshot)
        self._profile_selector.set_devices(self._mode_devices)
        self._sync_mode_selector()
        if (
            snapshot is None
            and not getattr(self._app, "_restoring", False)
            and getattr(self._app, "_window", None) is self
        ):
            self._app._refresh_mode_availability_async(self._app.config.compute_gpu)

    def _on_freeze_toggled(self, btn):
        self._preview_frozen = btn.get_active()
        self._refresh_freeze_button_label()
        # Pause the actual pipeline (freeze vcam output + skip processing)
        if self._app._video_pipeline:
            self._app._video_pipeline.set_paused(self._preview_frozen)

    def _on_hide_toggled(self, btn):
        hidden = btn.get_active()
        if self._tiny_preview_active and not self._applying_auto_preview:
            # A manual choice takes precedence when this short layout ends.
            self._preview_auto_hidden = False
        if hidden and not self._applying_auto_preview:
            self._preview_restore_position = self._preview_paned.get_position()
        self._preview_frame.set_visible(not hidden)
        self._refresh_hide_button_label()
        # A hidden preview cannot be paused. Removing the disabled secondary
        # action gives the primary Show Preview button the full compact row,
        # including on the packaged GTK runtime where the content width is
        # tighter than the host layout test.
        self._freeze_btn.set_visible(not hidden)
        self._freeze_btn.set_sensitive(not hidden)
        self._preview_paned.set_position(
            40 if hidden else self._preview_restore_position
        )

    def _sync_tally(self, *_args):
        on_air = self._stream_btn.get_label() == "Stop Broadcast"
        self._tally_label.set_text("On air" if on_air else "Off air")
        for widget in (self._tally_lamp, self._tally_label):
            if on_air:
                widget.add_css_class("on-air")
            else:
                widget.remove_css_class("on-air")
        self._preview.set_on_air(on_air)

    def update_preview(self, texture):
        if not self._preview_frozen:
            self._preview.update_texture(texture)

    def set_status(self, text: str):
        self._status_bar.set_text(text)
        self._status_bar.set_tooltip_text(text)

    def bind_dependency_installer(self, installer):
        self._installer = installer
        installer.connect("job-started", self._on_install_job_started)
        installer.connect("job-progress", self._on_install_job_progress)
        installer.connect("job-completed", self._on_install_job_completed)

    def show_advisory(self, key: str, title: str, reason: str):
        if key in self._shown_advisories:
            return
        self._shown_advisories.add(key)
        dialog = Gtk.MessageDialog(
            transient_for=self,
            modal=True,
            message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.OK,
            text=title,
            secondary_text=reason,
        )
        dialog.connect("response", lambda d, *_: d.destroy())
        dialog.present()

    def _prompt_dependency_install(self, install_key: str, title: str, reason: str):
        meta = self._app.dependency_installer.describe(install_key)
        dialog = Gtk.MessageDialog(
            transient_for=self,
            modal=True,
            message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.NONE,
            text=title,
            secondary_text=(
                f"{reason}\n\n"
                f"Package: {meta['title']}\n"
                f"Download size: {meta['size']}\n"
                f"{meta['summary']}\n\n"
                "Install runs in the background. Skip keeps the app on the current working setup."
            ),
        )
        dialog.add_button("Skip", Gtk.ResponseType.CANCEL)
        dialog.add_button("Install", Gtk.ResponseType.OK)
        dialog.connect("response", self._on_dependency_install_response, install_key)
        dialog.present()

    def _on_dependency_install_response(self, dialog, response, install_key: str):
        dialog.destroy()
        if response != Gtk.ResponseType.OK:
            self._pending_meeting_start = False
            self._pending_mode_key = ""
            self.set_status("Optional runtime install skipped")
            return
        if not self._app.dependency_installer.start_install(install_key):
            reason = self._app.dependency_installer.install_block_reason(install_key)
            self.set_status(reason or "Another optional runtime install is already running")

    def _dismiss_install_banner(self, _button):
        self._stop_install_pulse()
        self._install_revealer.set_reveal_child(False)

    def _start_install_pulse(self):
        if self._install_pulse_id:
            return

        def _pulse():
            self._install_progress.pulse()
            return self._install_revealer.get_reveal_child()

        self._install_pulse_id = GLib.timeout_add(120, _pulse)

    def _stop_install_pulse(self):
        if self._install_pulse_id:
            GLib.source_remove(self._install_pulse_id)
            self._install_pulse_id = 0

    def _on_install_job_started(self, _installer, key: str, text: str):
        invalidate = getattr(self._app, "_invalidate_mode_availability", None)
        if callable(invalidate):
            invalidate(self._app.config.compute_gpu)
        meta = self._app.dependency_installer.describe(key)
        self._install_title.set_text(meta["title"])
        self._install_detail.set_text(text)
        self._install_progress.set_fraction(0.0)
        self._install_close_btn.set_sensitive(False)
        self._install_revealer.set_reveal_child(True)
        self._start_install_pulse()
        self.set_status(text)

    def _on_install_job_progress(self, _installer, _key: str, text: str, fraction: float):
        self._install_detail.set_text(text)
        if fraction >= 0.0:
            self._stop_install_pulse()
            self._install_progress.set_fraction(fraction)
        else:
            self._start_install_pulse()
        self.set_status(text)

    def _on_install_job_completed(self, _installer, _key: str, success: bool, text: str):
        self._stop_install_pulse()
        self._install_progress.set_fraction(1.0 if success else 0.0)
        self._install_detail.set_text(text)
        self._install_close_btn.set_sensitive(True)
        self.set_status(text)

        restart_pending = success and _installer.restart_pending(_key)
        if restart_pending:
            self._pending_mode_key = ""
        elif not success:
            self._pending_mode_key = ""

        refresh = getattr(self._app, "_refresh_mode_availability_async", None)
        if callable(refresh):
            refresh(self._app.config.compute_gpu)
        else:
            self.rebuild_mode_selector(
                self._app.config.compositing,
                self._app.config.performance_profile,
            )

        if success and not restart_pending and self._pending_meeting_start:
            self._pending_meeting_start = False
            if self._app.is_recording or self._app.recording_finalizing:
                self.set_status("Stop or finish Rec before starting a meeting")
                return
            filepath = self._app.start_meeting()
            if not filepath:
                self.set_status(self._app.recording_start_error or "Meeting could not start")
                return
            self._set_meeting_button_state("active")
            self._meeting_btn.remove_css_class("idle")
            self._meeting_btn.add_css_class("recording-btn")
            self.set_status(self._meeting_recording_status(filepath))
        else:
            self._pending_meeting_start = False

    def _complete_pending_mode_after_refresh(self) -> None:
        """Resume a successful optional-runtime selection from its snapshot."""
        pending_mode = self._pending_mode_key
        if not pending_mode:
            return
        state = self._snapshot_mode_state(pending_mode)
        if state is None:
            return
        self._pending_mode_key = ""
        if state.get("unsupported") or state.get("missing"):
            self._sync_mode_selector()
            return
        for index, device in enumerate(self._mode_devices):
            if device["device"] == pending_mode:
                self._profile_selector.set_selected_index(index)
                break
        self._on_mode_changed_selector(self._profile_selector, pending_mode)
