# What's New

## Unreleased

Changes accepted after the v1.5.6 release freeze will be recorded here.

## v1.5.6 - Reliability, Diagnostics, and Smoother Video

**Release candidate prepared December 26, 2026.** The exact package and Store
qualification is tracked in
[#245](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/245).
[v1.5.5](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.5)
remains the public release until those checks and candidate observation finish.

- **Smooth supported CUDA background replacement.** DocZeus and supported
  CUDA replace modes overlap ordered inference and matte work with compositing,
  while preserving each frame's pixels, capture timestamp, recording event and
  capture generation. Stale or incomplete delayed output is dropped, worker
  retirement stays nonblocking, and CPU and TensorRT modes remain serial. Set
  `NVBROADCAST_PIPELINED_INFERENCE=0` to retain the serial CUDA path
  ([#220](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/220)).
- **Make live video state truthful and recoverable.** Report effect failures
  and later recovery, count GPU-path output FPS without retaining stale values,
  cancel inline GPU inference during Quit, retry a busy camera in the same
  mode, and tolerate a bounded number of malformed startup JPEG frames. Valid
  cameras from partial V4L2 listings remain visible, Pause View keeps recording
  its displayed frame, and live background and Eye Contact handoffs use current
  frame state
  ([#228](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/228),
  [#236](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/236),
  [#237](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/237),
  [#240](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/240),
  [#252](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/252),
  [#258](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/258),
  [#259](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/259),
  [#260](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/260)).
- **Preserve settings and explain unavailable inputs.** Keep `config.toml` in
  place until its replacement is ready, serialize saves, recover the newest
  usable backup, retain an unplugged named Linux microphone until the user
  chooses another source, and explain empty microphone meter states. SIGTERM
  and SIGINT now follow the normal application shutdown path
  ([#256](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/256),
  [#257](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/257),
  [#262](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/262),
  [#264](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/264)).
- **Improve microphone and Meeting reliability.** Bound virtual microphone
  playback backlog, retire stalled writers, show readable PulseAudio names,
  recover after supported server restarts, and explain when Flatpak needs a
  full reopen. Noise-strength changes are coalesced without needlessly
  replacing the virtual microphone. Meeting uses the selected microphone and
  an independent recording clock, cancels cold model setup on Quit, and keeps
  Faster Whisper support within its compatible dependency bounds
  ([#226](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/226),
  [#227](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/227),
  [#231](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/231),
  [#233](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/233),
  [#238](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/238),
  [#246](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/246),
  [#248](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/248),
  [#253](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/253)).
- **Harden CUDA and native runtime ownership.** Keep cuDNN sub-libraries in the
  selected wheel, prepare and verify their versioned names, reject conflicting
  ownership, report real CPU fallback, and allow opt-in CPU thread limits.
  Failed DEB or RPM provisioning restores the previous private runtime
  ([#217](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/217),
  [#222](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/222),
  [#229](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/229),
  [#239](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/239),
  [#241](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/241),
  [#242](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/242),
  [#243](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/243)).
- **Repair package and setup edge cases.** Create missing Debian module
  configuration directories, support background browsing before GTK 4.10,
  keep Fedora's experimental Python 3.15 guidance, and make the verified local
  DEB upgrade path work without network access. The AMD64 Snap retains the
  qualified CuPy 14.2 dependency profile
  ([#225](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/225),
  [#249](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/249),
  [#250](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/250),
  [#251](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/251),
  [#261](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/261)).
- **Keep dependency audits fail-closed.** Until Pillow publishes its tracked
  patched release, the temporary exception is limited to the unreachable
  `ImageMath` advisory, exact identifiers and a January 9, 2027 expiry. Every
  other advisory still fails CI
  ([#266](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/266),
  [#267](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/267)).

## v1.5.5 - Responsive Startup and Face-Effect Recovery

**Published December 11, 2026.** Get the native installers from
[GitHub Releases](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.5)
or install from the [Snap Store stable channel](https://snapcraft.io/nvbroadcast).
See the [release notes](docs/RELEASE_NOTES_1.5.5.md) for package verification
and outstanding hardware and playback checks.

- **Start in the tray** - Use `nvbroadcast --minimized` after initial setup.
  A second launch shows the window. The app also shows it when the tray is
  unavailable or disappears ([#210](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/210)).
- **Preserve Beauty effects across processing paths** - Apply enhancement and
  edge darkening when fused processing falls back, and run Beauty on the
  selected GPU ([#212](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/212),
  [#213](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/213)).
- **Align partial noise removal** - Mix time-aligned audio at partial
  DeepFilterNet strengths to prevent the short echo. Full-strength output is
  unchanged ([#219](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/219)).
- **Improve runtime startup** - Retry NVIDIA wheel loads in dependency order,
  handle denied `lsmod` on Snap, and isolate source-install verification from
  inherited TensorFlow and Keras packages
  ([#223](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/223)).
- **Recognize contribution scope in app credits** - Show Core Maintainers,
  Project Sponsors, Major Feature Contributors and Contributors with concise
  accepted-work summaries and evidence, preserving cumulative authorship and
  separate sponsorship. Recognition includes verified fixes and distinguishes
  source acceptance from release delivery.
- **Keep page scrolling from changing effects** - Wheel and touchpad scrolling
  over effect sliders keeps their values unchanged, preserving native page
  scrolling, keyboard adjustment and dragging.
- **Reduce Face Relighting frame cost** - Reuse face-region calculations and
  replace full-frame color temporaries with an exact masked reduction,
  preserving image output and the existing lighting-analysis cadence.
- **Keep Face Relighting aligned with movement** - Adopt completed current-frame
  face results at the lighting stage and request asynchronous analysis for
  every processed frame while Relighting is enabled. A matching no-face result
  skips stale lighting, preserving lighting strength, quality, resolution and
  background-analysis cadence. The existing cached fallback remains when
  analysis is not ready
  ([PR #206](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/206)).
- **Reduce repeated matte cleanup scans** - Compare each eligible hole within
  its existing component bounds instead of rescanning the whole image. Reuse
  edge calculations and avoid redundant conversions while preserving selected
  matte pixels and temporal history
  ([PR #201](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/201)).
- **Keep RPM signatures verifiable across reader versions** - Request a legacy
  header signature from supporting signing tools while retaining the modern
  signature and package-integrity checks. A disposable-key regression checks
  the format6 signing path with both RPM6 and RPM4 readers.
- **Preserve capture timing in recordings** - Keep processed video tied to its
  capture event on the recorder's shared clock, so processing delay does not
  become an added video/audio offset. Preserve recordings started after the
  camera has been running, and reject frames from retired capture/Rec sessions.
- **Respect the selected compositing GPU** - Bind mixed CPU/GPU uploads,
  compositing and matte caches to the selected device on fresh capture threads.
  Restore the previous device on success or failure, and serialize device-cache
  changes without making rendering wait for asynchronous inference.
- **Bind reused CUDA inference after Stop/Start** - Select the configured GPU
  before reusing an RVM session on a replacement capture thread, then restore
  the caller's device. Retain bounded session recovery and CPU fallback. Three
  controlled preview restart cycles passed without new invalid-resource,
  CUDA-session recreation or camera-error log entries; final packaged-runtime
  acceptance remains pending
  ([PR #204](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/204)).
- **Discard stale virtual-microphone output** - Drop complete queued blocks
  older than 200 ms before starting a write, keep the newest block when the
  queue fills, and protect shutdown from concurrent queue updates. This limits
  residence in the Python output queue; capture, processing, in-progress writes
  and downstream buffering remain outside the bound. The device-specific
  long-session report in #198 remains open
  ([PR #202](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/202)).
- **Restore stopped controls after terminal camera errors** - When existing
  capture retries and GPU fallback are exhausted, stop the failed pipeline and
  restore Start Broadcast with its camera error. Reject retired pipeline events
  and queued recovery after ordinary Stop, while preserving recording
  finalization. This fixes recovery state without claiming to repair every
  underlying driver or device failure
  ([PR #203](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/203)).
- **Contain face-model initialization failures** - Check the MediaPipe face
  landmarker and Auto Frame detector in a separate process before enabling
  their native models. A failed, killed or timed-out check leaves the affected
  optional effect unavailable for the session, containing the reported startup
  failure. Contributed by
  [@Nirusaki-Malaal](https://github.com/Nirusaki-Malaal)
  ([PR #180](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/180),
  fixes [#179](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/179)).

- **Keep mode selection responsive during GPU checks** - Run provider checks
  away from the desktop interface, reuse completed results, and allow an
  explicit CPU choice during first-run GPU checks. Cancel owned probe children
  when setup closes or the app quits, while retaining verified runtime checks
  and the existing cold-start time limits.
- **Optional native-candidate Python inventory evidence** - After all existing
  final-package qualification gates, retain authenticated METADATA projections
  and deterministic, schema-checked SPDX sidecars for the final DEB and signed
  RPM. This manual option defaults off and changes no package or released asset.
  The [first protected handoff](https://github.com/Hkshoonya/nvidia-broadcast-linux/actions/runs/41733325775)
  passed on historical `1.5.3-9.cpu` packages, with 59 installed Python
  distributions per inventory. Independent metadata readback verified the small
  evidence chain; hosted jobs checked the large package archives and signatures.
  Complete native/interpreter/codec/model/license coverage and current-package
  release/device acceptance remain separate under #60
  ([scope and workflow contract](docs/PYTHON_SUPPLIER_INVENTORY.md#optional-experimental-native-candidate-evidence)).
- **Explain Eye Contact tracking and correction skips** - Show live status in
  the existing Eye Contact controls when a face is missing, tracking fails,
  eyes cannot be adjusted, or correction is applied. Gaze correction and its
  conservative limits remain unchanged; Mac quality confirmation remains open
  under #150.
- **Correct Fedora source-install dependencies and guidance** - Request the
  available `python3-gobject` and `python3-cairo` packages, and explain why an
  alternate Python alone does not provide matching desktop bindings. Normal
  source installation retains CPython 3.11–3.14; the explicitly opted-in
  [Python 3.15 CPU route](docs/PYTHON315.md) remains separate under #184.
  Fixes #183.
- **Experimental Python 3.15 CPU source installs** - Add a Linux x86_64 route
  that builds the pinned AV and ONNX Runtime wheels and verifies native audio,
  dependency closure and CPU inference before activation. GPU and Fedora 45
  physical camera/microphone acceptance remain separate. Contributed by
  [@Nirusaki-Malaal](https://github.com/Nirusaki-Malaal)
  ([PR #185](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/185)).
- **Private bindings for the offline macOS prototype** - Prepare matching
  CPython 3.13 PyGObject/Cairo wheels and install them privately without
  destination dependency resolution. The unsigned arm64 candidate retains its
  external Homebrew and final package/platform acceptance requirements
  ([PR #181](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/181)).
- **Verified Snap revision promotion** - Verify both candidate architectures
  against the release tag and hosted provenance, then promote the captured
  revision IDs. Optional edge publication remains disabled by default and
  requires its own activation and credential checks. The workflow applies to
  future tags containing it
  ([PR #90](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/90),
  [promotion policy](docs/SNAP_EDGE_PROMOTION.md)).
- **Authenticated Flatpak development runtime** - Authenticate pinned GNOME 50
  runtime refs, use app-private CPython 3.13.18, and check the actual runtime's
  trust, imports and generated media. This remains a CPU/x86_64 development
  candidate; Wayland/physical-device acceptance and public distribution remain
  open under #95
  ([PR #176](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/176)).
- **Partial Python supplier inventory** - Export installed app-owned Python
  distribution metadata and input/archive hashes as deterministic SPDX 2.3 JSON.
  The opt-in tool labels source/lock context as caller-provided and runs no
  artifact code. Complete native/interpreter/library/model/license coverage and
  automatic release generation remain further work under #60
  ([PR #187](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/187),
  [inventory scope](docs/PYTHON_SUPPLIER_INVENTORY.md)).

## v1.5.4 - Security and Runtime Reliability

**Published.** [v1.5.4 downloads](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.4)
are available. The exact native packages and tag-built Snaps passed the scoped
verification in [the release notes](docs/RELEASE_NOTES_1.5.4.md). The published
release record documents Store revision identities, the observation decision
and accepted limitations. Snap channel availability is reported separately by
[the Store](https://snapcraft.io/nvbroadcast).

- **Refresh Security-Sensitive Python Inputs** - Update affected certificate
  bundles, image decoding, file locking and build/install tools. Audit actual
  frozen Python versions in CI as well as the resolved project environment
  ([PR #171](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/171)).
- **Keep Eye Contact Tracking Fresh** - Prevent the shared face tracker from
  freezing on an earlier frame when Python reuses a released camera frame's
  object ID. Eye Contact can follow changing eye positions while preserving
  its existing blink and occlusion limits
  ([PR #151](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/151)).
- **Recognize Arch CUDA Runtime Packages** - Recognize a live CUDA-enabled ONNX
  build distributed under the plain `onnxruntime` name, while retaining strict
  packaged-runtime checks, duplicate-owner rejection and inference validation.
  Thanks to [@mauriciozaffari](https://github.com/mauriciozaffari) for the
  contribution and Arch/RTX 2070 SUPER verification
  ([PR #156](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/156)).
- **Keep Fedora Virtualenv Protobuf Visible** - Keep the managed runtime’s
  protobuf discoverable when Fedora’s legacy `google` namespace hook would
  otherwise hide it, while retaining distro-only namespace modules
  ([PR #159](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/159)).
- **Report Native Runtime Setup Failures** - Stop when required environment
  cleanup, creation or bootstrap setup fails. Report failure when CUDA setup
  and its clean CPU fallback both fail
  ([PR #142](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/142),
  [PR #143](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/143)).
- **Handle Fresh Homebrew Python Bindings** - The macOS PKG setup can build
  pinned GTK/Cairo Python bindings in its per-user runtime when current
  Homebrew bindings target a newer Python ABI. Working supported system
  bindings remain available. The tag-built PKG passed fresh binding compilation,
  CPU inference and synthetic media checks on the Apple Silicon runner.

Exact-tag package contents, signatures and provenance are verified within the
recorded scope; the owner also confirmed the requested Linux and M2 Mac checks.
Separately built Store revisions use their own verification and candidate
acceptance records; tag-built Snap checksums do not identify another build. Experimental offline native adapters and Flatpak remain
separate work under #60 and #95; this release does not enable them as defaults
or close the remaining quality and physical-device issues.

## v1.5.3 - Recording, Small Windows, and Runtime Recovery

[Published 9 October 2026](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.3).
See the [verified release notes](docs/RELEASE_NOTES_1.5.3.md) for downloads,
completed checks, and remaining limitations.

- **Usable Small Windows** - Camera and Audio controls remain readable in
  narrow windows. Show Preview restores the camera picture at the minimum
  window size without hiding the controls, including with Meeting Notes open.
- **GStreamer Startup Compatibility** - Initialize GStreamer with an explicit
  empty argument list so older private PyGObject bindings work with the newer
  GStreamer 1.28 typelib.
- **Recoverable Source Updates** - Build and verify each Linux source runtime
  before switching the application and virtual-camera launchers. Failed installs
  preserve the working environment; `./install.sh --rollback-runtime` rechecks
  and selects the previous one. Fix startup with a saved CuPy preference when
  the selected runtime only has CPU dependencies.
- **Recording Across Effect Changes** - Keep the MP4 recorder running when
  capture is rebuilt for an effect or backend change. Stopping Broadcast still
  finalizes the file, and a failed rebuild stops the retained recorder.
- **Find Saved Recordings** - Rec saves to the desktop Videos folder instead
  of Snap's private home. A Recordings menu opens that folder, the last saved
  recording, or older Snap recordings, and completion shows the saved path.
- **Recording With Effects Disabled** - Passthrough camera frames now reach
  the MP4 recorder even when all video effects are off and the preview is
  hidden, preventing apparently successful recordings with no video frames.
- **GPU First-Use Verification** - CUDA and TensorRT execution checks allow up
  to two minutes for a cold start, avoiding false installation failures when
  first-use kernel compilation exceeds 30 seconds. CPU checks and explicitly
  requested timeouts retain their existing bounds.
- **Honest Processing-Mode Availability** - CPU processing modes now create
  CPU-only ONNX Runtime sessions, including optional matte refinement, while
  GPU modes probe the selected device. Temporary GPU memory pressure is shown
  as retryable instead of hiding every processing choice as permanently
  unavailable, and mode checks remain tied to the device selected when each
  check began.
- **Verified Packaged Recordings** - Recording now proves a working H.264 and
  AAC encode path before Rec or Meeting uses it, prefers NVIDIA hardware
  encoding when available, and falls back through tested software encoders
  without blocking the window during codec preparation or MP4 finalization.
  Package CI creates, discovers, and fully decodes a synthetic MP4 with one
  video and one audio stream; Debian installs the x264 plugin, while the released
  Snap carries a narrowly validated OpenH264 and VisualOn codec payload
  for strict confinement ([Issue #112](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/112)).
- **Visible TensorRT Downloads** - Source and in-app installs resolve the pinned
  TensorRT 10 library wheel directly from NVIDIA's package index and refuse the
  PyPI forwarding stub. Pip now identifies the 4.3 GB transfer as a download
  instead of appearing stuck at `Preparing metadata` ([Issue #120](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/120)).
- **Camera Discovery After Startup** - When the app opens before a physical camera is ready, the visible window now retries discovery, clears cached failed probes, and refreshes resolution and frame-rate choices when the camera appears. A refresh button also handles cameras connected or replaced later without restarting the app, and disconnected devices no longer remain in the Source list ([Issue #121](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/121)).
- **Reject Ambiguous Runtime Ownership** - Runtime selection now rejects multiple installed copies of the same ONNX Runtime distribution, including identical versions, before treating an environment as a valid CPU or CUDA variant. This also blocks CUDA support installation into those ambiguous environments. Source updates now use verified generations and rollback; authenticated runtime-pack delivery remains follow-up work ([Issue #53](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/53)).
- **TensorRT on Python 3.14** - Zeus and Killer can use pinned TensorRT 10 shared libraries without Python bindings. Source and in-app installers verify real ONNX Runtime provider execution before enabling the modes, and the README explains the first engine build delay ([Issue #35](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/35)).
- **Working Edge Controls in Every Background Mode** - Dilate and Softness now adjust Replace and Remove mattes as well as Blur. The shipped values (3 and 5) preserve each mode's existing output; Replace adjusts around its narrow outline to avoid adding a default halo ([Issue #106](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/106)).
- **Lower Replacement Processing Cost** - Background replacement reuses mask tone curves, limits edge and color cleanup to relevant pixels, runs compatible temporal blends on the selected GPU, avoids returning unused model output, and copies denoise history and skin-smoothing regions more efficiently while retaining camera resolution and per-frame inference.
- **Cleaner Background Edges** - Image replacement preserves the model's original edge confidence when cleaning bright camera-background spill, and uses nearby opaque colors to keep dark outlines from borrowing white clothing color during movement. It also preserves narrow finger gaps through refinement, including Balanced/Performance smoothing, retains opaque finger detail beside those gaps, and responds to local hand motion without retaining old finger pixels. Fused GPU Remove repairs contaminated soft-edge colors, while Blur honors its Dilate and Softness controls and avoids broad matte closing that could bridge raised hands, fingers, and other legitimate background gaps ([PR #93](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/93)).
- **Linux Source Installation on Python 3.14** - The installer now accepts CPython 3.14 when its GTK4, Libadwaita, and GStreamer bindings are available, including on distros whose system Python is 3.14. Automatic selection retains the existing 3.13/3.12/3.11 preference before trying 3.14, and `--python` supports an explicit choice. TensorRT availability is checked through a separate execution probe, and unvalidated newer interpreters are rejected ([PR #103](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/103), contributed by [`@KadotyGamer`](https://github.com/KadotyGamer)).
- **Accurate Tray Broadcast State** - Starting, stopping, or failing to start a pipeline now refreshes both tray implementations from the application's authoritative streaming state, so the SNI action no longer remains stuck on "Stop Broadcast" after the stream has ended ([PR #92](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/92)).
- **Reliable Snap Release Attachments** - Snap release automation uses non-overlapping artifact patterns, preventing the checksum file from being submitted twice while preserving the already validated binaries and frozen release tag ([PR #89](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/89)).
- **Official Project Identity and Contributor Records** - The repository now documents the canonical project, repository, publisher, and website; accepted external contributors remain cumulatively credited; and `NOTICE` plus `CONTRIBUTORS.md` ship inside source, wheel, DEB, RPM, Snap, and macOS package paths ([PR #94](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/94), [PR #101](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/101)).
- **Public Website and Listing Metadata** - Release information, project links, search metadata, and the Snap listing now use the official [nvbroadcast.com](https://nvbroadcast.com) identity with a descriptive product summary ([PR #97](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/97), [PR #98](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/98), [PR #99](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/99)).

## v1.5.2 - Camera Recovery and First Public v1.5 Release

- **First Public v1.5 Build** - v1.5.2 supersedes the withdrawn v1.5.0 build and unpublished v1.5.1 candidate. It carries forward the tested native-upgrade helper, deterministic runtime ownership, device recovery, dependency floors, and artifact-provenance controls without requiring users to install an intermediate release.
- **Exact-Mode Camera Recovery** - Linux cameras that advertise an unusable preferred MJPEG mode now retry another advertised encoding at the same resolution and frame rate before startup fails. Recovery ignores delayed errors from retired pipelines and remembers a format only after a valid frame arrives ([PR #76](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/76), contributed by Cédric Prezelin [`@Tenshock`](https://github.com/Tenshock)).
- **Confined Meeting Transcription** - The strict Snap provides its Whisper worker with a private shared-memory namespace, allowing Python multiprocessing semaphores without exposing IPC objects to other snaps.
- **Patched Packaging Toolchain** - Source and native installers require pip 26.2 or newer, closing CVE-2026-13346 in the environment used to resolve runtime packages.
- **Supported Source Python Selection** - Source installers select a compatible Python 3.11-3.13 interpreter, verify matching GTK, Libadwaita, and GStreamer bindings, recreate only an incompatible project environment, and provide package-manager-specific recovery guidance ([PR #80](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/80)).
- **Tag-Pinned Snap Store Dispatches** - Every Store review, candidate, and stable action validates its release tag, source commit, and workflow ref before any build or upload; branch and mismatched-tag dispatches fail closed ([PR #79](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/79)).
- **Cumulative App Contributor Credits** - The About window now credits John Maingi (`@JohnMaingi-IXP`), Jon Fuller (`@perfectra1n`), Cédric Prezelin (`@Tenshock`), and Cenkay Çoban (`@pastor0711`) from one packaged registry. Pull-request validation requires every accepted external human contributor in that registry before merge, and release smoke verifies the credits ship in every future version ([PR #81](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/81)).

> Native-package users on `v1.4.0` or older must use the checksum-verified v1.5.2 release helper instead of invoking `apt`, `dpkg`, `dnf`, or `rpm` directly. Snap users update normally through the Store.

## v1.5.1 - Native Upgrade and Release Gate Hotfix

- **Safe Native Upgrades** - Release artifacts now include an attested `nvbroadcast-native-upgrade` helper bound to the exact v1.5.1 DEB and RPM hashes. It repairs only the byte-verified legacy Debian maintainer scripts, bypasses only the exact known legacy RPM pre-uninstall script, validates package identity and version, and refuses unfamiliar or modified scripts before installation.
- **Clean Native Uninstall** - DEB and RPM post-install scripts remove temporary project-build metadata, and final package removal deletes the installer-generated `/opt/nvbroadcast` runtime instead of leaving virtual environments, build directories, egg metadata, or bytecode behind.
- **Draft Release Isolation** - Tagged Snap review and candidate dispatches can no longer enter the GitHub release attachment job, and Snap attachment always preserves draft state. This closes the condition that briefly finalized the v1.5.0 draft during Store review.
- **v1.5 Runtime and Recovery Work Included** - Deterministic CPU/CUDA ownership, fresh-process provider execution, microphone persistence, no-camera startup recovery, profile auto-start safety, Linux arm64 MediaPipe, and stricter artifact provenance remain included from v1.5.0.

> v1.5.1 remained an unpublished GitHub draft and Snap candidate. Its tested changes are preserved in v1.5.2; native-package users on public v1.4.0 or older must follow the v1.5.2 upgrade procedure.

## v1.5.0 - Verified Runtimes, Safer Packaging, and Startup Recovery

- **Verifiable Release Provenance** - Tag-built DEB, RPM, PKG, and Snap artifacts receive Sigstore-backed GitHub build attestations; native packages and GitHub-attached Snap files also receive deterministic SHA-256 manifests. Manual stable Snap publication is pinned to the requested release tag, and Store promotion verifies both candidate architectures against that tag, commit, workflow, and a hosted runner. Verification instructions state what provenance proves and keep hermetic dependency locks, SBOMs, native signing, and reproducibility as explicit follow-up work ([Issue #60](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/60))
- **Execution-Proven Runtime Ownership** - Source, native, macOS, and Snap environments enforce exactly one CPU or CUDA ONNX Runtime owner. Runtime readiness now executes a checksum-pinned model in a fresh process, rejects silent CPU fallback, verifies CUDA/TensorRT node placement and output, preserves provider-load diagnostics, and requires an app restart after optional GPU runtime installation ([Issue #53](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/53), [PR #62](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/62))
- **Strict Snap Startup and Launcher Recovery** - Snap builds now use Core 24's runtime Python instead of a build-only GNOME SDK path, consume GTK and GStreamer from the GNOME content snap without shadow copies, and register a validated desktop launcher before artifact upload ([Issue #48](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/48))
- **Microphone Selection Persistence** - The microphone shown in the dropdown is now saved and applied on first launch, unavailable saved devices fall back to the visible source, and changing devices rebuilds a running audio pipeline ([Issue #66](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/66))
- **Linux arm64 MediaPipe 1.0.0 support** - Linux arm64 now supports Auto Frame, Eye Contact, Face Relighting, and face-aware Video Enhancement
- **Enforced Dependency Security Floors** - Release metadata and regression tests enforce OpenCV 4.8.1.78, Protobuf 6.33.5, and Pillow 12.3.0 as runtime minimums, plus pytest 9.0.3 for development to protect against known CVEs.
- **No-Camera Startup Recovery** - GUI and headless starts now stop cleanly with a useful status when no physical camera is available, instead of constructing a broken pipeline or virtual-camera session ([PR #70](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/70))
- **Profile Auto-Start Opt-In** - Selecting a saved profile now starts the broadcast only when that profile's explicit opt-in ("Start broadcast when this profile is selected") is enabled, which defaults off and is set with a visible checkbox when saving the profile; profiles saved before this change never auto-start on selection. Launch-time auto-start remains governed solely by the application-level Auto Start setting, and a failed start (busy or missing camera) now leaves the window state aligned with the app instead of showing a phantom "Stop Broadcast" state.

> v1.5.0 was withdrawn before Snap stable rollout after native-package lifecycle testing found a legacy upgrade blocker and incomplete uninstall cleanup. Its corrected work was carried through the unpublished v1.5.1 candidate and into v1.5.2.

## v1.4.0 - Global Controls, Gaze Lock, and Live Video Reliability Update

- **Rebindable Global Effect Hotkeys** - Linux users can toggle Background, Auto Frame, Eye Contact, Mirror, and Mic Noise Removal while another app has focus. Supported desktops use the XDG GlobalShortcuts portal; GNOME systems without that portal fall back to isolated custom keybindings with fixed application actions, duplicate and unsafe bindings are rejected, and recording actions remain excluded ([Issue #45](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/45))
- **Optional Gaze Lock** - Eye Contact now offers Natural and Gaze Lock modes. Gaze Lock holds small coordinated eye movements closer to the camera target while retaining blink fallback, binocular stability checks, and smooth head-pose updates ([Issue #38](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/38))
- **Live Camera Source Switching** - Changing the selected physical camera updates the active capture pipeline without requiring an application restart
- **Safer Profile Switching** - Profiles now apply correctly when a video backend can provide only one current frame, preventing stale-frame failures during live configuration changes
- **Crash-Safe Background Mode Changes** - RVM quality and processing-mode changes now rebuild, warm, and atomically replace the inference session while serializing concurrent reloads. CUDA allocation failures trigger a clean provider rebuild and retain CPU fallback instead of leaving the app stuck on the original camera image
- **Cleaner Hair and Facial-Hair Edges** - Ultra quality retains more fine foreground detail and suppresses neutral or bright background spill around head hair, beards, and other soft replacement boundaries without recoloring the solid subject
- **Low-Latency Virtual Microphone** - Power Save now pauses only camera capture. Microphone capture stays active so Discord and other Pulse/PipeWire clients cannot retain a multi-second buffer after opening an idle virtual microphone ([Issue #44](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/44))
- **Compatible Protobuf Resolution** - Source and packaged installs stay on patched Protobuf 5.29.6 through 6.x, avoiding conflicts with current OpenTelemetry packages exposed through system-site Python environments
- **Safe Optional Runtime Ownership** - Snap, DEB, and RPM installations no longer attempt to modify their immutable or installer-owned Python environments from the GUI. User-owned source environments retain optional installs, bundled runtimes remain usable, and Snap artifacts omit the build-time `pip` installer entirely
- **Validated Packaged Runtime Closure** - Source, native packages, and Snap use one bounded OpenCV contrib owner. Snap stages `packaging` and `setuptools` explicitly, keeps shared dependencies out of the CUDA overlay, and rejects missing, incompatible, or duplicate core packages before artifact upload
- **Inspected Release Promotion** - Version tags create draft GitHub artifacts for inspection, while Snap Store review, candidate, and stable actions require an explicit manual workflow after validation
- **Quieter, Consistent Diagnostics** - GTK image baseline warnings are removed and audio/video runtime logs use a consistent NV Broadcast prefix
- **Community Release** - Live camera switching, safer profile switching, GTK warning cleanup, and log harmonization were contributed by Cédric Prezelin ([`@Tenshock`](https://github.com/Tenshock))

> If you are on `v1.3.0` or older, update to `v1.4.0`. This is the recommended stable release for global effect controls, optional Gaze Lock, live camera switching, and reliable background processing during quality or mode changes.

## v1.3.0 - GPU Video, Power Save, and Blur Quality Update

- **Device-Resident NVIDIA Video Path** - Supported Linux GPU modes can keep camera decode, RVM input, blur matte processing, compositing, mirroring, and YUY2 conversion on the GPU with pinned host transfers and optional nvImageCodec MJPEG decode
- **Fallbacks Remain Safe** - GPU JPEG, CUDA conversion, and device-resident frame failures demote in stages to established GStreamer and CPU paths instead of taking down the virtual camera
- **Stronger Adjustable Blur** - Background blur now reaches a substantially stronger portrait-style maximum, with separate Dim and Desaturate controls and matched GPU/CPU behavior
- **Camera and Microphone Power Save** - Capture pauses only after repeated, reliable idle detection while virtual devices stay available; unknown consumer state, recording, or a visible window prevents idling
- **macOS Camera Selection Fixed** - Supported Apple Silicon Macs now enumerate AVFoundation devices correctly, exclude OBS Virtual Camera from physical inputs, migrate older saved camera indexes, and negotiate native source modes before scaling
- **Cleaner Sunlit Replacement Edges** - Saturated physical-background colors are removed from soft hair and shoulder pixels without recoloring solid foreground detail
- **GPU Virtual Camera Negotiation Fixed** - The direct YUY2 output now declares progressive scan explicitly, preventing v4l2loopback negotiation failure and silent fallback
- **Secure Linux ARM64 Fallback** - Linux arm64 packages stay on patched Protobuf and omit MediaPipe until a compatible wheel exists; background effects, virtual devices, recording, and meeting tools remain available
- **Community Release** - GPU transport, power saving, and blur controls were contributed by Jon Fuller ([`@perfectra1n`](https://github.com/perfectra1n)); README and architecture documentation were reorganized by Cédric Prezelin ([`@Tenshock`](https://github.com/Tenshock))

> If you are on `v1.2.3` or older, update to `v1.3.0`. This is the recommended stable release for lower GPU-mode CPU overhead, stronger blur controls, safer idle power use, corrected Apple Silicon camera selection, and cleaner replacement edges under difficult sunlight.

## v1.2.3 - Backlit Matting Stability Patch

- **Adaptive Backlight Matting** - Quality and Ultra now compensate inside the RVM model input when a scene contains both strong highlights and deep foreground shadows, improving subject-mask stability in difficult sunlight
- **Camera Image Preserved** - The adaptation never changes the original camera pixels, replacement image, or final frame colors; it only helps the segmentation model read shadow detail
- **Balanced Lighting Unchanged** - Uniformly dark, uniformly bright, and normally balanced scenes stay on neutral processing, with smoothed recovery when lighting changes
- **Focused Regression Coverage** - Tests cover backlight classification, temporal recovery, performance-mode bypass, input-frame integrity, and isolation from the user's saved configuration

> If you are on `v1.2.2` or older, update to `v1.2.3`. This is the recommended stable patch for background blur and replacement in strongly backlit scenes, while retaining the binocular Eye Contact fixes from v1.2.2.

## v1.2.2 - Binocular Eye Contact Patch

- **Shared Camera Target** - Eye Contact now derives one normalized gaze correction from both eyes instead of centering and smoothing each iris independently
- **Natural Iris Spacing Preserved** - Separate, slightly outward target positions retain most of the person's measured binocular disparity instead of pulling both eyes toward a cross-eyed result
- **Lower Stable-Tracking Latency** - Coordinated eye movement receives a faster response and fresh per-frame landmark requests when Eye Contact is the only active face effect, while one-eye landmark jumps keep stronger smoothing
- **Safer Edge Cases** - Conservative head-yaw compensation follows the camera target, extreme side gaze tapers progressively, and a blink or unstable eye skips correction for the pair
- **M3 Pro Follow-up** - [`@13v13reddy`](https://github.com/13v13reddy) confirmed that v1.2.1 made Eye Contact visible and near real time, then supplied the convergence test case fixed in this patch on [Issue #31](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/31)

> If you are on `v1.2.1` or older, update to `v1.2.2`. This is the recommended stable patch for natural binocular eye contact, lower coordinated-gaze latency, and the corrected macOS OBS camera path.

## v1.2.1 - Eye Contact Visibility Patch

- **Visible at the Default Intensity** - Eye Contact now visibly moves a moderate gaze toward the camera instead of often producing an imperceptible sub-pixel change
- **Natural, Bounded Eye Warping** - Horizontal and vertical correction is feathered inside the detected eyelid contour, smoothed between frames, and skipped for blinks or unstable landmark offsets
- **Frame Integrity Preserved** - The localized correction changes color pixels only and leaves the frame alpha channel intact for background removal and virtual-camera output
- **Corrected macOS OBS Output Included** - Upgrading from 1.1.13 also picks up the contiguous BGR OBS Virtual Camera path introduced in 1.2.0 for both passthrough and processed video
- **Reporter Credit** - This patch resolves [Issue #31](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/31), reported on an Apple M3 Pro by [`@13v13reddy`](https://github.com/13v13reddy)

> v1.2.1 fixed imperceptible correction at normal intensity. v1.2.2 supersedes it with shared binocular targeting after the reporter's Apple M3 Pro follow-up.

## v1.2.0 — Community Audio, Performance, and Camera Update

- **Configurable Virtual Camera Output** — Linux users can choose and persist the `/dev/videoN` output used by the app, headless service, installer, and recovery commands, avoiding conflicts with OBS and other loopback cameras
- **DeepFilterNet3 Noise Removal** — The new neural denoiser improves difficult microphone cleanup, verifies its pinned model before loading, and falls back to RNNoise on Linux when it is unavailable
- **Lower Runtime CPU Use** — ONNX Runtime thread pools are capped and CUDA waits use blocking synchronization by default, reducing idle CPU load without changing processing modes
- **Native Desktop Tray** — A StatusNotifierItem tray works natively on modern Linux desktops, with explicit shutdown cleanup and the existing legacy fallback where needed
- **Safer Settings, Logs, and Models** — Config saves are atomic, persistent logs use private permissions, first-run AI models use a writable per-user cache with pinned SHA-256 verification, voice effects behave consistently across app and helper paths, and PyAV is pinned to the compatible 16.x line
- **Contributor Release** — These audio, performance, tray, and correctness improvements were contributed by Jon Fuller ([`@perfectra1n`](https://github.com/perfectra1n)); the configurable output-device work completes [Issue #22](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/22)

> If you are on `v1.1.13` or older, update to `v1.2.0`. This is the recommended stable release for stronger noise removal, lower background CPU use, native tray support, and conflict-free virtual-camera output selection.

## v1.1.13 — Auto Frame Tracking and Framing Patch

- **Center Face Tracking Smoothed** — Auto Frame now follows side-to-side face movement continuously instead of waiting for a large lateral jump before the crop catches up
- **Stable Background Mode Added** — The new Auto Frame `Framing` selector lets users choose `Center Face` tracking or `Stable Background` framing when they do not want the room to drift
- **Minimum Zoom Framing Fixed** — Center Face now keeps a small internal crop margin at the minimum zoom setting, so face centering still works when users reduce zoom as far as the UI allows
- **Mode Switching Fixed** — Switching from Stable Background back to Center Face snaps to the next detected face immediately, then resumes normal smoothing
- **Regression Tests Added** — Release checks now cover lateral tracking smoothness, framing mode switching, config persistence, and minimum-zoom auto-frame behavior

> If you are still on `v1.1.12` or older, update to `v1.1.13`. This is the recommended stable patch for smoother Auto Frame tracking and clearer framing behavior.

## v1.1.12 — OBS Startup, Phone Webcam, and Audio Filtering Patch

- **OBS Startup Race Fixed** — The main app now stops the optional headless virtual-camera service before opening the camera, preventing blank preview and busy-camera conflicts after login
- **Phone Webcam Fallback Improved** — Android/phone-as-webcam sources now get safer mode retries, and busy `/dev/video10` is reported clearly before fallback attempts
- **Audio Filtering Dependency Fixed** — RNNoise mic/speaker cleanup now installs its PyAV dependency with the core app, so audio routing does not silently run unfiltered
- **Complete Runtime Bundle Preserved** — Meeting transcription and summaries keep the bundled `faster-whisper`, `ctranslate2`, `soundfile`, and support-package path; `openai-whisper` remains optional and guarded for compatible Python versions
- **Virtual Camera Setup Recovery Improved** — Existing installs update the loopback configuration safely and avoid live reloads while OBS, browsers, or meeting apps are using the camera
- **Regression Tests Expanded** — Release checks now cover GUI/headless ownership, phone webcam fallback, audio-filter dependency imports, Snap/package metadata, and hardware-independent vcam tests

> If you are still on `v1.1.11` or older, update to `v1.1.12`. This is the recommended stable patch for OBS startup reliability, phone webcam compatibility, audio filtering, and package runtime completeness.

## v1.1.11 — OBS Camera Compatibility and Packaging Reliability Patch

- **OBS White Preview Fixed** — The camera pipeline now handles cameras that expose raw video modes instead of MJPEG for the selected resolution
- **Safer Camera Auto-Detection** — Startup now avoids stale, metadata-only, and virtual-loopback camera nodes after reboot, reducing blank preview and “no effects” cases
- **Headless Virtual Camera Fixed Too** — `nvbroadcast-vcam` uses the same camera compatibility path as the main app, so OBS-only workflows get the same fix
- **CUDA Runtime Packaging Fixed** — Source, Debian, RPM, and amd64 Snap installs now use the correct package paths for the CUDA mode runtime
- **Regression Tests Added** — Release checks now cover raw-camera fallback, camera-node filtering, headless virtual camera behavior, and package metadata consistency

> If you are still on `v1.1.10` or older, update to `v1.1.11`. This is the recommended stable patch for OBS camera compatibility and package install reliability.

## v1.1.10 — Live Edge Quality and Compute Control Update

- **Cleaner Live Background Edges** — Background replace is steadier around hair, shoulders, raised hands, and finger gaps during motion
- **Less Edge Cleanup Cost** — The DocZeus/fused CUDA path now uses the same replace-mode foreground cleanup while the CPU fringe cleanup does less full-frame work
- **New Compute Selector** — Users can choose Auto, GPU Focused, or CPU Focused depending on whether they want automatic tuning, CUDA preference, or lower GPU load
- **CUDA Install Path Fixed** — Source, Debian, RPM, and amd64 Snap installs now install the CUDA mode runtime on NVIDIA systems instead of installing only CuPy and leaving ONNX inference on CPU
- **Clearer GPU Runtime Checks** — CUDA modes now require both CuPy compositing and the ONNX Runtime `CUDAExecutionProvider`, so the app no longer treats a partial GPU install as ready
- **Meeting Dependencies Stay Safe** — Packaged installs continue using the lighter `faster-whisper` runtime, and `openai-whisper` remains guarded for Python versions that support it
- **Sponsors Are Visible** — Public GitHub Sponsors now show in the README, dedicated sponsor wall, and About window so users can see who is backing the project

> If you are still on `v1.1.9` or older, update to `v1.1.10`. This is the recommended stable update for live background edge quality, compute-mode clarity, and release packaging safety.

## v1.1.9 — Meeting Runtime Dependency Hotfix

- **Meeting Transcription Install Fixed** — The app now installs `faster-whisper` safely without skipping the support packages required for local transcription
- **Package Installers Fixed Too** — Debian, RPM, and macOS package install paths now use the same corrected meeting runtime recipe as the in-app installer
- **Clearer Recovery Steps** — Missing-transcription messages now show the complete command instead of only `pip install faster-whisper`
- **No OpenAI Whisper Regression** — `openai-whisper` remains optional and guarded on newer Python versions; the default packaged path stays on the lighter `faster-whisper` runtime

> If you are still on `v1.1.8` or older, update to `v1.1.9`. This is the recommended hotfix for meeting transcription dependency reliability.

## v1.1.8 — Audio Helper and Installer Reliability Patch

- **Fixed Echo-Like Mic Doubling** — Old background audio helpers now exit with the app and are cleaned up before a new helper starts, preventing stale helpers from feeding duplicate `nvbroadcast` mic audio into calls
- **CuPy Installer Flow Fixed** — The source installer no longer aborts the whole install when the optional CuPy verification step fails after package installation
- **Clearer Installer Errors** — Install failures now report the real exit code and show useful CuPy verification output for future troubleshooting
- **Sponsor Links Easier to Find** — The About window and README now point users to GitHub Sponsors more clearly

> If you are still on `v1.1.7` or older, update to `v1.1.8`. This is the recommended stable patch for microphone reliability and source-install GPU setup.

## v1.1.7 — Live Edge and Mic Reliability Patch

- **Cleaner Hair and Hand Edges** — Background replace now holds hair edges, finger gaps, and hands near the body more cleanly during motion
- **Better Live Quality Mode Behavior** — Quality profiles now stay closer to the fresher inline matte path, which reduces the “edges follow motion” look that showed up after the earlier lag fixes
- **Less Face-Effect Spill Into Hair** — Beautify and relighting now use tighter face-tone masks, so head hair and side hair look less bright and washed out
- **Stronger Live Processing Path** — The live GPU/background path, shared face-landmark worker flow, and fused face-overlay handling were tuned further for steadier real-time behavior
- **Mic Always Ready** — The exported `nvbroadcast` microphone now stays available even when voice effects and noise removal are turned off
- **Broader Release Verification** — This release was rechecked across video, audio, meeting transcription, summaries, packaging metadata, and release smoke before shipping

> If you are still on `v1.1.6` or older, update to `v1.1.7`. This is the recommended stable patch for current live edge quality and microphone reliability.

## v1.1.6 — Live Background Performance and Stability Patch

- **Fixed Background Reset Loops** — The live alpha path now uses one dedicated worker instead of bouncing inference across short-lived threads, which stops the CUDA invalid-resource-handle failures that could make replace mode collapse into repeated RVM resets
- **Lower Replace-Mode Live Cost** — Relighting now reuses the same-frame final matte instead of rebuilding it, and replace-mode matte work is cached more aggressively on the live path
- **Better Motion Handling Around Face Effects** — Beautify keeps GPU work local to the face ROI and preserves raw denoise history more carefully, reducing motion smear around the face and glasses
- **Safer Heavy Live Stack Behavior** — The app is better at keeping the background path responsive on heavier Meeting-style stacks instead of compounding lag with duplicate work

> If you are still on `v1.1.5` or older, update to `v1.1.6`. This is the recommended stable patch for the recent live background lag regression.

## v1.1.5 — Stability and Live Quality Patch

- **Safer Effect + Mode Switching** — Video pipeline rebuilds now wait for teardown properly, which reduces camera freezes, device-busy failures, and mode-switch crashes
- **TensorRT Detection Fixed** — Zeus and Killer now recognize current `tensorrt-cu12` installs correctly and handle the TensorRT handoff more safely
- **Duplicate Audio Devices Cleaned Up** — Stale `nvbroadcast` mic and speaker duplicates are deduped, and startup restore no longer churns the virtual-audio path as aggressively
- **Better Motion On Face + Glasses** — Beautify denoise is now limited to the face ROI and keeps raw history, which reduces motion smear and disappearing glasses during movement
- **Replace Mode Overlap Improved** — Raised hands near shoulders and underarms are less likely to blow false holes through the background during motion

> If you are still on `v1.1.4` or older, update to `v1.1.5`. This is the recommended stable patch for switch stability, TensorRT detection, and current live-quality fixes.

## v1.1.4 — Audio and Packaging Reliability Patch

- **Browser-Safe Processed Mic** — The Linux `nvbroadcast` microphone path is now stable for Chrome, Discord, Meet, and similar apps instead of hanging or opening with silence
- **Meeting Runtime Fixed** — The optional Whisper runtime installer now validates real imports before claiming success and includes the missing `httpx` dependency
- **Packaged Meeting Runtime** — Release installers now bundle the local meeting transcription runtime more consistently so packaged installs do not depend on the in-app runtime path as often
- **No External `ffmpeg` Requirement For Saved Meetings** — The app now reads its own saved WAV meeting capture directly for the final transcript pass
- **Release Checks Tightened** — Packaging CI is opted into Node 24 early, and release smoke now covers dependency-installer, transcriber, summarizer, meeting-store, and packaging metadata checks

> If you are still on `v1.1.3` or older, update to `v1.1.4`. This is the recommended stable patch for meeting audio reliability and packaged runtime consistency.

## v1.1.3 — Meeting-First Live Quality Update

- **Lower Visible Delay** — Live video now prefers the newest frames instead of letting stale buffers build up, which reduces the odd “lips move late” effect in meetings
- **Auto - Adaptive Mode** — Hardware-aware tuning now persists across restart, warns on very weak devices, and can recommend lighter capture modes when real-time FPS collapses
- **Better Live Face Effects** — Face relighting is now fill-light biased instead of darkening the face, and eye contact is more conservative so it distorts less
- **Meeting-Selectable Mic** — The processed mic is exported as `nvbroadcast`, so Zoom, Meet, Teams, OBS, and similar apps can select it directly
- **Correct Speaker Routing** — Speaker denoise now honors the selected output device instead of whichever sink the system guessed
- **Release + Update Flow** — The app now surfaces platform-aware upgrade targets for GitHub releases, macOS `.pkg` downloads, and Snap installs

> If you are still on `v1.1.2` or older, update to `v1.1.3`. This is the recommended stable build for live meetings, adaptive tuning, and corrected audio routing.

## v1.1.2 — Priority Stability Update

- **Meeting Transcript Quality** — Better chunk cleanup and a stronger final full-audio pass improve saved transcripts and notes
- **No End-Meeting Freeze** — Meeting transcript, notes, and summary finalization now run off the UI thread
- **Persistent Speaker + Profile State** — Speaker selection and the active profile now restore correctly after restart
- **Reset to Defaults** — One-click recovery back to a known-good baseline
- **Mic Test Fixed** — Recording and playback are more reliable, with `30s`, `45s`, and `60s` capture options plus early stop

> If you are still on `v1.1.0` or `v1.1.1`, update to `v1.1.2`. It is the recommended stable patch for meeting quality, persistence, and audio test reliability.

## v1.1.1 — Stability Patch

- **Virtual Camera Stability** — Safer Linux `v4l2loopback` sink startup and retry handling
- **Lower Live Lag** — Shared face landmarks and face-ROI relighting reduce delay in heavier effect stacks
- **Better Replace Edges** — Tighter shoulders, ear-side hair, and under-arm gaps during background replace
- **Meeting Transcription Reliability** — Faster startup, shorter chunking, and cleaner saved meeting audio
- **Resolution Change Safety** — Resolution changes are saved safely and applied after restart instead of hanging the stream

> If you are still on `v1.1.0`, update to `v1.1.1`. It improved virtual-camera behavior, lower lag, and cleaner live compositing.

## v1.1.0 — Meeting Assistant Update

- **Meeting Assistant Sidebar** — Collapsible live transcript and rolling summary inside the app
- **Meeting History** — Local session history stays on-device for 7 days with automatic cleanup
- **Two-Way Meeting Audio** — Meeting capture records both sides for better local notes and transcripts
- **Background Runtime Installs** — Optional CUDA, TensorRT, and meeting runtimes install in the background with progress
- **Improved Setup Guidance** — First-run flow explains modes, downloads, and skip/install choices more clearly

## v1.0.0 — AI Release

- **AI Meeting Transcription** — Local Whisper speech-to-text (tiny/base/small/medium models, GPU-accelerated)
- **AI Meeting Summarizer** — Extracts action items, questions, key points from transcripts (fully local)
- **Voice Effects** — Bass boost, treble, warmth, compression, noise gate, gain (GPU + CPU)
- **6 Voice Presets** — Natural, Radio, Podcast, Deep Voice, Bright, Studio
- **Microphone Selection** — Full PipeWire/PulseAudio device enumeration
- **Speaker Detection** — All output devices via PipeWire
- **Audio Level Monitor** — Real-time VU meter with peak hold
- **Mic Test** — Record 30s / 45s / 60s and play back to test your setup
- **Meeting Mode** — Combined video+audio recording with live transcription and AI summary
- **Recording Fix** — MP4 now includes audio track (NVENC video + AAC audio)
- **Voice FX GPU Acceleration** — CuPy CUDA for warmth/gate/gain, scipy for filters (2.8ms/chunk)

## v0.3.0

- **Eye Contact Correction** — MediaPipe iris tracking redirects your gaze to look at camera
- **Face Relighting** — Fill light guided by the scene
- **Recording Mode** — NVENC hardware encode to MP4 (x264 fallback on non-NVIDIA)
- **Performance Overlay** — Real-time FPS, GPU usage, VRAM, temperature monitoring
- **User Profiles** — 5 built-in (Meeting, Streaming, Presentation, Gaming, Clean) + custom save/load
- **Multi-Camera Support** — Hot-switch between cameras without restarting
- **Apple-Inspired UI** — Glassmorphism cards, collapsible sections, smooth transitions
- **Shared FaceLandmarker** — Single MediaPipe instance shared across all face effects (3x faster)
- **macOS Support** — CPU modes with CoreML, AVFoundation camera, Homebrew installer
- **CI Pipeline** — GitHub Actions builds .deb, .rpm, .pkg + Swift Camera Extension on macOS

## v0.2.0

### Premium GPU Modes

- **Killer Mode** — Fused CUDA kernel + 360p inference = **48fps at 1080p** (20ms/frame)
- **Zeus Mode** — 480p optimized inference = **33fps at 1080p** (30ms/frame)
- **DocZeus Mode** — Fused CUDA kernel compositing = **CUDA Max quality at 150x faster blend** (0.1ms vs 15ms)

### Edge Refinement Neural Network

- Toggle-activated second-pass inference at 720p for Zeus/Killer modes
- Uses RVM ResNet50 at full resolution with morphological edge band blending
- **89.9% quality recovery** — brings fast modes close to max quality edges

### Video Enhancement

- **5 independent effects**: Skin Smooth, Denoise, Enhance, Sharpen, Edge Darken
- **4 presets**: Natural, Broadcast, Glamour, Custom
- Per-effect toggle + intensity slider
- MediaPipe FaceLandmarker at half-res, every 5th frame
- GPU batch processing (CuPy) for enhance + sharpen + vignette

### Resolution & FPS Selector

- Auto-detects camera capabilities via v4l2
- Shows only supported resolutions (360p to 4K)
- FPS dropdown adapts per resolution (e.g., 4K shows 30fps, 1080p shows 30+60fps)
- Validated before pipeline start — no more cap negotiation hangs

### UI Improvements

- **Resizable preview** — drag the divider between preview and controls
- **Pause View** — freeze the preview display (camera keeps running)
- **Hide Preview** — collapse preview entirely for more control space
- **Mirror toggle** — horizontal flip for webcam view
- **Scrollable controls** — all settings accessible regardless of window size
- **Grouped cards** — Input, Processing, Background, Auto Frame, Beauty

### Performance Optimizations

- **Pre-downsampling**: Frames above 720p are downsampled before inference (124ms -> 29ms at 1080p)
- **Async effects processing**: Capture thread never blocks — zero preview latency
- **Python-side frame throttling**: No pipeline restart for mode/profile changes
- **Fused CUDA kernel**: Single GPU pass for alpha blend + enhance + vignette (0.1ms)
