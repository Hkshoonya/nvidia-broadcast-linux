# NV Broadcast v1.5.5

**Published December 11, 2026.** Download the DEB, signed RPM or notarized
Apple Silicon PKG from [GitHub Releases](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.5).
The [Snap Store stable channel](https://snapcraft.io/nvbroadcast) carries
revision 194 on amd64 and 193 on arm64.

This maintenance update focuses on responsive startup, reduced processing
overhead, capture timing and clearer camera/face-effect recovery. The ordinary
Snap, online DEB/RPM and signed Apple Silicon PKG paths remain the release
targets.

## Responsive processing-mode and first-run checks

Provider checks run away from the desktop interface. Mode controls reuse
completed results, and first-run setup permits an explicit CPU choice while
GPU checks are pending. Saved Auto choices, automatic startup and retries wait
for verified results tied to the selected GPU and current window.

Closing setup or quitting the app cancels its owned provider-check children.
Cancellation is not cached as evidence that a runtime is unavailable. Existing
CPU/GPU execution validation and cold-start time limits remain in place; this
change does not enable an unverified processing mode
([PR #191](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/191)).

## Contain face-model initialization failures

The MediaPipe face landmarker and Auto Frame detector are created in an
isolated child before their native models are enabled in the app. A failed,
killed or timed-out initialization check leaves the affected optional effect
unavailable for that session instead of allowing that initialization failure
to stop Broadcast.

This contains the reported startup failure; it does not claim to repair the
underlying MediaPipe compatibility problem or every later native execution
failure. Contributed by
[@Nirusaki-Malaal](https://github.com/Nirusaki-Malaal)
([PR #180](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/180),
fixes [#179](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/179)).

## Clearer Eye Contact status and Fedora installation

The existing Eye Contact controls show whether tracking is waiting, a face is
missing, tracking failed, the eyes cannot be adjusted or a correction was
applied. Generated-frame comparisons preserve the previous gaze-correction
pixels. Natural/Gaze Lock behavior and conservative blink/occlusion limits are
unchanged. The specific M5/Tahoe quality report remains open under
[#150](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/150)
([PR #189](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/189)).

Fedora source installation requests the available `python3-gobject` and
`python3-cairo` packages. Guidance explains why an alternate Python alone does
not provide matching GTK/GStreamer bindings. Normal supported source
installation remains CPython 3.11–3.14
([#183](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/183)).

## Control scrolling

Scrolling over an effect slider leaves its value unchanged and lets GTK
scroll the containing page, including horizontal and Shift-modified input.
Keyboard adjustment and pointer dragging still change the slider. This also
prevents unintended noise-strength changes from restarting the virtual
microphone ([PR #199](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/199)).

## Contribution recognition

The About window presents Core Maintainers, Project Sponsors, Major Feature
Contributors and Contributors, with concise scopes for accepted work and a
separate sponsor section. Verified fixes remain eligible for recognition. Grouping
reflects reviewed technical depth and impact rather than line counts,
pull-request totals or sponsorship; it grants no repository permissions.

All accepted external credits remain. The registry, README and
[contributor record](../CONTRIBUTORS.md) retain public names, evidence and the
distinction between source acceptance and delivery. In particular, the
experimental Python 3.15 CPU tooling and native-model checks credited to
Mradul Kumar were accepted outside the frozen v1.5.4 source; recognition does not claim
that those changes were in that release or complete their pending platform
and package acceptance.

## RPM signature compatibility

The release signer requests an additional legacy header signature when
`rpmsign` supports it. Default RPM6 signatures on format6 packages can pass a
current reader while an RPM4 reader reports only valid digests, without a
verified publisher signature. The compatibility request preserves the modern
signature and the existing package-header, payload and key checks. Older
signing tools retain their existing command.

A disposable RSA signing fixture verifies the signature and file payload
with RPM6.0.2 and RPM4.18.2 readers. This test uses no publisher key; the final
publisher-signed release RPM still requires its own verification and identity
record. Package format and build environment are unchanged by this fix.

## Reduce Face Relighting frame cost

Face Relighting reduces repeated frame/color work while keeping its existing
lighting masks, strength and analysis cadence. Generated comparisons preserve
exact pixels and background-analysis state against the previous implementation
([PR #195](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/195)).
Full live FPS acceptance remains pending; this change does not claim that all
processing delays are resolved.

## Keep Face Relighting aligned with movement

Face Relighting uses a result completed for the current camera frame when it
becomes available during background processing, rather than keeping the older
snapshot taken before that work. With Relighting enabled, the shared face
tracker requests analysis for every processed frame without waiting for the
worker. A matching current-frame result with no face skips stale lighting
([PR #206](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/206)).

Lighting strength, quality, resolution and background-analysis cadence remain
unchanged. If the worker has not completed the current frame, the existing
cached fallback remains available. Tracking work can increase with Relighting
enabled; this correction does not guarantee a particular FPS or eliminate all
delay on slower hardware.

## Reduce repeated matte cleanup scans

Matte cleanup compares each eligible hole within its existing component bounds
instead of repeating a full-image comparison. It also reuses the edge
predicate, converts only selected previous-edge values and avoids a redundant
copy. Hole eligibility, cutoffs, selected pixels and temporal history remain
unchanged ([PR #201](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/201)).

Generated hole, hair/finger-gap, state and ownership checks preserve the prior
results. A generated 720p mask with 81 small holes reduced the fill helper's
median from 43.80 ms to 6.17 ms in alternating comparisons. This is a specific
helper workload, not a full-app FPS result; final live package performance and
edge acceptance remain separate.

## Respect the selected GPU during compositing

Mixed CPU/GPU effects explicitly use the selected Compute GPU for uploads,
compositing and GPU-matte bookkeeping, including on a fresh capture thread.
Each operation restores the thread's previous device even after a failure;
existing CPU fallback remains available. A separate cache boundary protects
device switches without serializing rendering with asynchronous inference.

Generated routing tests cover device selection, cache reuse/invalidation,
concurrent switches and error recovery while preserving the existing pixel
calculations. Native multi-GPU smoke and physical FPS acceptance remain pending.
This corrects device ownership; it does not establish the cause of every slow
background-processing frame or claim an FPS improvement.

## Bind reused CUDA inference after Stop/Start

For an RVM backend with CuPy already loaded and CUDA or TensorRT active, a
replacement capture thread explicitly selects the configured GPU before
reusing the session. The binding remains active through the backend's existing
shape and provider retries, then restores the caller's original device. A
classified binding failure can use the existing bounded session recovery; an
actual CPU fallback does not require another CUDA binding. Unrelated failures
remain visible
([PR #204](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/204)).

Sixteen isolated device/recovery tests passed, and the original callback failed
the controlled regression. Three normal Stop/Start cycles in the actual patched
preview also completed without additional invalid-resource, CUDA-session
recreation or camera-error log entries. The stopped and restarted camera
descriptors and controls matched their expected states. This is a short
restart check, not a measured FPS result, a long-session qualification or final
installed-package acceptance.

## Discard stale queued microphone output

After a temporary output-client stall, the virtual microphone discards complete
blocks that have waited more than 200 ms in its Python output queue before
starting a write. A full queue retains the newest block. Fresh blocks preserve
their order and samples, and concurrent queue updates cannot replace the
shutdown sentinel ([PR #202](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/202)).

A generated 550 ms stall replay reduced subsequent queue age from about 560 ms
to below 200 ms. This bounds residence in that queue only: capture and audio
processing, a write already in progress and downstream buffers remain outside
the bound. Physical microphone/consumer and long-session acceptance remain
separate; the device-specific report in
[#198](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/198) remains
open. This is not a guaranteed end-to-end latency limit.

## Restore stopped controls after terminal camera errors

When capture retries and the existing GPU fallback are exhausted, terminal
camera failure stops the pipeline through the existing deferred teardown and
restores Start Broadcast with the camera error. Previously, a session without
an active recording could keep reporting Streaming after capture had stopped.

Pipeline ownership and generation checks reject retired events. Queued GPU
recovery cannot reopen capture after ordinary Stop; an already requested
internal rebuild and incomplete-recording finalization retain their existing
behavior. Controlled lifecycle/UI regressions cover these transitions
([PR #203](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/203)). This
corrects stopped-state reporting and recovery control, without claiming to
repair every underlying CUDA, driver or camera failure or automatically restart
the camera.

## Preserve capture timing in recordings

Processed video keeps the capture event's timing on the recorder's shared
clock instead of acquiring a timestamp after the effects finish. The camera
may have been running for minutes before Rec starts; its timestamps are rebased
onto the new recording rather than copied directly. Frames from an earlier Rec
session or retired camera pipeline are discarded.

If a capture clock is unavailable when Rec starts, that session keeps arrival
timing so it can still record video. Missing source timestamps also retain an
arrival fallback. These cases do not claim proven capture-time alignment, and
older or duplicate timestamps are dropped rather than moved forward.

A generated H.264/AAC regression compares video markers with audio pulses after
injected 0, 100 and 300 ms processing waits. Its legacy control exposes the added
offset; the mapped case preserves relative event timing. This does not measure
physical camera/microphone latency or make expensive live effects run faster.
The installed Linux amd64 Snap candidate x15 produced complete video, clear
speech, and good lip sync in a physical camera recording with the system-default
microphone. Measured FPS and acceptance for other package formats still need
verification.
The maintainer also confirmed complete video, audible speech, and lip sync
in Rec and Meeting with the EMEET camera microphone selected. A separate
installed-runtime test used generated media to verify nondefault input routing
and video timestamp continuity.

Pause View can interrupt video in an active recording while audio continues.
Leave the preview running during recordings that need continuous video.
This also affects v1.5.4. [PR #228](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/228)
tracks the repair.

## Tray startup and Beauty processing

Set `nvbroadcast --minimized` in a desktop autostart command to start in the
tray after setup. The window opens if the tray is unavailable or disappears.
A second launch shows the running window. The reporter verified login startup,
TeamSpeak virtual microphone output and a second launch on KDE Wayland.
[#210](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/210),
[#209](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/209)

Beauty applies enhancement and edge darkening when fused processing falls
back, and it follows the selected GPU when settings or profiles change.
Generated tests on the RTX 3080 and RTX 5070 verified device switching and CPU
fallback. The hair-edge and Relighting visual check is tracked separately.
[#212](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/212),
[#213](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/213),
[#211](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/211)

## Startup and microphone fixes

On Linux, NVIDIA wheel libraries that need a dependency are retried after
another library loads. Strict Snap startup checks sysfs for v4l2loopback and
handles `lsmod` denial through the virtual-camera status path. Partial
DeepFilterNet strengths now mix audio from the same point in time. Validation
against the pinned model measured 40 ms for both signals, with full-strength
output unchanged. Braden Conrad contributed these fixes.
[#216](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/216),
[#218](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/218),
[#219](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/219)

Source-install runtime verification skips inherited TensorFlow and Keras when
MediaPipe tries an optional import. Runtime-local packages still resolve.
MrElmida contributed the fix. Real Python startup tests cover the installed hook
and the opt-out. [#221](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/221)

## Optional tooling stays separate

The source tree also contains explicitly opted-in development work:

- The experimental Linux x86_64 Python 3.15 CPU source route checks its pinned
  native runtime before activation. GPU support and Fedora 45 physical-device
  acceptance remain separate under
  [#184](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/184).
  Contributed by [@Nirusaki-Malaal](https://github.com/Nirusaki-Malaal)
  ([PR #185](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/185)).
- Optional native-candidate Python inventory generation defaults off. Its
  [first protected handoff](https://github.com/Hkshoonya/nvidia-broadcast-linux/actions/runs/41733325775)
  passed on historical `1.5.3-9.cpu` packages, recording 59 installed Python
  distributions per DEB/RPM inventory. Independent small-evidence readback
  verified the metadata chain; hosted jobs checked the large package archives
  and signatures. This is partial Python inventory, not complete native,
  interpreter, codec, model or license coverage, and does not qualify v1.5.5
  packages ([#60](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/60),
  [scope](PYTHON_SUPPLIER_INVENTORY.md)).
- Private macOS bindings for the unsigned offline prototype do not replace the
  default signed online PKG. The tested upstream
  [Flatpak CPU/x86_64 preview](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/flatpak-cpu-preview-20261106)
  is available separately with its own source, checksums and qualification.
  NixOS packaging remains under review.
- Snap revision promotion verifies exact release-tag provenance and captured
  revision IDs. Optional edge publication remains disabled by default and
  requires its own activation and credential qualification
  ([promotion policy](SNAP_EDGE_PROMOTION.md)).

## Published package verification

The [native package workflow](https://github.com/Hkshoonya/nvidia-broadcast-linux/actions/runs/47709359586)
built and attested the artifacts from the v1.5.5 tag, signed the RPM, and signed
and notarized the Apple Silicon PKG. The public artifacts match the reviewed
SHA-256 digests. See [how to verify a download](RELEASE_VERIFICATION.md).

The [Snap promotion workflow](https://github.com/Hkshoonya/nvidia-broadcast-linux/actions/runs/48869231435)
verified and promoted the reviewed candidate revisions. Fresh
[stable Store checks](https://github.com/Hkshoonya/nvidia-broadcast-linux/actions/runs/48869780486)
passed for both architectures. Physical camera and microphone capture on Linux
ARM64 and listening to spoken recordings from the exact native Linux DEB and
RPM remain outstanding. The [release tracking PR](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/224)
records candidate tests and their scope.

## Preview and candidate verification

Source tests and prior package checks retain their exact original scope. The
installed v1.5.4 Snap revision 192 and earlier Mac/device acceptance are
historical evidence, not acceptance of these new app bytes.

The installed pretag Snap x13 from source `0887cd1` passed CPU/CUDA/CuPy
execution and three normal Stop/Start cycles. The owner confirmed clean edges
and a complete, audible speech recording with good lip sync, but reported that
Relighting caught up late during movement.

In the corrected preview at 720p / DocZeus / Ultra with Eye Contact and
Relighting enabled, the owner reported that lighting followed movement much
better. That preview uses the same application source as PR #206. This is a
scoped movement improvement; it does not establish a particular FPS, elimination
of every delay or acceptance of the rebuilt final packages. The earlier x13
recording result retains its scope because the Relighting correction leaves
recording, capture timing and audio routing unchanged.

A subsequent installed x14 candidate passed CPU/CUDA/CuPy and three normal
restarts. Its visual test found hair-edge flicker and delayed lighting.
On December 4 the owner confirmed a steady hair edge, responsive lighting
and smooth movement at 720p / DocZeus / Ultra. The installed x15 candidate
passed that focused visual check with Replace, Beauty, Eye Contact, and
Relighting enabled. CPU, CUDA on the RTX 5070, and CuPy also passed on x15.
[#211](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/211)

Pre-tag workflows checked the candidate source, dependency resolution, package
contents, CPU inference, and generated recording.
Both real MediaPipe face models initialized and ran on public fixtures in the
installed x15 Snap. The notarized macOS rehearsal with the same application code
passed a physical camera preview and spoken recording check on an M2 Mac.

Each new package needs its own checksum and provenance; the new PKG needs its
own signing, notarization, stapling and Gatekeeper results. Separately built
Store revisions require their own identity and acceptance evidence. Observe
the affected behavior according to the [release checklist](RELEASE_CHECKLIST.md),
carrying forward evidence for behavior that remains unchanged.

The reported Eye Contact setup on an M5 Mac, physical Linux ARM64, and measured
FPS still need their own verification. TensorRT coverage depends on the
availability of the required runtime libraries.
Cumulative contributor credits remain in the app and
[CONTRIBUTORS.md](../CONTRIBUTORS.md).
