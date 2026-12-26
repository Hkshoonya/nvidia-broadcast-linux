# NV Broadcast v1.5.6

## Reliability, Diagnostics, and Smoother Video

This release candidate is based on the source merged through
[`55de043`](https://github.com/Hkshoonya/nvidia-broadcast-linux/commit/55de0436cbb46cd54a6b003ce28010531c453428).
[v1.5.5](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.5)
remains the public release while the exact v1.5.6 packages, Store revisions and
candidate behavior are qualified in
[#245](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/245).

## Smoother supported CUDA replacement

DocZeus and the supported CUDA background-replacement modes can pipeline model
inference and ordered matte stages while compositing an older completed frame.
Each result remains attached to its own source pixels, timestamp, recording
event and capture generation. Results from a previous capture, incomplete
buffers and frames beyond the stage age budget are discarded before their
timing can be used. CPU inference and TensorRT remain on the serial path.

The stage handoff is nonblocking during Start, Stop, effect changes and Quit.
A stalled job cannot make a new capture race its matte state, and a held job at
Quit no longer keeps the desktop process alive after pipelines and recordings
have completed their bounded shutdown. Set
`NVBROADCAST_PIPELINED_INFERENCE=0` to retain the serial CUDA path.

BroOtti ([@BroOtti](https://github.com/BroOtti)) reproduced uneven replacement
on a 1080p60 camera and exercised Stop/Start, effect and resolution changes,
recording timestamps and held-inference shutdown. The pull request preserves
the submitter's AI-assistance disclosure.
([#220](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/220))

## Camera, effects and shutdown recovery

- Effect failures are reported from the first failed processed frame and the
  status clears only after sustained recovery. Raw fallbacks and Pause View do
  not falsely advance recovery.
- GPU-path output updates the FPS display, and an idle or stopped capture no
  longer leaves an old reading visible.
- A busy camera retries the selected mode with bounded backoff. Startup can
  skip a bounded run of malformed JPEG frames before reporting failure.
- Valid Linux cameras remain available when V4L2 enumerates them before a
  default-device error. Pause View continues writing its displayed frame to an
  active recording.
- SIGTERM and SIGINT request the normal application shutdown. Inline GPU
  inference receives a cancellation signal before capture teardown.
- Live background changes wait for the prior matte owner, and Eye Contact uses
  current-frame landmarks when they are ready and reports visible correction.

These changes are covered by
[#228](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/228),
[#236](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/236),
[#237](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/237),
[#240](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/240),
[#252](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/252),
[#257](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/257),
[#258](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/258),
[#259](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/259) and
[#260](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/260).

## Audio, Meeting and settings

The Linux virtual microphone has a bounded playback backlog, retires stalled
writers during shutdown, shows readable PulseAudio names and recovers after
supported audio-server restarts. Flatpak explains when a replaced audio socket
requires fully quitting and reopening Broadcast. Noise-strength changes are
coalesced and do not replace an otherwise healthy virtual microphone.

Meeting validates the selected microphone before opening its transcription WAV
and keeps its clock independent of an idle speaker monitor. A working selected
source can continue when the system default is silent. Cold transcription setup
is cancelled on Quit. Faster Whisper 1.2.1 support packages use its compatible
CT2, Tokenizers and AV bounds without replacing the chosen ONNX Runtime owner.

Settings saves are serialized and keep the old `config.toml` in place until its
replacement is ready. Startup recovers the newest usable backup when the main
file is missing or unreadable. An unplugged named Linux microphone stays
selected and visibly unavailable until the user chooses another input. Empty
microphone meter states now distinguish an unplugged jack, no signal and an
inactive microphone.

Relevant work:
[#226](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/226),
[#227](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/227),
[#231](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/231),
[#233](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/233),
[#238](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/238),
[#246](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/246),
[#248](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/248),
[#253](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/253),
[#256](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/256),
[#262](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/262) and
[#264](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/264).

## Runtime and package reliability

Source and native CUDA setup and the AMD64 Snap prepare versioned cuDNN names
inside the selected wheel runtime. Managed setup verifies file records and
rejects conflicting library ownership before activation. Background inference
reports its actual provider after a fallback, and `NVBROADCAST_CPU_THREADS`
provides an opt-in CPU inference limit. The dependency-light AMD64 Snap keeps
the qualified CuPy 14.2.0 profile rather than selecting a release whose new
mandatory dependencies are not staged.

Failed DEB or RPM provisioning restores the prior private runtime. The verified
local DEB upgrade helper can complete offline, minimal Debian systems receive
the required module configuration directories, and custom background browsing
works on GTK versions before 4.10. Fedora retains the separately documented,
experimental Python 3.15 CPU path.

Relevant work:
[#217](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/217),
[#222](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/222),
[#225](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/225),
[#229](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/229),
[#239](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/239),
[#241](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/241),
[#242](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/242),
[#243](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/243),
[#249](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/249),
[#250](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/250),
[#251](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/251) and
[#261](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/261).

## Contributor recognition

The cumulative in-app and repository credits include all previously accepted
contributors. This release adds the accepted work from:

- [Sujal Meghwal](https://github.com/SujalMeghwal): settings recovery, clean
  signal shutdown, camera retry, effect and FPS reporting, and microphone
  diagnostics.
- [BroOtti](https://github.com/BroOtti): reproduction and live hardware testing
  of pipelined background inference.
- [Braden Conrad](https://github.com/bconrad162): opt-in CPU inference tuning.
- [MrElmida](https://github.com/MrElmida): cuDNN sub-library compatibility and
  source runtime isolation.

See [CONTRIBUTORS.md](../CONTRIBUTORS.md) for cumulative evidence and delivery
notes. Recognition does not replace Git authorship or imply repository access.

## Security and remaining qualification

Pillow 13.0.0 is still the newest published release at candidate preparation.
CI remains fail-closed for every other advisory. Its temporary exception is
limited to the unreachable `ImageMath` finding, exact advisory identifiers and
January 9, 2027; [#266](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/266)
tracks removal as soon as a patched release is available.

The integrated code and dependency tree passed 2,097 local tests with 59
expected skips. PR #220 also passed fresh Python 3.11 and 3.14 checks, Linux
validation, contributor and secret checks, and a complete CPU Flatpak build.
Those results do not replace exact final-package testing.

Before stable publication, build and verify the final DEB, RPM, Apple Silicon
PKG, AMD64 and ARM64 Snaps and CPU Flatpak from one recorded commit. Exercise
applicable CPU, CUDA and TensorRT paths, real camera and alternate-microphone
recording, upgrade recovery and the candidate observation window described in
[the release checklist](RELEASE_CHECKLIST.md). The CoreAudio restart proposal
in draft #263 and the experimental Nix package in draft #18 are not part of
v1.5.6. Snap Store promotion and public website download links remain separate
post-qualification steps.
