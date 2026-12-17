# NV Broadcast v1.5.6

**Release preparation.** The proposed source starts from
[`13f60f7`](https://github.com/Hkshoonya/nvidia-broadcast-linux/commit/13f60f7f05ae6342d346ae7150af4c774d1826f7).
[v1.5.5](https://github.com/Hkshoonya/nvidia-broadcast-linux/releases/tag/v1.5.5)
remains the public release while the v1.5.6 candidate is qualified.

## Linux virtual microphone and input names

The virtual microphone limits queued playback audio and retires stalled
writers during shutdown. The input selector uses readable PulseAudio device
descriptions while preserving the saved source identity. If the audio server
restarts, Broadcast can recreate its virtual microphone and wait for the
selected input to return.
([#226](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/226),
[#227](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/227),
[#231](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/231),
[#233](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/233))

At startup, Broadcast marks an unplugged saved Linux microphone or macOS
microphone as unavailable when it has a persistent device identifier. Select
a connected input to change the microphone for Rec and Meeting.
([#262](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/262),
[#263](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/263))

The GoXLR reporter observed no noticeable delay in TeamSpeak or T3 Code after
several days with the developmental backlog fix. They plan to test microphone
names and restart recovery when the combined fixes ship. A controlled Flatpak
test recovered when the audio server preserved its listening socket. If the
server replaces the socket and the sandbox holds the old connection, Broadcast
now shows when a full quit and reopen is needed.
([#198](https://github.com/Hkshoonya/nvidia-broadcast-linux/issues/198#issuecomment-7641434286),
[#238](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/238))

## Camera selection, recordings, and live effects

The Linux camera selector preserves valid entries when V4L2 lists cameras
before failing to open its default device. An independent test with the
Snap-packaged camera utility covered that failure with a generated camera.
The reported physical Kiyo Pro still needs a field check. Active recordings
retain the displayed frame while Pause View is on.
([#240](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/240),
[#228](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/228))

Switching background modes waits for the previous inference worker to finish
before starting inline inference. Eye Contact uses landmarks from the current
frame when ready and reports a correction when it changes output pixels. The
landmark tests included generated frames and a public portrait. The reported
Zorin and macOS camera setups still need their own checks.
([#236](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/236),
[#237](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/237))

## CUDA packaging and native-runtime recovery

Source and native CUDA installations and AMD64 Snap builds prepare versioned
cuDNN library names. Managed setup verifies library contents against the wheel
records and rejects conflicting ownership before activation. The manual CUDA
guide uses the verified runtime setup. RVM reports CPU fallback during startup,
warmup, and runtime recovery. `NVBROADCAST_CPU_THREADS` provides an opt-in cap
for CPU video inference threads.
([#222](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/222),
[#239](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/239),
[#241](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/241),
[#242](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/242),
[#243](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/243),
[#217](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/217))

If new runtime provisioning fails during a DEB or RPM upgrade, the installer
restores the previous private Python runtime. The Fedora source installer still
shows the opt-in Python 3.15 CPU instructions when supported interpreters lack
the desktop bindings.
([#229](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/229),
[#225](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/225))

Braden Conrad ([@bconrad162](https://github.com/bconrad162)) contributed
the CPU thread cap. [@MrElmida](https://github.com/MrElmida) contributed
the cuDNN library-name fix. The cumulative
[contributor record](../CONTRIBUTORS.md) describes their accepted work.

## Quit during meeting model setup

Broadcast now cancels its startup meeting model load when you quit. A
slow or unavailable network no longer holds the window open while the
model request retries.
([#246](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/246))

## Meeting transcription audio

Meeting checks the selected microphone before starting the transcription WAV.
A working selected mic can record even when the system default supplies no
audio. The speaker monitor can join the mix when audio resumes. Meeting keeps
the recording clock independent of an idle PulseAudio monitor. The installed
Flatpak retest covered an alternate microphone and both idle and active
speaker monitors with generated audio. [#253](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/253)

Meeting runtime setup uses dependencies supported by the bundled Faster
Whisper 1.2.1 backend. The native installers, Snap build, and in-app setup
select a compatible Tokenizers release and retain the selected ONNX Runtime.

## Settings recovery

An interrupted save leaves the previous settings file available until the new
file is ready. If the main settings file is missing or unreadable, Broadcast
loads the last usable backup, including after an interrupted save in a previous
version. Profile names and custom background paths can contain quotes and
backslashes. [@SujalMeghwal](https://github.com/SujalMeghwal) contributed the
settings save and recovery fix. [#256](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/256)

## Linux compatibility

The DEB, source installer and standalone virtual camera setup create missing
kernel module configuration directories before writing their settings. This
fixes setup on minimal Debian systems where the boot-time module directory
may be absent.
([#249](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/249),
[#250](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/250))

Replace mode can browse for a custom background on GTK versions before 4.10.
The native chooser preserves the image filters, starting directory and
previous selection when you cancel.
([#251](https://github.com/Hkshoonya/nvidia-broadcast-linux/pull/251))

## Candidate verification

The proposed release targets are the Ubuntu/Debian DEB, signed Fedora RPM,
notarized Apple Silicon PKG, and AMD64 and ARM64 Snaps. The x86_64 CPU Flatpak
preview has its own artifact and Wayland device qualification.

Build each package from the chosen release source and record its checksum and
provenance. Exercise changed camera, audio, GPU, recording, and upgrade
behavior in the affected packages. Physical ARM64 Linux camera and microphone
capture and speech playback from the exact native Linux packages remain open
coverage items. Follow the [release checklist](RELEASE_CHECKLIST.md) for
qualification, soak, Store promotion, and stable publication.

The December 12 package changelog entries and AppStream development entries
record candidate preparation. Set the stable AppStream entries and record
publication only once the release candidate is finalized.
