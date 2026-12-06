"""Qualification probe run inside the exact installed ARM64 Snap profile."""
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import time

import cv2
import mediapipe
import onnxruntime
import numpy as np

from nvbroadcast.runtime.probe import ProbeProvider, probe_execution_provider
from nvbroadcast.video import autoframe, face_landmarks

MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DETECTOR_SHA256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"
PORTRAIT_SHA256 = "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"


def verify_input(path, size, sha256):
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise RuntimeError(f"Fixture identity differs: {path.name}")


def main():
    architecture = platform.machine()
    assert architecture in {"aarch64", "x86_64"}
    assert os.environ["SNAP_VERSION"] == "1.5.5"
    assert version("filelock") == "4.3.3"
    common = Path(os.environ["SNAP_USER_COMMON"])
    handoff = common / "arm64-qualification"
    (handoff / "verify.pid").write_text(str(os.getpid()))
    label_receipt = handoff / "verified-apparmor"
    deadline = time.monotonic() + 20
    while not label_receipt.is_file() and time.monotonic() < deadline:
        time.sleep(0.1)
    profile = label_receipt.read_text().strip()
    assert profile == "snap.nvbroadcast.nvbroadcast (enforce)", profile
    snap_root = Path(os.environ["SNAP"]).resolve(strict=True)
    for module in (cv2, mediapipe, onnxruntime, autoframe, face_landmarks):
        origin = Path(module.__file__).resolve(strict=True)
        assert origin.is_relative_to(snap_root), (module.__name__, origin)
    assert onnxruntime.__version__ == "1.24.4"

    model = common / "models/face_landmarker.task"
    detector_model = common / "models/blaze_face_short_range.tflite"
    portrait = common / "arm64-qualification/portrait.jpg"
    verify_input(model, 3758596, MODEL_SHA256)
    verify_input(detector_model, 229746, DETECTOR_SHA256)
    verify_input(portrait, 176561, PORTRAIT_SHA256)
    assert face_landmarks._FACE_MODEL_SHA256 == MODEL_SHA256
    assert autoframe._FACE_DETECTOR_SHA256 == DETECTOR_SHA256

    cpu = probe_execution_provider(ProbeProvider.CPU, use_cache=False)
    assert cpu.success, cpu.failure_detail
    assert cpu.executed_providers == ("CPUExecutionProvider",)
    assert tuple(cpu.output) == (1.0, 4.0, 9.0, 16.0)

    frame = cv2.imread(str(portrait), cv2.IMREAD_COLOR)
    assert frame is not None, "the packaged OpenCV could not decode the portrait"
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    landmarker = face_landmarks.SharedFaceLandmarker()
    try:
        assert landmarker.ready, landmarker.detection_status.state
        points = landmarker.detect(frame)
        assert points is not None and len(points) == 478, landmarker.detection_status.state
        status = landmarker.detection_status.state
        assert status == "tracking"
        assert all(math.isfinite(value) for point in points for value in (point.x, point.y, point.z))
    finally:
        landmarker._worker_stop = True
        landmarker._worker_event.set()
        if landmarker._worker_thread is not None:
            landmarker._worker_thread.join(timeout=5)
            assert not landmarker._worker_thread.is_alive()
        if landmarker._landmarker is not None:
            landmarker._landmarker.close()

    framer = autoframe.AutoFrame()
    try:
        framer.enabled = True
        assert framer.available
        center = framer._detect_face(frame)
        assert center is not None and all(0 < coordinate < 1 for coordinate in center)
        framer.mode = "stable"
        framer.smoothing = 0
        framer.zoom_level = 1.0
        height, width = frame.shape[:2]
        assert np.array_equal(framer.process_frame_array(frame, width, height), frame)
        framer.zoom_level = 1.5
        cropped = framer.process_frame_array(frame, width, height)
        assert cropped.shape == frame.shape and not np.array_equal(cropped, frame)
    finally:
        framer.cleanup()

    print(json.dumps({
        "architecture": architecture,
        "apparmor_profile": profile,
        "snap_version": os.environ["SNAP_VERSION"],
        "cpu_provider": cpu.executed_providers[0],
        "cpu_model_sha256": cpu.model_sha256,
        "cpu_output": cpu.output,
        "face_model_sha256": MODEL_SHA256,
        "portrait_sha256": PORTRAIT_SHA256,
        "face_landmark_count": len(points),
        "face_tracking_status": status,
        "auto_frame_detected_face": True,
        "auto_frame_zoom_identity_and_crop": True,
        "face_detector_sha256": DETECTOR_SHA256,
        "scope": "Real packaged CPU and face inference on a public fixture inside strict Snap confinement.",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
