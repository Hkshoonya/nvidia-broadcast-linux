"""Seed and check ordinary app settings on a disposable release QA runner."""

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

from nvbroadcast.core.config import load_config, save_config
from nvbroadcast.core.constants import CONFIG_FILE


def main():
    action = sys.argv[1]
    assert action in {"seed", "verify"}
    version = os.environ["SNAP_VERSION"]
    revision = os.environ["SNAP_REVISION"]
    snap_user_dir = Path(os.environ["SNAP_USER_DATA"]).parent
    assert CONFIG_FILE.resolve().is_relative_to(snap_user_dir.resolve())
    receipt = Path(os.environ["SNAP_USER_COMMON"]) / "arm64-qualification/settings.sha256"
    config = load_config()
    if action == "seed":
        previous_revision = {"aarch64": "191", "x86_64": "192"}[platform.machine()]
        assert (version, revision) == ("1.5.4", previous_revision)
        assert not CONFIG_FILE.exists()
        config.video.width, config.video.height, config.video.fps = 800, 600, 25
        config.audio.noise_intensity = 0.37
        save_config(config)
    digest = hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest()
    if action == "seed":
        receipt.write_text(digest + "\n")
    else:
        assert digest == receipt.read_text().strip(), "Snap update changed the configuration bytes"
    config = load_config()
    assert (config.video.width, config.video.height, config.video.fps) == (800, 600, 25)
    assert config.audio.noise_intensity == 0.37
    print(json.dumps({"action": action, "snap_version": version, "snap_revision": revision,
                      "settings_sha256": digest, "status": "pass"}, sort_keys=True))


if __name__ == "__main__":
    main()
