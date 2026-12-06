"""Hide distro-wide TensorFlow/Keras from this NV Broadcast runtime.

The runtime uses --system-site-packages for the distro GTK/GStreamer bindings.
A system TensorFlow then gets imported opportunistically by mediapipe and loads
its own OpenSSL, which breaks the system cryptography package. NV Broadcast does
not use TensorFlow, so packages found outside this venv are reported missing.
"""
import importlib.machinery
import os
import sys

_BLOCKED = {"tensorflow", "keras", "tf_keras"}
_PREFIX = os.path.realpath(sys.prefix) + os.sep


class _HideSystemML:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if path is not None or name not in _BLOCKED:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name)
        origin = spec and (spec.origin or next(iter(spec.submodule_search_locations or []), None))
        if origin and not os.path.realpath(origin).startswith(_PREFIX):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


if os.environ.get("NVBROADCAST_ALLOW_SYSTEM_TENSORFLOW") != "1":
    sys.meta_path.insert(0, _HideSystemML())
