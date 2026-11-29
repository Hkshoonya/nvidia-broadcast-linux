import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIM = REPO_ROOT / "scripts" / "_nvbroadcast_hide_system_ml.py"

PROBE = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_nvbroadcast_hide_system_ml", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    import tensorflow
except ModuleNotFoundError as exc:
    print("hidden", exc.name)
else:
    print("visible")
import unrelated_pkg
print("unrelated ok")
"""


class HideSystemMLTests(unittest.TestCase):
    def run_probe(self, **env):
        with tempfile.TemporaryDirectory() as outside:
            # A site directory outside sys.prefix stands in for distro packages.
            for name in ("tensorflow", "unrelated_pkg"):
                package = Path(outside, name)
                package.mkdir()
                (package / "__init__.py").write_text("")
            child_env = dict(os.environ, PYTHONPATH=outside)
            child_env.pop("NVBROADCAST_ALLOW_SYSTEM_TENSORFLOW", None)
            child_env.update(env)
            result = subprocess.run(
                [sys.executable, "-c", PROBE, str(SHIM)],
                capture_output=True, text=True, env=child_env, check=True,
            )
        return result.stdout.split("\n")

    def test_tensorflow_outside_runtime_is_hidden(self):
        lines = self.run_probe()
        self.assertEqual(lines[0], "hidden tensorflow")
        self.assertEqual(lines[1], "unrelated ok")

    def test_opt_out_keeps_system_tensorflow_visible(self):
        lines = self.run_probe(NVBROADCAST_ALLOW_SYSTEM_TENSORFLOW="1")
        self.assertEqual(lines[0], "visible")

    def test_source_installer_installs_shim_into_each_runtime(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn('scripts/_nvbroadcast_hide_system_ml.py', install_script)
        self.assertIn("_nvbroadcast_hide_system_ml.pth", install_script)


if __name__ == "__main__":
    unittest.main()
