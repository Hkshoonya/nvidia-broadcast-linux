"""Exercise the source installer's ML import filter during Python startup."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import venv


REPO_ROOT = Path(__file__).resolve().parents[1]
SHIM = REPO_ROOT / "scripts" / "_nvbroadcast_hide_system_ml.py"
MODULES = ("tensorflow", "keras", "tf_keras", "unrelated_pkg")
PROBE = """
import importlib, json

found = {}
for name in ("tensorflow", "keras", "tf_keras", "unrelated_pkg"):
    try:
        found[name] = importlib.import_module(name).ORIGIN
    except ModuleNotFoundError as error:
        found[name] = ["missing", error.name]
print(json.dumps(found))
"""


class HideSystemMLTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nvb system ml ")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        runtime = root / "runtime"
        venv.EnvBuilder(with_pip=False).create(runtime)
        self.python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.env = dict(os.environ)
        self.env.pop("NVBROADCAST_ALLOW_SYSTEM_TENSORFLOW", None)
        self.site = Path(self.run_python(
            "import sysconfig; print(sysconfig.get_path('purelib'))"
        ).strip())
        self.assertTrue(self.site.resolve().is_relative_to(runtime.resolve()))

        distro = root / "distro site"
        distro.mkdir()
        for name in MODULES:
            self.add_package(distro, name, "distro")
        # Expose the synthetic distro site after the runtime site, without
        # running hooks or loading packages from the actual host.
        (self.site / "00-synthetic-distro.pth").write_text(f"{distro}\n")

    @staticmethod
    def add_package(site, name, origin):
        package = site / name
        package.mkdir()
        (package / "__init__.py").write_text(f"ORIGIN = {origin!r}\n")

    def run_python(self, code, **env):
        result = subprocess.run(
            [str(self.python), "-I", "-c", code],
            env=self.env | env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout

    def install_hook(self):
        (self.site / SHIM.name).write_bytes(SHIM.read_bytes())
        (self.site / f"{SHIM.stem}.pth").write_text(f"import {SHIM.stem}\n")

    def test_startup_hook_blocks_only_external_ml(self):
        self.assertEqual(json.loads(self.run_python(PROBE)), dict.fromkeys(MODULES, "distro"))
        self.install_hook()
        self.assertEqual(json.loads(self.run_python(PROBE)), {
            "tensorflow": ["missing", "tensorflow"],
            "keras": ["missing", "keras"],
            "tf_keras": ["missing", "tf_keras"],
            "unrelated_pkg": "distro",
        })

    def test_startup_hook_preserves_runtime_local_tensorflow(self):
        self.add_package(self.site, "tensorflow", "runtime")
        self.install_hook()
        self.assertEqual(json.loads(self.run_python(PROBE))["tensorflow"], "runtime")

    def test_opt_out_keeps_distro_packages_visible(self):
        self.install_hook()
        result = self.run_python(PROBE, NVBROADCAST_ALLOW_SYSTEM_TENSORFLOW="1")
        self.assertEqual(json.loads(result), dict.fromkeys(MODULES, "distro"))

    def test_source_installer_installs_shim_into_each_runtime(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn(f'scripts/{SHIM.name}', install_script)
        self.assertIn(f'echo "import {SHIM.stem}" > "$venv_site/{SHIM.stem}.pth"', install_script)


if __name__ == "__main__":
    unittest.main()
