import json
import os
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class PackagingMetadataTests(unittest.TestCase):
    def _snap_description(self, snapcraft: str) -> str:
        marker = "description: |\n"
        start = snapcraft.index(marker) + len(marker)
        end = snapcraft.index("\ngrade:", start)
        lines = snapcraft[start:end].splitlines()
        return "\n".join(line[2:] if line.startswith("  ") else line for line in lines)

    def test_release_version_metadata_is_current(self):
        current = "1.5.6"
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        package_init = (REPO_ROOT / "src" / "nvbroadcast" / "__init__.py").read_text()
        readme = (REPO_ROOT / "README.md").read_text()
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text()
        metainfo_paths = (
            "data/com.doczeus.NVBroadcast.metainfo.xml",
            "packaging/flatpak/com.nvbroadcast.NVBroadcast.metainfo.xml",
        )
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        deb_changelog = (REPO_ROOT / "packaging" / "debian" / "changelog").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        docs_index = (REPO_ROOT / "docs" / "index.html").read_text()
        release_notes = (REPO_ROOT / "docs" / f"RELEASE_NOTES_{current}.md").read_text()

        self.assertIn(f'version = "{current}"', pyproject)
        self.assertIn(f'__version__ = "{current}"', package_init)
        self.assertIn(f"version: '{current}'", snapcraft)
        self.assertIn(f"What's new in v{current}", snapcraft)
        self.assertIn("title: NV Broadcast", snapcraft)
        self.assertTrue(deb_changelog.startswith(f"nvbroadcast ({current}-1) "))
        self.assertIn(f"Version:        {current}", rpm_spec)
        for path in metainfo_paths:
            with self.subTest(path=path):
                release = ET.parse(REPO_ROOT / path).find("./releases/release")
                self.assertIsNotNone(release)
                self.assertEqual(release.get("version"), current)
                self.assertEqual(release.get("date"), "2026-12-12")
        self.assertIn(f"## v{current}", changelog)
        self.assertIn("See [CHANGELOG.md](./CHANGELOG.md)", readme)
        # Website native downloads are updated after release publication;
        # Snap channel availability is reported separately.
        published = "1.5.5"
        self.assertIn(f"nvbroadcast_{published}-1_all.deb", docs_index)
        self.assertIn(f"nvbroadcast-{published}-1.noarch.rpm", docs_index)
        self.assertIn(f"NVBroadcast-{published}-1.pkg", docs_index)
        self.assertIn("docs/MACOS_SIGNING.md#test-the-signed-installer-on-your-mac", docs_index)
        self.assertIn("/opt/nvbroadcast/scripts/setup_macos_runtime.sh", docs_index)
        self.assertIn("/usr/local/bin/nvbroadcast", docs_index)
        self.assertIn(f"# NV Broadcast v{current}", release_notes)

    def test_debian_paths_install_cpu_recording_encoder(self):
        control = (REPO_ROOT / "packaging" / "debian" / "control").read_text()
        package_builder = (REPO_ROOT / "build-packages.sh").read_text()
        source_installer = (REPO_ROOT / "install.sh").read_text()
        dependency_setup = (REPO_ROOT / "setup_deps.sh").read_text()

        for path, contents in (
            ("packaging/debian/control", control),
            ("build-packages.sh", package_builder),
            ("install.sh", source_installer),
            ("setup_deps.sh", dependency_setup),
        ):
            self.assertIn("gstreamer1.0-plugins-ugly", contents, path)

    def test_fedora_paths_install_cpu_recording_encoder(self):
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        source_installer = (REPO_ROOT / "install.sh").read_text()

        self.assertNotIn("Requires:       gstreamer1-plugin-openh264", rpm_spec)
        self.assertIn("Recommends:     gstreamer1-plugin-openh264", rpm_spec)
        self.assertIn("Recommends:     openh264", rpm_spec)
        self.assertIn("gstreamer1-plugin-openh264", source_installer)

    def test_optional_recording_codecs_do_not_break_core_install(self):
        source = (REPO_ROOT / "install.sh").read_text()
        function = source.split("install_optional_recording_codecs() {", 1)[1].split(
            "\n# Check if a package is installed", 1
        )[0]
        function = "install_optional_recording_codecs() {" + function
        for available in (False, True):
            with self.subTest(available=available):
                script = "set -e\nPKG_MANAGER=dnf\n"
                script += "is_pkg_installed() { return 1; }\n"
                script += f"dnf() {{ return {0 if available else 1}; }}\n"
                script += "install_packages() { echo CODEC_TRANSACTION; return 1; }\n"
                script += function + "\ninstall_optional_recording_codecs\necho CORE_INSTALL_CONTINUES\n"
                result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("CORE_INSTALL_CONTINUES", result.stdout)
                self.assertEqual("CODEC_TRANSACTION" in result.stdout, available)

    def test_fedora_binding_packages_do_not_cancel_core_dependency_transaction(self):
        source = (REPO_ROOT / "install.sh").read_text()
        functions = source.split("get_packages() {", 1)[1].split(
            "\ninstall_optional_recording_codecs() {", 1
        )[0]
        functions = "get_packages() {" + functions
        for manager in ("dnf", "yum"):
            with self.subTest(package_manager=manager):
                # DNF rejects the complete transaction when any requested name
                # is absent. Model the obsolete name without changing the host.
                script = "set -e\n" + functions
                script += """
sudo() { "$@"; }
repo_install() {
    for arg in "$@"; do
        if [ "$arg" = "python3-gobject-cairo" ]; then
            echo "No match for argument: $arg" >&2
            return 1
        fi
    done
    printf 'INSTALLED %s\\n' "$@"
}
dnf() { repo_install "$@"; }
yum() { repo_install "$@"; }
"""
                script += f"PKG_MANAGER={manager}\nget_packages\n"
                script += 'install_packages "$PKGS_PYTHON $PKGS_GTK $PKGS_GST"\n'
                script += "echo CORE_DEPENDENCIES_INSTALLED\n"
                result = subprocess.run(
                    ["bash", "-c", script], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("INSTALLED python3-gobject", result.stdout)
                self.assertIn("INSTALLED python3-cairo", result.stdout)
                self.assertIn("INSTALLED gtk4-devel", result.stdout)
                self.assertIn("INSTALLED gstreamer1-devel", result.stdout)
                self.assertIn("CORE_DEPENDENCIES_INSTALLED", result.stdout)

    def test_published_native_downloads_protect_legacy_upgrades(self):
        website = (REPO_ROOT / "docs" / "index.html").read_text()
        commands = website.split("const commands = {", 1)[1].split("};", 1)[0]
        commands = commands.split("\n  snap:", 1)[0]

        self.assertNotIn("sudo dpkg -i", commands)
        self.assertIn("nvbroadcast-native-upgrade", commands)
        self.assertIn("SHA256SUMS.packages | sha256sum -c -", commands)
        self.assertEqual(commands.count("set -euo pipefail"), 2)
        self.assertEqual(commands.count("WORKDIR=$(mktemp -d)"), 2)
        self.assertEqual(commands.count("wget --https-only"), 2)
        self.assertIn("if dpkg-query", commands)
        self.assertIn("if rpm -q nvbroadcast", commands)
        self.assertIn("sudo apt-get install --yes --no-remove", commands)
        self.assertIn("sudo dnf install --assumeyes", commands)

    def test_public_homepage_and_search_metadata_are_canonical(self):
        canonical = "https://nvbroadcast.com"
        retired = "nvbroadcast.domjarvis.com"
        homepage_files = (
            "README.md",
            "pyproject.toml",
            "build-packages.sh",
            "packaging/debian/control",
            "packaging/rpm/nvbroadcast.spec",
            "snap/snapcraft.yaml",
            "data/com.doczeus.NVBroadcast.metainfo.xml",
            "src/nvbroadcast/__init__.py",
            "src/nvbroadcast/ui/window.py",
            "docs/index.html",
        )

        for relative in homepage_files:
            content = (REPO_ROOT / relative).read_text()
            self.assertIn(canonical, content, relative)
            self.assertNotIn(retired, content, relative)

        self.assertEqual((REPO_ROOT / "docs" / "CNAME").read_text().strip(), "nvbroadcast.com")

        website = (REPO_ROOT / "docs" / "index.html").read_text()
        self.assertIn('<link rel="canonical" href="https://nvbroadcast.com/">', website)
        self.assertIn('<meta property="og:url" content="https://nvbroadcast.com/">', website)
        self.assertIn(
            '<meta property="og:image" content="https://nvbroadcast.com/og-image.png">',
            website,
        )
        self.assertIn('<meta name="twitter:card" content="summary_large_image">', website)
        self.assertNotIn('<meta name="keywords"', website)

        structured = website.split('<script type="application/ld+json">', 1)[1].split(
            "</script>", 1
        )[0]
        graph = json.loads(structured)["@graph"]
        nodes = {node["@type"]: node for node in graph}
        self.assertEqual(nodes["WebSite"]["url"], f"{canonical}/")
        application = nodes["SoftwareApplication"]
        self.assertEqual(application["softwareVersion"], "1.5.5")
        self.assertEqual(application["applicationCategory"], "MultimediaApplication")
        self.assertEqual(application["offers"]["price"], "0")

        robots = (REPO_ROOT / "docs" / "robots.txt").read_text()
        self.assertIn("User-agent: *\nAllow: /", robots)
        self.assertIn(f"Sitemap: {canonical}/sitemap.xml", robots)

        sitemap = ET.parse(REPO_ROOT / "docs" / "sitemap.xml").getroot()
        namespace = {"sitemap": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        self.assertEqual(
            sitemap.findtext("sitemap:url/sitemap:loc", namespaces=namespace),
            f"{canonical}/",
        )

        image = (REPO_ROOT / "docs" / "og-image.png").read_bytes()
        self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", image[16:24]), (1200, 630))

    def test_snap_description_stays_within_store_limit(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        description = self._snap_description(snapcraft)
        self.assertLessEqual(len(description), 4096)

    def test_snap_summary_stays_descriptive_between_releases(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        summary = re.search(r"^summary: (.+)$", snapcraft, flags=re.MULTILINE).group(1)

        self.assertLessEqual(len(summary), 79)
        self.assertIn("virtual camera", summary.lower())
        self.assertIn("background", summary.lower())
        self.assertNotRegex(summary, r"\bv?\d+\.\d+")

    def test_install_script_uses_supported_tensorrt_command(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        wheel_requirement = (
            "tensorrt-cu12-libs @ https://pypi.nvidia.com/tensorrt-cu12-libs/"
            "tensorrt_cu12_libs-10.16.0.72-py3-none-manylinux_2_28_x86_64.whl"
            "#sha256=a337c55b2ab34c097e14bd8be3e11bce67ee6705a4083604736ee6573f102bf5"
            " ; sys_platform == 'linux' and platform_machine == 'x86_64'"
        )
        self.assertEqual(
            pyproject["project"]["optional-dependencies"]["tensorrt"],
            [wheel_requirement],
        )
        self.assertIn('TENSORRT_INDEX_URL="https://pypi.nvidia.com"', install_script)
        self.assertIn(
            'pip\" install --index-url "$TENSORRT_INDEX_URL"',
            install_script,
        )
        self.assertIn('--only-binary tensorrt-cu12-libs "$TENSORRT_REQUIREMENT"', install_script)
        self.assertIn("version('tensorrt-cu12-libs')", install_script)
        self.assertIn("rerun ./install.sh --runtime cuda", install_script)
        self.assertNotIn("tensorrt-cu12-bindings", install_script)
        self.assertNotIn("pip\" install tensorrt-cu12 onnx", install_script)
        self.assertIn("requires Python 3.11-3.14", install_script)
        self.assertIn("--variant cuda --provider tensorrt", install_script)
        self.assertIn("Python runtime notice", install_script)
        self.assertIn("some premium paths use safer defaults", install_script)
        self.assertIn('rc=$?; echo ""; echo "ERROR: Installation failed at line $LINENO (exit code $rc)"', install_script)
        self.assertIn("cupy-cuda12x>=14.1.1,<15", install_script)
        self.assertIn("preload_nvidia_runtime_libs; preload_nvidia_runtime_libs(); import cupy", install_script)
        self.assertIn("CuPy installed but verification failed.", install_script)

    def test_source_installer_selects_and_validates_one_runtime_variant(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn("--runtime auto|cpu|cuda] [--with-meeting", install_script)
        self.assertIn("[--python /path/to/python]", install_script)
        self.assertIn("scripts/select_python_interpreter.sh", install_script)
        self.assertIn("--require-desktop-bindings", install_script)
        self.assertIn("Python desktop bindings ... OK", install_script)
        self.assertIn('"$PYTHON_BIN" -m venv "$VENV_DIR"', install_script)
        self.assertIn("source_runtime.py", install_script)
        self.assertIn('--variant "$1"', install_script)
        self.assertIn('--meeting-backends "$meeting_backends"', install_script)
        self.assertLess(
            install_script.index('install_runtime_variant "$SELECTED_RUNTIME_VARIANT"'),
            install_script.index("Verifying GPU acceleration"),
        )
        self.assertNotIn('rm -rf -- "$VENV_DIR"', install_script)
        self.assertIn('prepare_candidate', install_script)
        self.assertIn('activate "$CANDIDATE_VENV"', install_script)
        self.assertIn("CUDA_ACCEL_AVAILABLE=true", install_script)
        self.assertIn("CUDA execution probe ... OK", install_script)
        self.assertIn("--variant cuda --provider tensorrt", install_script)
        self.assertIn("TensorRT execution probe ... OK", install_script)
        self.assertIn('if [ "$TRT_INSTALLED" = true ]; then', install_script)
        self.assertNotIn("get_available_providers", install_script)
        self.assertIn("Runtime switch: stop NVBroadcast", install_script)
        self.assertIn("unavailable until CuPy installs", install_script)
        self.assertIn("CUDA modes still need GPU inference runtime", install_script)

    def test_runtime_readiness_requires_fresh_process_model_execution(self):
        runtime_cli = (
            REPO_ROOT / "src" / "nvbroadcast" / "runtime" / "__main__.py"
        ).read_text()
        probe = (
            REPO_ROOT / "src" / "nvbroadcast" / "runtime" / "probe.py"
        ).read_text()
        readme = (REPO_ROOT / "README.md").read_text()

        self.assertIn("probe_execution_provider(provider, use_cache=False)", runtime_cli)
        self.assertIn('"session.disable_cpu_ep_fallback", "1"', probe)
        self.assertIn("session.disable_fallback()", probe)
        self.assertIn("_profile_execution_providers", probe)
        self.assertIn("PROBE_MODEL_SHA256", probe)
        self.assertIn(
            ".venv/bin/python -m nvbroadcast.runtime --variant cuda",
            readme,
        )
        self.assertNotIn(
            'import onnxruntime as ort; print(ort.get_available_providers())',
            readme,
        )

    def test_source_setup_targets_select_one_runtime_owner(self):
        setup_script = (REPO_ROOT / "setup_deps.sh").read_text()
        makefile = (REPO_ROOT / "Makefile").read_text()

        preflight = (
            ".venv/bin/python scripts/install_runtime_variant.py \\\n"
            "            --project . --variant cpu --meeting-backends none \\\n"
            "            --source-venv .venv --preflight-only"
        )
        runtime_install = (
            ".venv/bin/python scripts/install_runtime_variant.py \\\n"
            "    --project . --variant cpu --meeting-backends none \\\n"
            "    --source-venv .venv --editable"
        )
        self.assertIn(preflight, setup_script)
        self.assertIn(runtime_install, setup_script)
        preflight_calls = [
            match.start()
            for match in re.finditer(
                r"^preflight_python_environment$", setup_script, flags=re.MULTILINE
            )
        ]
        self.assertEqual(len(preflight_calls), 2)
        self.assertLess(
            preflight_calls[0],
            setup_script.index("sudo apt install"),
        )
        self.assertLess(
            setup_script.index("sudo apt install"),
            preflight_calls[1],
        )
        self.assertLess(
            preflight_calls[1],
            setup_script.index("python3 -m venv .venv"),
        )
        self.assertLess(
            preflight_calls[1],
            setup_script.index(".venv/bin/pip install --upgrade"),
        )

        setup_targets = {
            "install": "$(RUNTIME_INSTALLER) --variant cpu",
            "install-gpu": "$(RUNTIME_INSTALLER) --variant cuda",
            "dev": "$(RUNTIME_INSTALLER) --variant cpu --development",
            "dev-gpu": "$(RUNTIME_INSTALLER) --variant cuda --development",
        }
        for target, command in setup_targets.items():
            recipe = f"{target}: $(VENV)\n\t{command}"
            self.assertIn(recipe, makefile)

        self.assertNotIn("\t$(PIP) install -e .\n", makefile)
        self.assertNotIn('\t$(PIP) install -e ".[dev]"', makefile)
        self.assertIn("--source-venv $(VENV) --editable", makefile)

    def test_source_installer_guards_live_environment_before_mutations(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        guard_calls = [
            match.start()
            for match in re.finditer(
                r"^guard_source_environment$", install_script, flags=re.MULTILINE
            )
        ]

        self.assertEqual(len(guard_calls), 2)
        self.assertLess(guard_calls[0], install_script.index("# ─── Step 1:"))

        environment_step = install_script.index("# ─── Step 3:")
        first_environment_mutation = install_script.index(
            '"$VENV_DIR/bin/pip" install --upgrade', environment_step
        )
        self.assertGreater(guard_calls[1], environment_step)
        self.assertLess(guard_calls[1], first_environment_mutation)
        self.assertIn('"$RUNTIME_HELPER" --project "$SCRIPT_DIR" guard', install_script)
        self.assertIn(
            "Stop NVBroadcast and any audio or virtual-camera service", install_script
        )
        self.assertIn(
            "systemctl --user stop nvbroadcast-vcam.service", install_script
        )

    def test_managed_python_environments_disable_user_site_packages(self):
        system_site_files = (
            "README.md",
            "Makefile",
            "setup_deps.sh",
            "install.sh",
            "install_macos.sh",
            "scripts/setup_macos_runtime.sh",
            "scripts/setup_linux_native_runtime.py",
            ".github/workflows/pr-checks.yml",
            ".github/workflows/build-packages.yml",
        )
        for relative in system_site_files:
            content = (REPO_ROOT / relative).read_text()
            self.assertIn("--system-site-packages", content, relative)
            self.assertIn("PYTHONNOUSERSITE", content, relative)

        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn("export PYTHONNOUSERSITE=1", install_script)
        # Generated source launchers are executed in the behavioral runtime tests.
        helper = (REPO_ROOT / "scripts/source_runtime.py").read_text()
        self.assertIn('os.environ["PYTHONNOUSERSITE"] = "1"', helper)
        self.assertIn("Environment=PYTHONNOUSERSITE=1", install_script)

        build_script = (REPO_ROOT / "build-packages.sh").read_text()
        self.assertGreaterEqual(
            build_script.count("export PYTHONNOUSERSITE=1"),
            3,
        )
        self.assertIn("Environment=PYTHONNOUSERSITE=1", build_script)

        deb_rules = (REPO_ROOT / "packaging" / "debian" / "rules").read_text()
        self.assertEqual(deb_rules.count("export PYTHONNOUSERSITE=1"), 2)
        self.assertIn("Environment=PYTHONNOUSERSITE=1", deb_rules)

        rpm_spec = (
            REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec"
        ).read_text()
        self.assertEqual(rpm_spec.count("export PYTHONNOUSERSITE=1"), 2)
        self.assertIn("Environment=PYTHONNOUSERSITE=1", rpm_spec)

    def test_source_installer_does_not_auto_enable_headless_vcam_service(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn("NVBROADCAST_ENABLE_HEADLESS_SERVICE", install_script)
        self.assertIn("installed but disabled by default", install_script)
        self.assertIn("disable nvbroadcast-vcam.service", install_script)
        self.assertIn("stop nvbroadcast-vcam.service", install_script)

    def test_source_setup_safely_migrates_live_v4l2loopback_label(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        setup_script = (REPO_ROOT / "scripts" / "setup_v4l2loopback.sh").read_text()

        for script in (install_script, setup_script):
            self.assertIn("LIVE", script)
            self.assertIn("LOOPBACK_COUNT", script)
            self.assertIn("fuser -s", script)
            self.assertIn("modprobe -r v4l2loopback", script)
            self.assertIn("Skipping live", script)
            self.assertIn("NVBROADCAST_VCAM_DEVICE_NUM", script)
            self.assertIn("NVBROADCAST_VCAM_DEVICE", script)
            self.assertIn("is not a v4l2loopback virtual camera", script)
            self.assertIn("NV Broadcast|NVbroadcast", script)
            self.assertIn('card_label="${', script)

    def test_source_virtual_camera_setup_on_minimal_linux(self):
        install_script = (REPO_ROOT / "install.sh").read_text()
        step_start = install_script.index('echo "[2/7]')
        step_end = install_script.index("# ─── Step 3:", step_start)
        scripts = {
            "source installer": "set -eE\n" + install_script[step_start:step_end],
            "standalone setup": (REPO_ROOT / "scripts/setup_v4l2loopback.sh").read_text(),
        }
        for setup, script in scripts.items():
            with self.subTest(setup=setup), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                commands = root / "commands"
                commands.mkdir()
                for command in ("grep", "mkdir", "rm", "tee"):
                    (commands / command).symlink_to(shutil.which(command))
                sudo = commands / "sudo"
                sudo.write_text(
                    '#!/bin/sh\ncase "$1" in\n'
                    '  mkdir|rm|tee) exec "$@" ;;\n'
                    '  modprobe) : > module-loaded ;;\n'
                    '  *) exit 98 ;;\nesac\n'
                )
                sudo.chmod(0o755)
                lsmod = commands / "lsmod"
                lsmod.write_text("#!/bin/sh\nexit 0\n")
                lsmod.chmod(0o755)
                # Run the real setup code with filesystem paths and kernel commands isolated.
                script = (
                    script.replace("/etc/", "etc/")
                    .replace("/sys/class/video4linux/", "sys/class/video4linux/")
                    .replace('="/dev/video${', '="dev/video${')
                )
                env = {
                    "PATH": str(commands),
                    "NVBROADCAST_VCAM_DEVICE_NUM": "27",
                }
                result = subprocess.run(
                    ["/bin/bash", "-c", script], cwd=root, env=env,
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                conf = root / "etc/modprobe.d/nvbroadcast-v4l2loopback.conf"
                autoload = root / "etc/modules-load.d/nvbroadcast-v4l2loopback.conf"
                self.assertTrue(conf.is_file(), result.stdout + result.stderr)
                self.assertIn('video_nr=27 card_label="NVbroadcast"', conf.read_text())
                self.assertEqual(autoload.read_text(), "v4l2loopback\n")
                self.assertTrue((root / "module-loaded").is_file())

    def test_core_runtime_includes_audio_denoiser_import_dependencies(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn(
            '"pyrnnoise>=0.4; sys_platform == \'linux\'"', pyproject
        )
        # av 17 removed av.option (needed by pyrnnoise->audiolab); av 14
        # added Codec.canonical_name. Only 16.x satisfies both.
        self.assertIn('"av>=16,<17"', pyproject)
        self.assertIn("- pyrnnoise", snapcraft)
        self.assertIn("- av>=16,<17", snapcraft)
        self.assertIn("- gnome-settings-daemon-common", snapcraft)
        self.assertIn("interface: dbus", snapcraft)
        self.assertIn("bus: session", snapcraft)
        self.assertIn("name: com.doczeus.NVBroadcast", snapcraft)
        self.assertIn("- nvbroadcast-dbus", snapcraft)
        self.assertIn("import av; import av.option", install_script)
        self.assertIn("av ... OK", install_script)

    def test_runtime_dependency_floors_include_security_fixes(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        build_workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()

        for content in (pyproject, snapcraft, build_workflow):
            self.assertIn("onnx>=1.22.0", content)
            self.assertIn("click>=8.3.3", content)
            self.assertIn("protobuf>=6.33.5,<7", content)

        for content in (pyproject, snapcraft, build_workflow):
            self.assertIn("opencv-contrib-python>=4.8.1.78,<5", content)
            self.assertNotIn("opencv-python-headless", content)
            self.assertIn("Pillow>=13.0.0", content)

        self.assertIn("pyvirtualcam>=0.14", pyproject)
        self.assertIn('"packaging>=26.0"', pyproject)
        self.assertIn("pytest>=9.0.3", tomllib.loads(pyproject)["project"]["optional-dependencies"]["dev"])
        self.assertIn('"mediapipe>=1.0.0"', pyproject)
        self.assertNotIn("\n      - mediapipe\n", snapcraft)
        self.assertIn(
            '"onnxruntime>=1.23.2,<1.24; sys_platform == \'darwin\'"',
            pyproject,
        )
        self.assertFalse((REPO_ROOT / "requirements.txt").exists())

        installers = (
            REPO_ROOT / "install.sh",
            REPO_ROOT / "install_macos.sh",
            REPO_ROOT / "setup_deps.sh",
            REPO_ROOT / "scripts" / "setup_linux_native_runtime.py",
            REPO_ROOT / "scripts" / "setup_macos_runtime.sh",
        )
        for installer in installers:
            self.assertIn("pip>=26.2.2", installer.read_text(), str(installer))
            contents = installer.read_text()
            fixed_wheel = "pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
            self.assertIn(fixed_wheel, contents, str(installer))
            self.assertLess(contents.index(fixed_wheel), contents.index("pip>=26.2.2"), str(installer))
            self.assertIn(
                "setuptools>=84.1.0", installer.read_text(), str(installer)
            )

        install_script = (REPO_ROOT / "install.sh").read_text()
        self.assertIn(
            "CORE_PY_MODULES=(numpy cv2 onnxruntime PIL psutil onnx mediapipe)",
            install_script,
        )
        self.assertIn('requires = ["setuptools>=84.1.0", "wheel"]', pyproject)
        self.assertIn("pip>=26.2.2", build_workflow)
        self.assertIn("setuptools>=84.1.0", build_workflow)

    def test_native_package_payloads_use_safe_ownership_and_permissions(self):
        build_script = (REPO_ROOT / "build-packages.sh").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()

        self.assertIn("mktemp -d", build_script)
        self.assertIn("dpkg-deb -Zxz --root-owner-group --build", build_script)
        self.assertIn("--ownership recommended", build_script)
        self.assertGreaterEqual(build_script.count('-type f -exec chmod 644 {} +'), 2)
        self.assertEqual(build_script.count('-o -name "*.egg-info"'), 3)
        self.assertIn("packaging/debian/copyright", build_script)
        self.assertIn("packaging/debian/changelog", build_script)
        self.assertIn("/^#DEBHELPER#$/d", build_script)
        self.assertIn("%{buildroot}/opt/nvbroadcast -type f -exec chmod 644 {} +", rpm_spec)
        self.assertIn(
            "chmod 644 LICENSE NOTICE README.md CONTRIBUTORS.md",
            rpm_spec,
        )

        for relative in ("LICENSE", "NOTICE", "README.md", "CONTRIBUTORS.md"):
            self.assertEqual((REPO_ROOT / relative).stat().st_mode & stat.S_IXUSR, 0, relative)

    @unittest.skipUnless(
        sys.platform == "linux"
        and shutil.which("dpkg-deb"),
        "requires Linux dpkg-deb",
    )
    def test_direct_deb_builds_are_reproducible(self):
        with tempfile.TemporaryDirectory(prefix="nvbroadcast-repro-deb-") as directory:
            project = Path(directory)
            for name in ("src", "data", "configs", "packaging", "scripts"):
                shutil.copytree(REPO_ROOT / name, project / name)
            for name in (
                "build-packages.sh", "pyproject.toml", "LICENSE", "NOTICE",
                "README.md", "CONTRIBUTORS.md",
            ):
                shutil.copy2(REPO_ROOT / name, project / name)

            environment = os.environ.copy()
            environment.pop("SOURCE_DATE_EPOCH", None)

            def build() -> bytes:
                subprocess.run(
                    ["bash", "build-packages.sh", "deb"],
                    cwd=project,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                packages = list((project / "dist" / "deb").glob("nvbroadcast_*.deb"))
                self.assertEqual(len(packages), 1)
                return packages[0].read_bytes()

            first = build()
            time.sleep(1.1)
            self.assertEqual(first, build())

            environment["SOURCE_DATE_EPOCH"] = "4102444800"
            future = build()
            time.sleep(1.1)
            self.assertEqual(future, build())

            environment["SOURCE_DATE_EPOCH"] = "1600000000"
            self.assertNotEqual(first, build())
            environment["SOURCE_DATE_EPOCH"] = "invalid"
            with self.assertRaises(subprocess.CalledProcessError):
                build()

    @unittest.skipUnless(
        sys.platform == "linux"
        and shutil.which("rpmbuild")
        and shutil.which("rpm"),
        "requires Linux rpmbuild and rpm",
    )
    def test_direct_rpm_builds_are_reproducible(self):
        with tempfile.TemporaryDirectory(prefix="nvbroadcast-repro-rpm-") as directory:
            project = Path(directory)
            for name in ("src", "data", "configs", "packaging", "scripts"):
                shutil.copytree(REPO_ROOT / name, project / name)
            for name in (
                "build-packages.sh", "pyproject.toml", "LICENSE", "NOTICE",
                "README.md", "CONTRIBUTORS.md",
            ):
                shutil.copy2(REPO_ROOT / name, project / name)

            environment = os.environ.copy()
            environment.pop("SOURCE_DATE_EPOCH", None)

            def build() -> tuple[bytes, Path]:
                subprocess.run(
                    ["bash", "build-packages.sh", "rpm"],
                    cwd=project,
                    env=environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                packages = list((project / "dist" / "rpm").glob("nvbroadcast-*.rpm"))
                self.assertEqual(len(packages), 1)
                return packages[0].read_bytes(), packages[0]

            first, package = build()
            time.sleep(1.1)
            self.assertEqual(first, build()[0])
            header = subprocess.check_output(
                ["rpm", "-qp", "--qf", "%{BUILDTIME} %{BUILDHOST}", str(package)],
                text=True,
            )
            self.assertEqual(header.split()[1], "nvbroadcast")

            environment["SOURCE_DATE_EPOCH"] = "4102444800"
            future, _ = build()
            time.sleep(1.1)
            self.assertEqual(future, build()[0])

            environment["SOURCE_DATE_EPOCH"] = "1600000000"
            self.assertNotEqual(first, build()[0])
            environment["SOURCE_DATE_EPOCH"] = "invalid"
            with self.assertRaises(subprocess.CalledProcessError):
                build()

    @unittest.skipUnless(sys.platform == "linux", "requires Linux shell tools")
    def test_explicit_rpm_build_requires_tool_and_new_artifact(self):
        with tempfile.TemporaryDirectory(prefix="nvbroadcast-rpm-errors-") as directory:
            root = Path(directory)
            missing_tool = root / "missing-tool"
            missing_tool.mkdir()
            for name in ("build-packages.sh", "pyproject.toml"):
                shutil.copy2(REPO_ROOT / name, missing_tool / name)

            limited_path = root / "limited-path"
            limited_path.mkdir()
            for name in ("bash", "dirname", "python3"):
                (limited_path / name).symlink_to(shutil.which(name))
            environment = os.environ.copy()
            environment["PATH"] = str(limited_path)
            result = subprocess.run(
                ["bash", "build-packages.sh", "rpm"],
                cwd=missing_tool,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("rpmbuild not found", result.stderr)

            no_artifact = root / "no-artifact"
            no_artifact.mkdir()
            for name in ("src", "data", "configs", "packaging", "scripts"):
                shutil.copytree(REPO_ROOT / name, no_artifact / name)
            for name in (
                "build-packages.sh", "pyproject.toml", "LICENSE", "NOTICE",
                "README.md", "CONTRIBUTORS.md",
            ):
                shutil.copy2(REPO_ROOT / name, no_artifact / name)
            stale = no_artifact / "dist" / "rpm" / "nvbroadcast-stale.rpm"
            stale.parent.mkdir(parents=True)
            stale.write_bytes(b"old RPM")
            fake_bin = root / "fake-bin"
            fake_bin.mkdir()
            fake_rpmbuild = fake_bin / "rpmbuild"
            fake_rpmbuild.write_text("#!/bin/sh\nexit 0\n")
            fake_rpmbuild.chmod(0o755)
            environment["PATH"] = f"{fake_bin}:{os.environ['PATH']}"
            environment.pop("SOURCE_DATE_EPOCH", None)
            result = subprocess.run(
                ["bash", "build-packages.sh", "rpm"],
                cwd=no_artifact,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("produced no RPM artifact", result.stderr)
            self.assertEqual(stale.read_bytes(), b"old RPM")

    def test_canonical_notice_and_contributors_ship_in_package_payloads(self):
        records = ("NOTICE", "CONTRIBUTORS.md")
        manifest = (REPO_ROOT / "MANIFEST.in").read_text()
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        build_script = (REPO_ROOT / "build-packages.sh").read_text()
        debian_rules = (REPO_ROOT / "packaging" / "debian" / "rules").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        macos_installer = (REPO_ROOT / "install_macos.sh").read_text()
        build_workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()

        self.assertIn('"share/doc/nvbroadcast"', pyproject)
        for record in records:
            with self.subTest(record=record):
                self.assertIn(f"include {record}", manifest)
                self.assertIn(f'"{record}"', pyproject)
                self.assertIn(record, build_script)
                self.assertIn(record, debian_rules)
                self.assertIn(record, rpm_spec)
                self.assertIn(record, macos_installer)
                self.assertIn(f"/opt/nvbroadcast/{record}", build_workflow)

    def test_advertised_shell_entrypoints_are_executable(self):
        for relative in ("build-packages.sh", "install.sh", "install_macos.sh"):
            self.assertNotEqual(
                (REPO_ROOT / relative).stat().st_mode & stat.S_IXUSR,
                0,
                relative,
            )

    def test_native_package_upgrader_is_attested_with_exact_packages(self):
        build_script = (REPO_ROOT / "build-packages.sh").read_text()
        workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()
        renderer = (
            REPO_ROOT / "scripts" / "render_native_upgrade_helper.py"
        ).read_text()
        template = (
            REPO_ROOT / "scripts" / "native_package_upgrade.sh.in"
        ).read_text()

        self.assertIn("build_upgrade_helper()", build_script)
        self.assertIn("render_native_upgrade_helper.py", build_script)
        self.assertGreaterEqual(
            workflow.count("artifacts/linux-signed-packages/nvbroadcast-native-upgrade"),
            3,
        )
        self.assertIn("dist/nvbroadcast-native-upgrade", workflow)
        self.assertIn("O_NOFOLLOW", renderer)
        self.assertIn("@DEB_SHA256@", template)
        self.assertIn("@RPM_SHA256@", template)
        self.assertIn("dpkg-deb --field", template)
        self.assertIn("rpm -qp --qf", template)

    def test_native_package_final_removal_cleans_generated_payloads(self):
        deb_postinst = (REPO_ROOT / "packaging" / "debian" / "postinst").read_text()
        deb_postrm = (REPO_ROOT / "packaging" / "debian" / "postrm").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        rpm_postun = rpm_spec.split("%postun", 1)[1].split("%files", 1)[0]

        self.assertIn('"$INSTALL_DIR/build"', deb_postinst)
        self.assertIn('"$INSTALL_DIR/src/nvbroadcast.egg-info"', deb_postinst)
        self.assertEqual(deb_postrm.count("rm -rf -- /opt/nvbroadcast"), 2)
        self.assertIn('if [ "$1" -eq 0 ]', rpm_postun)
        self.assertIn("rm -rf -- /opt/nvbroadcast", rpm_postun)
        self.assertIn("/opt/nvbroadcast/build", rpm_spec)
        self.assertIn("/opt/nvbroadcast/src/nvbroadcast.egg-info", rpm_spec)

    def test_snap_review_dispatch_cannot_publish_or_attach_a_release(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        attach_job = workflow.split("  attach-release:", 1)[1]

        self.assertIn(
            "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')",
            attach_job,
        )
        self.assertIn(
            "github.event_name == 'workflow_dispatch' && inputs.publish == true",
            attach_job,
        )
        self.assertNotIn("draft: ${{", attach_job)
        self.assertIn("draft: true", attach_job)

    def test_rpm_changelog_weekdays_match_dates(self):
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        for line in rpm_spec.splitlines():
            match = re.match(r"\* (\w{3}) (\w{3} \d{2} \d{4})", line)
            if not match:
                continue
            stated_weekday, date_text = match.groups()
            actual_weekday = datetime.strptime(date_text, "%b %d %Y").strftime("%a")
            self.assertEqual(stated_weekday, actual_weekday, line)

    def test_runtime_model_downloads_are_verified_and_user_writable(self):
        helper = (REPO_ROOT / "src" / "nvbroadcast" / "core" / "model_download.py").read_text()
        self.assertIn("SNAP_USER_COMMON", helper)
        self.assertIn("XDG_CACHE_HOME", helper)
        self.assertIn("Library\" / \"Caches", helper)
        self.assertIn("NamedTemporaryFile", helper)
        self.assertIn("SHA-256 mismatch", helper)

        for relative in (
            "src/nvbroadcast/audio/deepfilter.py",
            "src/nvbroadcast/video/autoframe.py",
            "src/nvbroadcast/video/effects.py",
            "src/nvbroadcast/video/face_landmarks.py",
        ):
            module = (REPO_ROOT / relative).read_text()
            self.assertIn("download_verified_model", module, relative)
            self.assertNotIn("urlretrieve", module, relative)

    def test_release_workflow_actions_are_commit_pinned(self):
        for relative in (
            ".github/workflows/build-packages.yml",
            ".github/workflows/pr-checks.yml",
            ".github/workflows/snap-promote.yml",
            ".github/workflows/snap.yml",
        ):
            workflow = (REPO_ROOT / relative).read_text()
            refs = re.findall(r"uses:\s+[^@\s]+@([^\s]+)", workflow)
            self.assertTrue(refs, relative)
            for ref in refs:
                self.assertRegex(ref, r"^[0-9a-f]{40}$", f"{relative}: {ref}")

    def test_release_builders_issue_pinned_provenance_attestations(self):
        build_workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()
        snap_workflow = (
            REPO_ROOT / ".github" / "workflows" / "snap.yml"
        ).read_text()
        attest_action = (
            "actions/attest@508db95dd578ae2727ebd6217d5ba78e4fbda05d"
        )

        attestation_job = build_workflow.split("  attest-release:", 1)[1].split(
            "  release:", 1
        )[0]
        snap_builder = snap_workflow.split("  build-snap:", 1)[1].split(
            "  attest-snap-checksums:", 1
        )[0]
        snap_checksums = snap_workflow.split(
            "  attest-snap-checksums:", 1
        )[1].split("  attach-release:", 1)[0]

        for builder in (attestation_job, snap_builder):
            self.assertIn("attestations: write", builder)
            self.assertIn("contents: read", builder)
            self.assertIn("id-token: write", builder)
            self.assertNotIn("contents: write", builder)
            self.assertIn(attest_action, builder)

        self.assertIn(
            "needs: [build-linux, build-macos, test-macos, test-macos-runtime, test-linux, test-python, sign-linux, sign-macos]",
            attestation_job,
        )
        self.assertIn("artifacts/linux-signed-packages/deb/*.deb", attestation_job)
        self.assertIn("artifacts/linux-signed-packages/rpm/*.rpm", attestation_job)
        self.assertIn("artifacts/macos-signed-packages/*.pkg", attestation_job)
        self.assertIn("artifacts/SHA256SUMS.packages", attestation_job)
        self.assertIn("steps.snapcraft.outputs.snap", snap_builder)
        self.assertEqual(build_workflow.count(attest_action), 1)
        self.assertEqual(snap_workflow.count(attest_action), 2)
        self.assertIn("subject-path: SHA256SUMS.snap", snap_checksums)
        self.assertIn("attestations: write", snap_checksums)
        self.assertIn("contents: read", snap_checksums)
        self.assertIn("id-token: write", snap_checksums)
        self.assertNotIn("contents: write", snap_checksums)

    def test_release_workflows_publish_deterministic_checksum_manifests(self):
        build_workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()
        snap_workflow = (
            REPO_ROOT / ".github" / "workflows" / "snap.yml"
        ).read_text()
        readme = (REPO_ROOT / "README.md").read_text()
        verification = (
            REPO_ROOT / "docs" / "RELEASE_VERIFICATION.md"
        ).read_text()

        for workflow in (build_workflow, snap_workflow):
            self.assertIn("scripts/generate_release_checksums.py", workflow)

        native_attestation = build_workflow.split("  attest-release:", 1)[1].split(
            "  release:", 1
        )[0]
        native_release = build_workflow.split("  release:", 1)[1]
        self.assertIn("--output artifacts/SHA256SUMS.packages", native_attestation)
        self.assertIn("name: release-metadata", native_attestation)
        self.assertIn(
            "artifacts/release-metadata/SHA256SUMS.packages",
            native_release,
        )
        self.assertIn("needs: attest-release", native_release)

        snap_checksums = snap_workflow.split(
            "  attest-snap-checksums:", 1
        )[1].split("  attach-release:", 1)[0]
        snap_release = snap_workflow.split("  attach-release:", 1)[1]
        self.assertIn("--output SHA256SUMS.snap", snap_checksums)
        self.assertIn('"${SNAP_FILES[@]}"', snap_checksums)
        self.assertIn("ARCH_FILES=(artifacts/snap-package-", snap_checksums)
        self.assertIn("name: snap-release-checksums", snap_checksums)
        self.assertIn("needs: attest-snap-checksums", snap_release)
        self.assertIn("release-assets/SHA256SUMS.snap", snap_release)
        self.assertIn("Release asset staging directory must be empty", snap_release)
        self.assertIn("Duplicate Snap release asset name", snap_release)
        self.assertIn("Snap artifact differs from its attested checksum manifest", snap_release)
        self.assertIn("GH_TOKEN: ${{ github.token }}", snap_release)
        self.assertLess(
            snap_release.index("- name: Refuse stale Snap assets"),
            snap_release.index("- name: Attach snaps to GitHub Release"),
        )
        snap_attachment = snap_release.split(
            "- name: Attach snaps to GitHub Release", 1
        )[1]
        self.assertIn("files: release-assets/*", snap_attachment)

        self.assertIn("docs/RELEASE_VERIFICATION.md", readme)
        self.assertIn("gh attestation verify", verification)
        self.assertIn("--signer-workflow", verification)
        self.assertIn('--source-ref "refs/tags/$TAG"', verification)
        self.assertIn('--source-digest "$SOURCE_COMMIT"', verification)
        self.assertIn("--deny-self-hosted-runners", verification)
        self.assertIn("not yet hermetic or independently reproducible", verification)

    def test_snap_store_actions_are_pinned_to_the_release_tag(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        build_job = workflow.split("  build-snap:", 1)[1].split(
            "  attest-snap-checksums:", 1
        )[0]
        attach_job = workflow.split("  attach-release:", 1)[1]
        release_target = build_job.split(
            "- name: Resolve release target", 1
        )[1].split("- name: Build snap", 1)[0]

        self.assertIn("ref: ${{ github.ref }}", build_job)
        self.assertIn("steps.store-target.outputs.action != ''", release_target)
        self.assertIn('RELEASE_TAG=""', release_target)
        self.assertIn('if [ -n "$DISPATCH_RELEASE_TAG" ]', release_target)
        self.assertIn('[[ "$GITHUB_REF" == refs/tags/v* ]]', release_target)
        self.assertIn(
            "release_tag is required for a Store action unless workflow_dispatch runs from the release tag",
            release_target,
        )
        self.assertIn('EXPECTED_REF="refs/tags/$RELEASE_TAG"', build_job)
        self.assertIn('if [ "$GITHUB_REF" != "$EXPECTED_REF" ]', build_job)
        self.assertIn("Snap Store actions must run from $EXPECTED_REF", build_job)
        self.assertIn('TAG_COMMIT="$(git rev-parse "$RELEASE_TAG^{commit}")"', build_job)
        self.assertIn('CHECKED_OUT_COMMIT="$(git rev-parse "HEAD^{commit}")"', build_job)
        self.assertIn('"$CHECKED_OUT_COMMIT" != "$GITHUB_SHA"', build_job)
        self.assertLess(
            build_job.index("- name: Resolve release target"),
            build_job.index("- name: Build snap"),
        )
        self.assertIn("- name: Checkout release source", attach_job)
        self.assertIn("Release attachment must run from $EXPECTED_REF", attach_job)
        self.assertIn("ref: ${{ github.sha }}", attach_job)

    def test_pull_request_checks_are_read_only_and_hardware_independent(self):
        workflow = (
            REPO_ROOT / ".github" / "workflows" / "pr-checks.yml"
        ).read_text()

        self.assertIn("pull_request:", workflow)
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn("persist-credentials: false", workflow)
        self.assertIn("pip_audit . --skip-editable", workflow)
        self.assertIn("bandit -q -r src -ll", workflow)
        self.assertIn("--ignore=tests/test_integration.py", workflow)
        self.assertIn("scripts/release_smoke.py", workflow)
        self.assertIn('- "3.11"', workflow)
        self.assertIn('- "3.14"', workflow)
        self.assertNotIn("secrets.", workflow)

    def test_snap_build_does_not_receive_release_write_permission(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        build_job = workflow.split("  build-snap:", 1)[1].split(
            "  attest-snap-checksums:", 1
        )[0]
        attach_job = workflow.split("  attach-release:", 1)[1]

        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertNotIn("action-gh-release", build_job)
        self.assertIn("snapcraft upload-metadata", build_job)
        self.assertIn("matrix.arch == 'arm64'", build_job)
        self.assertIn("inputs.candidate", build_job)
        self.assertIn("inputs.review", build_job)
        self.assertIn("steps.store-target.outputs.action == 'upload'", build_job)
        self.assertIn('snapcraft upload "${{ steps.snapcraft.outputs.snap }}"', build_job)
        self.assertIn("release: ${{ steps.store-target.outputs.channel }}", build_job)
        self.assertIn("steps.store-target.outputs.channel == 'stable'", build_job)
        self.assertIn("secrets.SNAP_TOKEN", build_job)
        self.assertIn("secrets.SNAP_CANDIDATE_TOKEN", build_job)
        review_step = build_job.split(
            "- name: Upload to Snap Store for review", 1
        )[1].split("- name: Publish to Snap Store", 1)[0]
        publish_step = build_job.split(
            "- name: Publish to Snap Store", 1
        )[1].split("- name: Update Snap Store metadata", 1)[0]
        self.assertIn("secrets.SNAP_CANDIDATE_TOKEN", review_step)
        self.assertNotIn("secrets.SNAP_TOKEN", review_step)
        self.assertIn("timeout-minutes: 60", review_step)
        self.assertIn("timeout-minutes: 60", publish_step)
        self.assertIn("permissions:\n      contents: write", attach_job)
        self.assertIn("action-gh-release", attach_job)
        self.assertNotIn("inputs.candidate", attach_job)
        self.assertNotIn("inputs.review", attach_job)

    def test_snap_tag_build_does_not_auto_publish_to_store(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        website = (REPO_ROOT / "docs" / "index.html").read_text()
        store_target = workflow.split("- name: Resolve Snap Store target", 1)[1].split(
            "- name: Resolve release target", 1
        )[0]

        self.assertIn('if [ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ]', store_target)
        self.assertNotIn("refs/tags", store_target)
        self.assertIn("startsWith(github.ref, 'refs/tags/v')", workflow)
        self.assertNotIn("published from Git tags", website)
        self.assertNotIn("Tag pushes publish", website)
        self.assertIn("released separately after artifact inspection", website)

    def test_release_workflows_reject_version_mismatched_tags(self):
        build_workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        snap_workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()

        self.assertIn("Tag $GITHUB_REF_NAME does not match package version", build_workflow)
        self.assertIn("Release tag $RELEASE_TAG does not match Snap version", snap_workflow)

    def test_tag_artifacts_remain_draft_until_inspected(self):
        build_workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        snap_workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        package_release = build_workflow.split("- name: Create GitHub Release", 1)[1]
        snap_release = snap_workflow.split("- name: Attach snaps to GitHub Release", 1)[1]

        self.assertIn("draft: true", package_release)
        self.assertIn("draft: true", snap_release)
        self.assertNotIn("draft: ${{", snap_release)

    def test_release_workflow_requires_rpm_and_installs_linux_dependencies(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        rpm_step = workflow.split("- name: Build .rpm package", 1)[1].split(
            "- name: Upload Linux artifacts", 1
        )[0]
        linux_test_job = workflow.split("  test-linux:", 1)[1].split(
            "  test-python:", 1
        )[0]

        self.assertNotIn("continue-on-error", rpm_step)
        self.assertIn('python -m pip install ".[dev,cpu]"', workflow)
        self.assertIn("python -m pip check", workflow)
        self.assertIn('"pip-audit>=2.9" "bandit>=1.8"', linux_test_job)
        self.assertIn(
            "python -m pip_audit . --skip-editable --progress-spinner off",
            linux_test_job,
        )
        self.assertNotIn("python -m pip_audit --skip-editable", linux_test_job)
        self.assertIn("python -m bandit -q -r src -ll", linux_test_job)
        self.assertIn("Install Linux desktop test dependencies", linux_test_job)
        self.assertIn("gir1.2-gstreamer-1.0", linux_test_job)
        self.assertIn(
            "/usr/bin/python3 -m venv --system-site-packages .venv",
            linux_test_job,
        )

    def test_release_gates_run_video_regressions(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        release_smoke = (REPO_ROOT / "scripts" / "release_smoke.py").read_text()

        self.assertIn("tests/test_tensorrt_rvm.py", workflow)
        for module in (
            "tests.test_tensorrt_rvm",
            "tests.test_gpu_frame_path",
            "tests.test_video_pipeline",
            "tests.test_blur_controls",
            "tests.test_app_gpu_frame_policy",
            "tests.test_app_vcam_policy",
            "tests.test_vcam_monitor",
            "tests.test_macos_camera",
        ):
            self.assertIn(f'"{module}"', release_smoke)

    def test_release_workflow_requires_every_built_package(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        release_job = workflow.split("  release:", 1)[1]

        self.assertIn("artifacts/linux-signed-packages/deb/*.deb", release_job)
        self.assertIn("artifacts/linux-signed-packages/rpm/*.rpm", release_job)
        self.assertIn("artifacts/macos-signed-packages/*.pkg", release_job)
        self.assertNotIn("artifacts/macos-signed-packages/pkg/*.pkg", release_job)
        self.assertIn("fail_on_unmatched_files: true", release_job)

    def test_macos_ci_installs_the_actual_project_dependency_set(self):
        workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()
        macos_job = workflow.split("  test-macos:", 1)[1].split(
            "  test-linux:", 1
        )[0]

        self.assertIn('python3 -m pip install ".[dev,cpu]"', macos_job)
        self.assertIn("python3 -m pip check", macos_job)
        self.assertIn("python3 -m pip_audit --skip-editable", macos_job)
        self.assertNotIn("--dry-run", macos_job)
        self.assertIn("macos-15", macos_job)
        self.assertNotIn("macos-15-intel", macos_job)
        for version in ("'3.11'", "'3.12'", "'3.13'"):
            self.assertIn(version, macos_job)

        build_job = workflow.split("  build-macos:", 1)[1].split(
            "  test-macos:", 1
        )[0]
        self.assertNotIn("NVBroadcastExtension.systemextension/**", build_job)
        self.assertIn('hostArchitectures="arm64"', build_job)

    def test_readme_documents_cuda_extra_for_source_gpu_installs(self):
        readme = (REPO_ROOT / "README.md").read_text()
        manual = readme.split("<summary>Click to expand manual install steps</summary>", 1)[1]
        manual = manual.split("</details>", 1)[0]
        blocks = manual.split("```")[1::2]
        cpu = next(block for block in blocks if 'pip install -e ".[cpu]"' in block)
        cuda = next(block for block in blocks if "--variant cuda --editable" in block)
        self.assertNotEqual(cpu, cuda)
        self.assertIn(
            "python scripts/install_runtime_variant.py --project . "
            "--variant cuda --editable --source-venv .venv", cuda,
        )
        self.assertNotIn('pip install -e ".[cuda]"', manual)
        self.assertIn('./install.sh --runtime cuda', readme)
        self.assertIn("Never overlay `.[cuda]`", readme)
        self.assertIn(
            'pip install "cupy-cuda12x>=14.1.1,<15" '
            "nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12",
            readme,
        )
        self.assertIn("CUDAExecutionProvider", readme)

    def test_cuda_extra_contains_onnxruntime_gpu_provider(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        readme = (REPO_ROOT / "README.md").read_text()
        self.assertIn("cuda = [", pyproject)
        base_dependencies = pyproject.split("dependencies = [", 1)[1].split(
            "[project.urls]", 1
        )[0]
        self.assertNotIn("onnxruntime", base_dependencies)
        self.assertIn("cpu = [", pyproject)
        self.assertIn('"cupy-cuda12x>=14.1.1,<15"', pyproject)
        self.assertIn('"cupy-cuda12x>=14.1.1,<15"', snapcraft)
        self.assertIn('export CUDA_PATH="$CUDA_RUNTIME"', snapcraft)
        self.assertIn('"onnxruntime-gpu==1.24.4"', pyproject)
        self.assertIn('"nvidia-nvimgcodec-cu12"', pyproject)
        self.assertIn('"nvidia-nvjpeg-cu12"', pyproject)
        self.assertIn(
            '"onnxruntime>=1.24.4,<1.25; sys_platform != \'darwin\'"',
            pyproject,
        )
        self.assertNotIn('"pycuda>=2024.1"', pyproject)
        self.assertNotIn('"nvidia-cusparse-cu12"', pyproject)
        self.assertNotIn('"nvidia-cusolver-cu12"', pyproject)
        self.assertNotIn("nvidia-nvimgcodec-cu12", snapcraft)
        self.assertNotIn("nvidia-nvjpeg-cu12", snapcraft)
        self.assertIn("intentionally uses GStreamer's CPU MJPEG decoder", readme)

    def test_linux_package_postinstalls_choose_one_runtime_before_resolution(self):
        deb_postinst = (REPO_ROOT / "packaging" / "debian" / "postinst").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        rpm_postinst = rpm_spec.split("%post", 1)[1].split("%preun", 1)[0]
        for postinst in (deb_postinst, rpm_postinst):
            self.assertIn("setup_linux_native_runtime.py", postinst)
        setup = (REPO_ROOT / "scripts" / "setup_linux_native_runtime.py").read_text()
        self.assertIn("install_runtime_variant.py", setup)
        self.assertIn('"--meeting-backends", "faster"', setup)
        self.assertIn("recreating clean CPU environment", setup)
        self.assertNotIn("openai-whisper", setup)
        self.assertIn("pkill -f", rpm_spec.split("%pre", 1)[1].split("%post", 1)[0])
        self.assertNotIn('pkill -f "nvbroadcast"', rpm_spec)

    @staticmethod
    def _run_native_postinstall(
        postinstall, *, gpu, cuda_status, cpu_status, shell="/bin/sh",
        fail_stage="", fail_once=False, previous="none", post_argument="configure",
        module_directories=("modprobe.d", "modules-load.d"),
    ):
        with tempfile.TemporaryDirectory(prefix="nvb-native-postinstall-") as tmp:
            root = Path(tmp)
            commands = root / "commands"
            commands.mkdir()
            calls = root / "calls"
            calls.touch()
            for name in module_directories:
                (root / name).mkdir()
            application = root / "application"
            scripts = application / "scripts"
            scripts.mkdir(parents=True)
            shutil.copyfile(REPO_ROOT / "scripts/setup_linux_native_runtime.py",
                            scripts / "setup_linux_native_runtime.py")
            active = application / ".venv"
            pending = application / ".native-runtime-pending"
            if previous == "installed":
                active.mkdir()
                (active / "old-runtime").write_text("retained")
            elif previous == "interrupted-copy":
                active.mkdir()
                (active / "old-runtime").write_text("retained")
                copying = pending / "copying"
                copying.mkdir(parents=True)
                (copying / "partial-runtime").touch()
            elif previous.startswith("interrupted-"):
                pending.mkdir()
                (pending / "building").touch()
                active.mkdir()
                (active / "partial-runtime").touch()
                if previous == "interrupted-upgrade":
                    (pending / "previous").mkdir()
                    (pending / "previous" / "old-runtime").write_text("retained")
            for name in ("mkdir", "cp", "grep"):
                (commands / name).symlink_to(shutil.which(name))
            stage_check = (
                'record_stage() {\n'
                '  [ -n "$NVB_TEST_FAIL_STAGE" ] || return 0\n'
                '  printf "%s\\n" "$1" >> "$NVB_TEST_CALLS"\n'
                '  if [ "$1" = "$NVB_TEST_FAIL_STAGE" ] && {\n'
                '    [ "$NVB_TEST_FAIL_ONCE" != 1 ] || [ ! -f "$NVB_TEST_FAILED" ];\n'
                '  }; then\n'
                '    : > "$NVB_TEST_FAILED"\n'
                '    return 42\n'
                '  fi\n'
                '}\n'
            )
            stubs = {
                "rm": f'exec {shlex.quote(shutil.which("rm"))} "$@"\n',
                "uname": "printf '%s\\n' x86_64\n",
                "modprobe": 'printf "%s\\n" integration >> "$NVB_TEST_CALLS"\n',
                "python3": (
                    'case "$1" in\n'
                    '  */setup_linux_native_runtime.py) exec "$NVB_TEST_PYTHON_INTERPRETER" "$@" ;;\n'
                    'esac\n'
                    # A failed venv command can leave usable files behind.
                    'mkdir -p "$3/bin"\n'
                    'cp "$NVB_TEST_PIP" "$3/bin/pip"\n'
                    'cp "$NVB_TEST_PYTHON" "$3/bin/python"\n'
                    'record_stage venv || exit $?\n'
                ),
                "pip": (
                    'case "$*" in\n'
                    '  *pip-26.2.2-py3-none-any.whl#sha256=*) record_stage trust-bootstrap || exit $? ;;\n'
                    '  *) record_stage bootstrap || exit $? ;;\n'
                    'esac\nexit 0\n'
                ),
                "python": (
                    'while [ "$1" != "--variant" ]; do shift; done\n'
                    'printf "%s\\n" "$2" >> "$NVB_TEST_CALLS"\n'
                    'case "$2" in\n'
                    '  cuda) exit "$NVB_TEST_CUDA_STATUS" ;;\n'
                    '  cpu) exit "$NVB_TEST_CPU_STATUS" ;;\n'
                    "esac\n"
                ),
            }
            if gpu:
                stubs["nvidia-smi"] = "exit 0\n"
            for name, body in stubs.items():
                stub = commands / name
                stub.write_text("#!/bin/sh\n" + stage_check + body)
                stub.chmod(0o755)
            script = postinstall.replace(
                "/opt/nvbroadcast", shlex.quote(str(root / "application"))
            ).replace("/etc/modprobe.d", shlex.quote(str(root / "modprobe.d")))
            script = script.replace(
                "/etc/modules-load.d", shlex.quote(str(root / "modules-load.d"))
            ).replace("/usr/share/", str(root / "share") + "/")
            assert "/opt/nvbroadcast" not in script
            assert "/etc/" not in script
            assert "/usr/share/" not in script
            environment = dict(
                os.environ,
                PATH=str(commands),
                NVB_TEST_CALLS=str(calls),
                NVB_TEST_PIP=str(commands / "pip"),
                NVB_TEST_PYTHON=str(commands / "python"),
                NVB_TEST_CUDA_STATUS=str(cuda_status),
                NVB_TEST_CPU_STATUS=str(cpu_status),
                NVB_TEST_PYTHON_INTERPRETER=sys.executable,
                NVB_TEST_FAIL_STAGE=fail_stage,
                NVB_TEST_FAIL_ONCE="1" if fail_once else "0",
                NVB_TEST_FAILED=str(root / "failed"),
            )
            result = subprocess.run(
                [shell, "-c", script, "nvbroadcast-postinstall", post_argument],
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result, calls.read_text().splitlines(), {
                "active": active.exists(),
                "old": (active / "old-runtime").is_file(),
                "partial": (active / "partial-runtime").is_file(),
                "installed": (active / "bin" / "python").is_file(),
                "pending": pending.exists(),
                "discarded": (application / ".native-runtime-discarded").exists(),
            }

    def test_rpm_postinstall_propagates_failed_cpu_fallback(self):
        spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        postinstall = spec.split("\n%post\n", 1)[1].split("\n%preun\n", 1)[0]
        cases = (
            (True, 1, 1, 1, ["cuda", "cpu"]),
            (True, 1, 0, 0, ["cuda", "cpu", "integration"]),
            (True, 0, 1, 0, ["cuda", "integration"]),
            (False, 0, 1, 1, ["cpu"]),
            (False, 0, 0, 0, ["cpu", "integration"]),
        )
        for gpu, cuda_status, cpu_status, expected_status, expected_calls in cases:
            with self.subTest(gpu=gpu, cuda_status=cuda_status, cpu_status=cpu_status):
                result, calls, _ = self._run_native_postinstall(
                    postinstall, gpu=gpu, cuda_status=cuda_status, cpu_status=cpu_status
                )
                self.assertEqual(result.returncode, expected_status, result.stderr)
                self.assertEqual(calls, expected_calls)
                if gpu and cuda_status and cpu_status:
                    self.assertIn("CPU runtime setup failed", result.stderr)

    def test_native_postinstalls_stop_after_failed_runtime_stage(self):
        deb_postinstall = (REPO_ROOT / "packaging" / "debian" / "postinst").read_text()
        spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        rpm_postinstall = spec.split("\n%post\n", 1)[1].split("\n%preun\n", 1)[0]
        stages = ["venv", "trust-bootstrap", "bootstrap"]
        for package, postinstall, shell in (
            ("DEB", deb_postinstall, "/bin/bash"),
            ("RPM", rpm_postinstall, "/bin/sh"),
        ):
            for index, fail_stage in enumerate(stages):
                failed_attempt = stages[:index + 1]
                for gpu, fail_once in ((False, False), (True, False), (True, True)):
                    with self.subTest(package=package, stage=fail_stage,
                                      gpu=gpu, fail_once=fail_once):
                        result, calls, _ = self._run_native_postinstall(
                            postinstall, gpu=gpu, cuda_status=0, cpu_status=0,
                            shell=shell, fail_stage=fail_stage, fail_once=fail_once,
                        )
                        if fail_once:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            expected = failed_attempt + stages + ["cpu", "integration"]
                        else:
                            self.assertNotEqual(result.returncode, 0, result.stdout)
                            expected = failed_attempt * (2 if gpu else 1)
                        self.assertEqual(calls, expected, result.stderr)

    def test_native_install_failure_restores_only_the_last_working_runtime(self):
        deb = (REPO_ROOT / "packaging/debian/postinst").read_text()
        spec = (REPO_ROOT / "packaging/rpm/nvbroadcast.spec").read_text()
        rpm = spec.split("\n%post\n", 1)[1].split("\n%preun\n", 1)[0]
        for postinstall, shell in ((deb, "/bin/bash"), (rpm, "/bin/sh")):
            for previous, cpu_status, retained in (
                ("none", 1, False),
                ("installed", 1, True),
                ("interrupted-upgrade", 1, True),
                ("interrupted-copy", 1, True),
                ("interrupted-fresh", 1, False),
                ("installed", 0, False),
            ):
                with self.subTest(shell=shell, previous=previous, cpu_status=cpu_status):
                    result, calls, layout = self._run_native_postinstall(
                        postinstall, gpu=True, cuda_status=1, cpu_status=cpu_status,
                        shell=shell, previous=previous,
                    )
                    self.assertEqual(result.returncode, cpu_status, result.stderr)
                    self.assertEqual(calls, ["cuda", "cpu"] + (["integration"] if not cpu_status else []))
                    self.assertEqual(layout, {
                        "active": retained or not cpu_status,
                        "old": retained,
                        "partial": False,
                        "installed": not cpu_status,
                        "pending": False,
                        "discarded": False,
                    })
                    if retained:
                        self.assertIn("Restored the previous Python runtime", result.stdout)

    def test_debian_postinstall_creates_missing_module_config_directories(self):
        postinstall = (REPO_ROOT / "packaging/debian/postinst").read_text()
        for module_directories in (("modprobe.d",), ()):
            with self.subTest(module_directories=module_directories):
                result, calls, layout = self._run_native_postinstall(
                    postinstall, gpu=False, cuda_status=0, cpu_status=0, shell="/bin/bash",
                    module_directories=module_directories,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(calls, ["cpu", "integration"])
                self.assertTrue(layout["installed"])

    def test_debian_abort_calls_preserve_runtime_without_provisioning(self):
        postinstall = (REPO_ROOT / "packaging/debian/postinst").read_text()
        for argument in ("abort-upgrade", "abort-remove", "abort-deconfigure"):
            with self.subTest(argument=argument):
                result, calls, layout = self._run_native_postinstall(
                    postinstall, gpu=True, cuda_status=1, cpu_status=1, shell="/bin/bash",
                    previous="installed", post_argument=argument,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(calls, [])
                self.assertTrue(layout["old"])
                self.assertFalse(layout["pending"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Native package process locking needs Linux")
    def test_native_retry_waits_for_provisioning_child_after_forced_stop(self):
        import fcntl

        helper = REPO_ROOT / "scripts/setup_linux_native_runtime.py"
        with tempfile.TemporaryDirectory(prefix="nvb-native-interruption-") as tmp:
            root = Path(tmp)
            app = root / "app"
            active = app / ".venv"
            active.mkdir(parents=True)
            (active / "old-runtime").write_text("retained")
            commands = root / "commands"
            commands.mkdir()
            (commands / "uname").symlink_to(shutil.which("uname"))
            stub = commands / "python3"
            stub.write_text(
                f"#!{sys.executable}\n"
                "import os, sys, time\n"
                "from pathlib import Path\n"
                "fixture = Path(os.environ['NVB_TEST_FIXTURE'])\n"
                "if os.environ['NVB_TEST_WAIT'] == '1':\n"
                "    (fixture / 'writer-started').touch()\n"
                "    deadline = time.monotonic() + 8\n"
                "    while not (fixture / 'release-writer').exists():\n"
                "        if time.monotonic() >= deadline:\n"
                "            sys.exit(2)\n"
                "        time.sleep(0.02)\n"
                "    runtime = Path(sys.argv[3])\n"
                "    runtime.mkdir(exist_ok=True)\n"
                "    (runtime / 'orphan-write').touch()\n"
                "sys.exit(1)\n"
            )
            stub.chmod(0o755)
            env = dict(os.environ, PATH=str(commands), NVB_TEST_FIXTURE=str(root), NVB_TEST_WAIT="1")
            argv = [sys.executable, str(helper), str(app)]
            first = subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 5
                while not (root / "writer-started").exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue((root / "writer-started").exists())
                first.kill()
                first.wait(timeout=5)
                with (app / ".native-runtime-lock").open("rb") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                (root / "release-writer").touch()
                if first.poll() is None:
                    first.kill()
                    first.wait(timeout=5)
            retry = subprocess.run(
                argv, env=dict(env, NVB_TEST_WAIT="0"), capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(retry.returncode, 1, retry.stderr)
            self.assertEqual((active / "old-runtime").read_text(), "retained")
            self.assertFalse((active / "orphan-write").exists())
            self.assertFalse((app / ".native-runtime-pending").exists())

    def test_virtual_camera_label_is_nvbroadcast_everywhere(self):
        constants = (REPO_ROOT / "src" / "nvbroadcast" / "core" / "constants.py").read_text()
        readme = (REPO_ROOT / "README.md").read_text()
        install_script = (REPO_ROOT / "install.sh").read_text()
        config_template = (REPO_ROOT / "configs" / "v4l2loopback" / "nvbroadcast.conf").read_text()
        build_packages = (REPO_ROOT / "build-packages.sh").read_text()
        setup_script = (REPO_ROOT / "scripts" / "setup_v4l2loopback.sh").read_text()
        deb_postinst = (REPO_ROOT / "packaging" / "debian" / "postinst").read_text()
        deb_rules = (REPO_ROOT / "packaging" / "debian" / "rules").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        macos_constants = (REPO_ROOT / "macos" / "Shared" / "Constants.swift").read_text()

        self.assertIn('VIRTUAL_CAM_LABEL = "NVbroadcast"', constants)
        self.assertIn('MACOS_VIRTUAL_CAM_LABEL = "OBS Virtual Camera"', constants)
        self.assertIn('else MACOS_VIRTUAL_CAM_LABEL', constants)
        self.assertIn('card_label="NVbroadcast"', readme)
        self.assertIn(
            'select **"NVbroadcast"** on Linux or **"OBS Virtual Camera"** on macOS',
            readme,
        )
        self.assertIn('V4L2_LABEL="NVbroadcast"', install_script)
        self.assertIn('card_label=\\"${V4L2_LABEL}\\"', install_script)
        self.assertIn('card_label="${V4L2_LABEL}"', install_script)
        self.assertIn("Description=NVbroadcast Virtual Camera Service", install_script)
        self.assertIn('card_label="NVbroadcast"', config_template)
        self.assertIn("Description=NVbroadcast Virtual Camera Service", build_packages)
        self.assertIn('LABEL="NVbroadcast"', setup_script)
        self.assertIn('card_label="NVbroadcast"', deb_postinst)
        self.assertIn("Description=NVbroadcast Virtual Camera Service", deb_rules)
        self.assertIn('card_label="NVbroadcast"', rpm_spec)
        self.assertIn("Description=NVbroadcast Virtual Camera Service", rpm_spec)
        self.assertIn('static let deviceName = "NVbroadcast"', macos_constants)
        self.assertIn('static let deviceModel = "NVbroadcast"', macos_constants)
        pipeline = (REPO_ROOT / "src" / "nvbroadcast" / "video" / "pipeline.py").read_text()
        self.assertIn("pyvirtualcam.PixelFormat.BGR", pipeline)
        self.assertNotIn("NVBROADCAST_ALLOW_OBS_VCAM_FALLBACK", pipeline)

        generated_content = "\n".join(
            line
            for line in (
                install_script
                + config_template
                + build_packages
                + setup_script
                + deb_postinst
                + deb_rules
                + rpm_spec
                + macos_constants
            ).splitlines()
            if "grep -Eq" not in line
        )
        self.assertNotIn('card_label="NVIDIA Broadcast"', generated_content)
        self.assertNotIn('card_label="NVIDIA Broadcast Virtual Camera"', generated_content)
        self.assertNotIn('card_label="NV Broadcast"', generated_content)
        self.assertNotIn("Description=NVIDIA Broadcast Virtual Camera Service", generated_content)
        self.assertNotIn("Description=NV Broadcast Virtual Camera Service", generated_content)
        self.assertNotIn('deviceName = "NV Broadcast"', generated_content)
        self.assertNotIn('deviceModel = "NV Broadcast Virtual Camera"', generated_content)

    def test_release_copy_preserves_proprietary_mode_names(self):
        readme = (REPO_ROOT / "README.md").read_text()
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        metainfo = (REPO_ROOT / "data" / "com.doczeus.NVBroadcast.metainfo.xml").read_text()
        rpm_spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        website = (REPO_ROOT / "docs" / "index.html").read_text()
        ui_window = (REPO_ROOT / "src" / "nvbroadcast" / "ui" / "window.py").read_text()

        for name in ("DocZeus", "Zeus", "Killer"):
            self.assertIn(name, readme)
            self.assertIn(name, snapcraft)
            self.assertIn(name, metainfo)
            self.assertIn(name, rpm_spec)
            self.assertIn(name, website)
            self.assertIn(name, ui_window)

    def test_rpm_uses_fedora_cairo_package_name(self):
        spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        self.assertIn("Requires:       python3-cairo", spec)
        self.assertNotIn("python3-gobject-cairo", spec)

    def test_native_package_builders_preserve_runtime_installer_mode(self):
        script = (REPO_ROOT / "build-packages.sh").read_text()
        deb_builder = script.split("build_deb() {", 1)[1].split(
            "build_rpm() {", 1
        )[0]
        self.assertIn(
            '"$PKG_DIR/opt/nvbroadcast/scripts/install_runtime_variant.py"',
            deb_builder.split("# Normalize the payload", 1)[1],
        )

        spec = (REPO_ROOT / "packaging" / "rpm" / "nvbroadcast.spec").read_text()
        self.assertIn(
            "chmod 755 "
            "%{buildroot}/opt/nvbroadcast/scripts/install_runtime_variant.py",
            spec,
        )

    def test_macos_pkg_requires_unprivileged_runtime_setup(self):
        script = (REPO_ROOT / "build-packages.sh").read_text()
        pkg_builder = script.split("build_pkg() {", 1)[1]
        self.assertIn("install_runtime_variant.py", script)
        setup = (REPO_ROOT / "scripts" / "setup_macos_runtime.sh").read_text()
        postinstall = pkg_builder.split("<< 'POSTINST'", 1)[1].split("\nPOSTINST", 1)[0]
        self.assertNotIn("-m venv", postinstall)
        self.assertNotIn("pip install", postinstall)
        self.assertNotIn("brew --prefix", postinstall)
        self.assertIn("Runtime setup is still required", postinstall)
        self.assertIn("--variant cpu --meeting-backends faster", setup)
        self.assertIn("(( EUID == 0 ))", setup)
        self.assertIn("macos-runtime-id", setup)
        self.assertIn('"$INSTALL_DIR/scripts/macos-bindings-inputs.json"', setup)
        self.assertIn("install -m 644 packaging/macos-runtime/inputs.json", pkg_builder)
        self.assertNotIn("rm -rf", setup)
        self.assertIn(
            'mkdir -p "$INSTALL_ROOT/opt/nvbroadcast/scripts"', pkg_builder
        )
        self.assertIn(
            "install -m 755 scripts/install_runtime_variant.py", pkg_builder
        )
        self.assertNotIn(
            "install -Dm 755 scripts/install_runtime_variant.py", pkg_builder
        )

        workflow = (
            REPO_ROOT / ".github" / "workflows" / "build-packages.yml"
        ).read_text()
        macos_builder = workflow.split("  build-macos:", 1)[1].split(
            "  test-macos:", 1
        )[0]
        self.assertIn("run: bash build-packages.sh pkg", macos_builder)
        self.assertIn(
            "opt/nvbroadcast/scripts/install_runtime_variant.py", macos_builder
        )
        self.assertIn('test -x "$runtime_installer"', macos_builder)
        self.assertIn('cmp packaging/macos-runtime/inputs.json "$binding_inputs"', macos_builder)
        runtime_test = workflow.split("  test-macos-runtime:", 1)[1].split("  sign-macos:", 1)[0]
        self.assertIn("path.relative_to(prefix)", runtime_test)
        self.assertIn("private_binding_fallback_exercised", runtime_test)
        self.assertIn("('gi', 'gi._gi', 'cairo', 'cairo._cairo')", runtime_test)
        prerequisites = "brew install python@3.13 pygobject3 gtk4 libadwaita gstreamer pkgconf ninja"
        self.assertIn(prerequisites, setup)
        self.assertIn(prerequisites, (REPO_ROOT / "docs/MACOS_SIGNING.md").read_text())
        self.assertIn(prerequisites, (REPO_ROOT / "docs/index.html").read_text())

    def test_macos_private_binding_pins_match_source_and_wheel_identities(self):
        from packaging.utils import (
            canonicalize_name, parse_sdist_filename, parse_wheel_filename,
        )
        from urllib.parse import urlsplit

        inputs = json.loads((REPO_ROOT / "packaging/macos-runtime/inputs.json").read_text())
        self.assertEqual(inputs["schema_version"], 1)
        self.assertEqual(inputs["target"], "macos-arm64-cp313-cpu")
        self.assertEqual({item["name"] for item in inputs["bootstrap"]},
                         {"meson", "meson-python", "pyproject-metadata", "packaging"})
        self.assertEqual({item["name"] for item in inputs["bindings"]}, {"pycairo", "PyGObject"})
        for item in inputs["bootstrap"] + inputs["bindings"]:
            with self.subTest(package=item["name"]):
                url = urlsplit(item["url"])
                self.assertEqual((url.scheme, url.netloc), ("https", "files.pythonhosted.org"))
                filename = url.path.rsplit("/", 1)[-1]
                parsed = (parse_wheel_filename(filename) if filename.endswith(".whl")
                          else parse_sdist_filename(filename))
                self.assertEqual(parsed[0], canonicalize_name(item["name"]))
                self.assertEqual(str(parsed[1]), item["version"])
                self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")

    def test_macos_source_installer_guards_openai_whisper(self):
        script = (REPO_ROOT / "install_macos.sh").read_text()
        self.assertIn("install_runtime_variant.py", script)
        self.assertIn("--variant cpu --meeting-backends faster", script)
        self.assertIn('rm -rf -- "$INSTALL_DIR/venv"', script)
        self.assertIn('pkill -f "^${INSTALL_DIR}/venv/bin/python -m nvbroadcast', script)
        self.assertIn("sys.version_info < (3, 14)", script)
        self.assertIn('-m pip install -q "openai-whisper>=20231117"', script)

    def test_snap_package_bundles_lighter_meeting_runtime(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        build_workflow = (REPO_ROOT / ".github" / "workflows" / "build-packages.yml").read_text()
        self.assertIn("        faster-whisper==1.2.1", snapcraft)
        self.assertIn("- ctranslate2", snapcraft)
        self.assertIn("- httpx", snapcraft)
        self.assertIn("- av", snapcraft)
        self.assertIn("- sympy", snapcraft)
        self.assertNotIn("- openai-whisper", snapcraft)
        self.assertIn("onnxruntime==1.24.4", snapcraft)
        self.assertIn("onnxruntime-gpu==1.24.4", snapcraft)
        python_packages = snapcraft.split("python-packages:", 1)[1].split(
            "stage-packages:", 1
        )[0]
        self.assertNotIn("onnxruntime", python_packages)
        self.assertNotIn("faster-whisper", python_packages)
        self.assertIn("- ctranslate2>=4.0,<5\n", python_packages)
        self.assertIn("- huggingface-hub>=0.21\n", python_packages)
        self.assertIn("- tokenizers>=0.13,<1\n", python_packages)
        self.assertIn("Installing sole amd64 CUDA runtime owner", snapcraft)
        self.assertIn("Installing sole arm64 CPU runtime owner", snapcraft)
        self.assertIn("arm64 Snap build stays portable and CPU-safe", snapcraft)
        cuda_install = snapcraft.split(
            "Installing sole amd64 CUDA runtime owner into Snap", 1
        )[1].split("# nvImageCodec", 1)[0]
        self.assertIn("- protobuf>=6.33.5,<7", snapcraft)
        self.assertNotIn('"protobuf>=6.33.5,<7"', cuda_install)
        self.assertIn("onnxruntime==1.24.4", build_workflow)
        arm64_wheel_check = build_workflow.split(
            "- name: Validate arm64 Python wheel availability", 1
        )[1].split("- name: Install Linux project dependencies", 1)[0]
        self.assertIn("protobuf>=6.33.5,<7", arm64_wheel_check)
        self.assertIn("opencv-contrib-python>=4.8.1.78,<5", arm64_wheel_check)
        for package in (
            "pyrnnoise",
            "av>=16,<17",
            "faster-whisper==1.2.1",
            "ctranslate2",
            "huggingface-hub",
            "httpx",
            "tokenizers",
            "soundfile",
            "tqdm",
        ):
            self.assertIn(package, build_workflow)

    def test_snap_transcriber_uses_private_shared_memory(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        self.assertIn(
            "plugs:\n"
            "  shared-memory:\n"
            "    interface: shared-memory\n"
            "    private: true\n",
            snapcraft,
        )
        app = snapcraft.split("apps:\n", 1)[1].split("\nparts:", 1)[0]
        self.assertIn("      - shared-memory\n", app)

    def test_snap_excludes_runtime_pip_installer(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()

        self.assertNotRegex(snapcraft, r"(?m)^\s+- pip(?:[<>=].*)?$")
        self.assertIn('"$CRAFT_PART_INSTALL/bin/pip"', snapcraft)
        self.assertIn("-name 'pip-*.dist-info'", snapcraft)
        self.assertIn("Verify Snap excludes runtime pip", workflow)
        self.assertIn("must not contain a runtime pip installer", workflow)

    def test_snap_repairs_bootstrap_trust_before_plugin_resolution_and_stops_on_failure(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        prelude = snapcraft.split("    override-build: |\n", 1)[1].split(
            "      # The GNOME build extension", 1
        )[0]
        script = "\n".join(line[6:] for line in prelude.splitlines()) + "\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = root / "commands"
            commands.mkdir()
            driver = root / "python-driver"
            driver.write_text('''#!/bin/sh
case "$*" in
  *"--no-deps"*"pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"*) ;;
  *) exit 91 ;;
esac
printf 'trust-bootstrap\n' >> "$NVB_TEST_CALLS"
test "$NVB_TEST_BOOTSTRAP_EXIT" = 0 || exit "$NVB_TEST_BOOTSTRAP_EXIT"
touch "$NVB_TEST_FIXED_PIP"
''')
            (commands / "python3").write_text('''#!/bin/sh
test "$1" = -m && test "$2" = venv || exit 92
mkdir -p "$3/bin"
cp "$NVB_TEST_PIP_DRIVER" "$3/bin/python3"
chmod +x "$3/bin/python3"
''')
            (commands / "craftctl").write_text('''#!/bin/sh
test -f "$NVB_TEST_FIXED_PIP" || exit 93
test "$PYTHONPATH" = craftctl-only || exit 94
printf 'plugin-resolution\n' >> "$NVB_TEST_CALLS"
''')
            for path in commands.iterdir():
                path.chmod(0o755)
            for exit_code in (0, 37):
                with self.subTest(bootstrap_exit=exit_code):
                    calls, fixed = root / f"calls-{exit_code}", root / f"fixed-{exit_code}"
                    result = subprocess.run(["bash"], input=script, capture_output=True, text=True,
                        env={**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                             "PARTS_PYTHON_INTERPRETER": "python3", "PYTHONPATH": "",
                             "CRAFTCTL_PYTHONPATH": "craftctl-only", "CRAFT_PART_INSTALL": str(root / f"install-{exit_code}"),
                             "NVB_TEST_PIP_DRIVER": str(driver), "NVB_TEST_CALLS": str(calls),
                             "NVB_TEST_FIXED_PIP": str(fixed), "NVB_TEST_BOOTSTRAP_EXIT": str(exit_code)})
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    expected = ["trust-bootstrap", "plugin-resolution"] if exit_code == 0 else ["trust-bootstrap"]
                    self.assertEqual(calls.read_text().splitlines(), expected)

    def test_snap_owner_installs_use_fixed_venv_instead_of_sdk_python(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        installs = snapcraft.split('      SNAP_PYTHON_SITE=', 1)[1].split(
            '      # Optional runtime installation', 1
        )[0]
        script = 'SNAP_PYTHON_SITE=' + "\n".join(
            line[6:] if index else line
            for index, line in enumerate(installs.splitlines())
        ) + "\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = root / "commands"
            commands.mkdir()
            sdk_python = commands / "python3"
            sdk_python.write_text('#!/bin/sh\necho "Unexpected SDK pip" >&2\nexit 95\n')
            sdk_python.chmod(0o755)
            wheel = root / "wheel"
            library = Path("nvidia/cudnn/lib/libcudnn_ops.so.9")
            (wheel / library.parent).mkdir(parents=True)
            (wheel / library).write_bytes(b"\x7fELF")
            info = wheel / "nvidia_cudnn_cu12-9.28.1.4.dist-info"
            info.mkdir()
            (info / "METADATA").write_text("Name: nvidia-cudnn-cu12\nVersion: 9.28.1.4\n")
            (info / "RECORD").write_text(f"{library.as_posix()},,\n{info.name}/RECORD,,\n")
            fixed_python = root / "fixed-python"
            fixed_python.write_text('''#!/bin/sh
set -e
if [ "$1" != -m ] || [ "$2" != pip ]; then
  exec "$NVB_TEST_PYTHON" "$@"
fi
printf '%s\\n' "$*" >> "$NVB_TEST_CALLS"
case "$*" in
  *nvidia-cudnn-cu12*) cp -R "$NVB_TEST_WHEEL/." "$CRAFT_PART_INSTALL/lib/python3/dist-packages/" ;;
esac
''')
            fixed_python.chmod(0o755)
            for arch, owner in (("amd64", "onnxruntime-gpu==1.24.4"),
                                ("arm64", "onnxruntime==1.24.4")):
                with self.subTest(arch=arch):
                    venv = root / f"install-{arch}"
                    (venv / "bin").mkdir(parents=True)
                    (venv / "bin" / "python3").symlink_to(fixed_python)
                    calls = root / f"calls-{arch}"
                    result = subprocess.run(["bash", "-e"], input=script,
                        capture_output=True, text=True,
                        env={**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                             "CRAFT_PART_INSTALL": str(venv), "CRAFT_ARCH_BUILD_FOR": arch,
                             "CRAFT_PART_SRC": str(REPO_ROOT), "NVB_TEST_PYTHON": sys.executable,
                             "NVB_TEST_WHEEL": str(wheel),
                             "NVB_TEST_CALLS": str(calls)})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    operations = calls.read_text().splitlines()
                    self.assertEqual(len(operations), 2)
                    self.assertIn(owner, operations[0])
                    self.assertIn("faster-whisper==1.2.1", operations[1])
                    for operation in operations:
                        self.assertIn("--no-deps", operation)
                        self.assertIn(f"--target {venv}/lib/python3/dist-packages", operation)
                    alias = venv / "lib/python3/dist-packages" / library.with_suffix(".9.28.1")
                    self.assertEqual(alias.is_symlink(), arch == "amd64")
                    if arch == "amd64":
                        self.assertEqual(os.readlink(alias), library.name)

    def test_snap_validates_runtime_dependency_closure(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        cuda_install = snapcraft.split(
            'echo "Installing sole amd64 CUDA runtime owner into Snap..."', 1
        )[1].split("# nvImageCodec", 1)[0]

        self.assertIn("- packaging>=26.0", snapcraft)
        self.assertIn("- setuptools>=84.1.0", snapcraft)
        self.assertIn('      - CRAFTCTL_PYTHONPATH: "$PYTHONPATH"', snapcraft)
        self.assertIn('      - PYTHONPATH: ""', snapcraft)
        self.assertIn(
            'PYTHONPATH="$CRAFTCTL_PYTHONPATH" craftctl default', snapcraft
        )
        self.assertNotIn("PIP_IGNORE_INSTALLED", snapcraft)
        self.assertIn("--no-deps", cuda_install)
        self.assertIn('"cuda-pathfinder>=1.3.4,<2"', cuda_install)
        self.assertNotRegex(
            cuda_install,
            r'(?m)^\s+"?(?:numpy|packaging|protobuf)(?:[<>=][^"]*)?"?\s+\\$',
        )
        self.assertIn("Verify Snap runtime dependency closure", workflow)
        self.assertIn("scripts/validate_snap_runtime.py", workflow)
        self.assertIn('IMPORT_PROBES = ("packaging", "setuptools", "onnxruntime")', (REPO_ROOT / "scripts" / "validate_snap_runtime.py").read_text())

    def test_snap_prioritizes_app_owned_python_packages(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        pythonpath = re.search(
            r"(?m)^\s+PYTHONPATH:\s*(\S+)$",
            snapcraft,
        )

        self.assertIsNotNone(pythonpath)
        self.assertEqual(
            pythonpath.group(1).split(":", 1)[0],
            "$SNAP/lib/python3.12/site-packages",
        )

    def test_snap_relocates_python_venv_for_strict_runtime(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        validator = (
            REPO_ROOT / "scripts" / "validate_snap_runtime.py"
        ).read_text()

        self.assertIn('PYVENV_CFG="$CRAFT_PART_INSTALL/pyvenv.cfg"', snapcraft)
        self.assertIn("'s|^home = .*|home = /usr/bin|'", snapcraft)
        self.assertIn("'/^executable = /d'", snapcraft)
        self.assertIn("'/^command = /d'", snapcraft)
        self.assertIn("python_runtime_problems", validator)
        self.assertIn("pyvenv.cfg contains build-only path", validator)

    def test_snap_uses_gnome_content_runtime_without_shadowing_it(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        validator = (
            REPO_ROOT / "scripts" / "validate_snap_runtime.py"
        ).read_text()

        for package in (
            "python3-gi",
            "gir1.2-gtk-4.0",
            "gir1.2-adw-1",
            "gstreamer1.0-plugins-base",
            "libayatana-appindicator3-1",
        ):
            self.assertNotIn(f"      - {package}\n", snapcraft)
        self.assertIn(
            'PLATFORM_LIB="$SNAP/gnome-platform/usr/lib/$TRIPLET"', snapcraft
        )
        self.assertIn("platform_shadow_problems", validator)
        self.assertIn("--timeout 120", snapcraft)
        self.assertIn("--retries 5", snapcraft)

    def test_snap_primes_only_required_recording_codecs(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        codec_part = snapcraft.split("  recording-codecs:\n", 1)[1].split(
            "\n  # NVIDIA GPU support", 1
        )[0]
        for plugin in (
            "libgstfaad.so",
            "libgstnvcodec.so",
            "libgstopenh264.so",
            "libgstvideoparsersbad.so",
            "libgstvoaacenc.so",
        ):
            self.assertIn(plugin, codec_part)
        self.assertIn("libfaad.so.2*", codec_part)
        self.assertIn("libopenh264.so.*", codec_part)
        self.assertIn("libvo-aacenc.so.0*", codec_part)
        self.assertIn("libfaad2/copyright", codec_part)
        self.assertIn("libopenh264-7/copyright", codec_part)
        self.assertIn("libvo-aacenc0/NOTICE.gz", codec_part)
        self.assertNotIn("libgstx264.so", codec_part)
        self.assertIn(
            'GST_PLUGIN_PATH="$APP_GST_PLUGINS:$PLATFORM_LIB/gstreamer-1.0"',
            snapcraft,
        )
        self.assertIn('"${1:-}" = "--recording-smoke"', snapcraft)
        self.assertIn("Verify confined Snap recording", workflow)
        self.assertIn("sudo snap connect nvbroadcast:camera", workflow)
        self.assertIn("sudo snap connect nvbroadcast:audio-record", workflow)
        self.assertIn("snapctl is-connected camera && snapctl is-connected audio-record", workflow)
        self.assertIn("snap run nvbroadcast --recording-smoke", workflow)

    def test_snap_packages_a_registered_desktop_launcher(self):
        snapcraft = (REPO_ROOT / "snap" / "snapcraft.yaml").read_text()
        validator = (
            REPO_ROOT / "scripts" / "validate_snap_runtime.py"
        ).read_text()

        self.assertIn(
            "desktop: share/applications/com.doczeus.NVBroadcast.desktop",
            snapcraft,
        )
        self.assertIn("desktop_launcher_problems", validator)
        self.assertIn("meta/gui/nvbroadcast.desktop", validator)

    def test_packaged_backgrounds_include_bundled_default(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text()
        self.assertIn("data/backgrounds/studio_bg.png", pyproject)

    def test_python_meeting_support_extra_does_not_resolve_runtime_owner(self):
        metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        installer = (REPO_ROOT / "scripts" / "install_runtime_variant.py").read_text()
        support = metadata["project"]["optional-dependencies"]["meeting-support"]
        self.assertIn("ctranslate2>=4.0,<5", support)
        self.assertIn("huggingface-hub>=0.21", support)
        self.assertIn("tokenizers>=0.13,<1", support)
        self.assertIn("httpx", support)
        self.assertNotIn("faster-whisper", support)
        self.assertFalse(any(item.startswith("openai-whisper") for item in support))
        self.assertIn('extras.append("meeting-support")', installer)
        self.assertIn('extras.append("meeting")', installer)
        self.assertNotIn("MEETING_SUPPORT =", installer)

    def test_meeting_extra_preserves_openai_whisper_compatibility(self):
        metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        readme = (REPO_ROOT / "README.md").read_text()
        extras = metadata["project"]["optional-dependencies"]
        requirement = 'openai-whisper>=20231117; python_version < "3.14"'

        self.assertIn(requirement, extras["meeting"])
        for extra in ("cpu", "cuda"):
            self.assertFalse(
                any(item.startswith("openai-whisper") for item in extras[extra])
            )
        self.assertFalse(
            any(item.startswith("faster-whisper") for item in extras["meeting"])
        )
        self.assertIn("`.[cpu,meeting]`", readme)
        self.assertIn("`--meeting-backends faster` to the manual", readme)
        self.assertIn("adding `.[cuda,meeting]` with plain pip.", readme)
        self.assertIn("./install.sh --runtime cpu --with-meeting", readme)

    def test_macos_source_support_is_distinct_from_pkg_wheel_baseline(self):
        installer = (REPO_ROOT / "install_macos.sh").read_text()
        build_script = (REPO_ROOT / "build-packages.sh").read_text()
        readme = (REPO_ROOT / "README.md").read_text()
        website = (REPO_ROOT / "docs" / "index.html").read_text()

        self.assertIn('"$MACOS_VER" -lt 15', installer)
        self.assertIn("macOS 15 (Sequoia) or newer", installer)
        self.assertIn('[[ "$MACOS_ARCH" != "arm64" ]]', installer)
        self.assertIn("supports Apple Silicon Macs only", installer)
        self.assertIn("for minor in 13 12 11; do", installer)
        self.assertIn("{(3, 11): 18, (3, 12): 16, (3, 13): 18}.get(sys.version_info[:2])", installer)
        self.assertIn("import cairo", installer)
        self.assertIn("import gi", installer)
        setup = (REPO_ROOT / "scripts" / "setup_macos_runtime.sh").read_text()
        self.assertIn("for minor in 13 12 11; do", setup)
        self.assertIn("{(3, 11): 18, (3, 12): 16, (3, 13): 18}.get(sys.version_info[:2])", setup)
        self.assertIn("import gi", setup)
        self.assertIn('hostArchitectures="arm64"', build_script)
        self.assertIn('<os-version min="13.0"/>', build_script)
        self.assertIn("Apple Silicon Mac with macOS 15+", readme)
        self.assertIn("Python 3.11-3.13", readme)
        self.assertIn("macOS 15 Sequoia or newer", website)
        self.assertIn("Apple Silicon (M1+) required", website)

    def test_sponsor_walls_keep_action_markers_balanced(self):
        for relative in ("README.md", "SPONSORS.md"):
            content = (REPO_ROOT / relative).read_text()
            self.assertEqual(content.count("<!-- featured -->"), 2, relative)
            self.assertEqual(content.count("<!-- sponsors -->"), 2, relative)
            self.assertIn("https://github.com/Mattsky", content)

    def test_sponsors_workflow_noops_without_token(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "sponsors.yml").read_text()
        self.assertIn("id: sponsor-token", workflow)
        self.assertIn("SPONSORS_TOKEN is not configured yet", workflow)
        self.assertEqual(
            workflow.count("if: steps.sponsor-token.outputs.available == 'true'"),
            5,
        )

    def test_snap_workflow_uses_current_snapcraft_revisions_command(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        self.assertIn('snapcraft revisions "$SNAP_NAME"', workflow)
        self.assertNotIn("snapcraft list-revisions", workflow)

    def test_snap_workflow_supports_manual_release_recovery(self):
        workflow = (REPO_ROOT / ".github" / "workflows" / "snap.yml").read_text()
        self.assertIn("publish:", workflow)
        self.assertIn("candidate:", workflow)
        self.assertIn("review:", workflow)
        self.assertIn("release_tag:", workflow)
        self.assertIn("id: store-target", workflow)
        self.assertIn("id: release-target", workflow)
        self.assertIn('CHANNEL="candidate"', workflow)
        self.assertIn('ACTION="upload"', workflow)
        self.assertIn("publish, candidate, and review are mutually exclusive", workflow)
        self.assertIn(
            "release_tag is required for a Store action unless workflow_dispatch runs from the release tag",
            workflow,
        )
        self.assertIn("tag_name: ${{ steps.release-target.outputs.tag }}", workflow)

    def test_snap_promotion_preflight_precedes_both_store_credentials(self):
        workflow = (REPO_ROOT / ".github/workflows/snap-promote.yml").read_text()
        preflight = workflow.split("      - name: Verify promotion release source\n", 1)[1].split(
            "      - name: Install Snapcraft\n", 1
        )[0]
        self.assertNotIn("if:", preflight)
        self.assertNotIn("secrets.", preflight)
        self.assertIn("ref: ${{ github.ref }}", workflow)
        for credential in ("secrets.SNAP_CANDIDATE_TOKEN", "secrets.SNAP_EDGE_TOKEN", "secrets.SNAP_TOKEN"):
            self.assertLess(workflow.index("- name: Verify promotion release source"), workflow.index(credential))
        self.assertIn("git --no-replace-objects rev-parse --verify", preflight)

    def test_snap_promotion_preflight_rejects_wrong_ref_version_and_commit(self):
        workflow = (REPO_ROOT / ".github/workflows/snap-promote.yml").read_text()
        step = workflow.split("      - name: Verify promotion release source\n", 1)[1].split(
            "      - name: Install Snapcraft\n", 1
        )[0]
        body = step.split("        run: |\n", 1)[1]
        script = "\n".join(line[10:] for line in body.splitlines())
        script += "\nprintf 'STORE_ACTION_REACHED\\n'\n"
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            environment = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
            def git(*arguments):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Promotion fixture", "-c", "user.email=fixture@example.invalid",
                     "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", *arguments],
                    cwd=project, env=environment, stderr=subprocess.DEVNULL, text=True,
                ).strip()
            git("init", "--quiet")
            snapcraft = project / "snap/snapcraft.yaml"
            snapcraft.parent.mkdir()
            snapcraft.write_text("name: fixture\nversion: '7.8.9'\n")
            git("add", "snap/snapcraft.yaml")
            git("commit", "--quiet", "-m", "Release fixture")
            release = git("rev-parse", "HEAD")
            git("tag", "v7.8.9")
            git("commit", "--quiet", "--allow-empty", "-m", "Other commit")
            other = git("rev-parse", "HEAD")
            cases = (
                ("valid", "tag", "refs/tags/v7.8.9", release, release, "7.8.9", True),
                ("branch", "branch", "refs/heads/main", release, release, "7.8.9", False),
                ("wrong tag", "tag", "refs/tags/v7.8.8", release, release, "7.8.9", False),
                ("wrong version", "tag", "refs/tags/v7.8.9", release, release, "7.8.10", False),
                ("wrong workflow commit", "tag", "refs/tags/v7.8.9", other, release, "7.8.9", False),
                ("wrong checkout", "tag", "refs/tags/v7.8.9", other, other, "7.8.9", False),
            )
            for operation in ("candidate", "edge", "stable"):
                for name, ref_type, ref, workflow_sha, checkout, version, allowed in cases:
                    with self.subTest(operation=operation, case=name):
                        git("checkout", "--quiet", "--detach", checkout)
                        snapcraft.write_text(f"name: fixture\nversion: '{version}'\n")
                        result = subprocess.run(
                            ["bash", "-c", script], cwd=project,
                            env=dict(environment, GITHUB_REF_TYPE=ref_type, GITHUB_REF=ref,
                                     GITHUB_SHA=workflow_sha, INPUT_OPERATION=operation),
                            capture_output=True, text=True, timeout=10,
                        )
                        self.assertEqual(result.returncode == 0, allowed, result.stderr)
                        self.assertEqual("STORE_ACTION_REACHED" in result.stdout, allowed, result.stdout)
                        snapcraft.write_text("name: fixture\nversion: '7.8.9'\n")

    def test_snap_promotion_workflow_validates_exact_revisions_and_rolls_back(self):
        workflow = (
            REPO_ROOT / ".github" / "workflows" / "snap-promote.yml"
        ).read_text()

        self.assertIn("workflow_dispatch:", workflow)
        self.assertNotIn("\n  push:", workflow)
        permissions = workflow.split("permissions:", 1)[1].split("concurrency:", 1)[0]
        self.assertIn("attestations: read", permissions)
        self.assertIn("contents: read", permissions)
        self.assertIn("group: snap-store-promotion", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn("amd64_revision:", workflow)
        self.assertIn("arm64_revision:", workflow)
        self.assertIn("          - edge", workflow)
        self.assertIn("validate_revision amd64", workflow)
        self.assertIn("validate_revision arm64", workflow)
        self.assertIn("rollback_candidate", workflow)
        self.assertIn('snapcraft release "$SNAP_NAME" "$ARM64_REVISION" candidate', workflow)
        self.assertIn('snapcraft release "$SNAP_NAME" "$AMD64_REVISION" candidate', workflow)
        self.assertIn("secrets.SNAP_CANDIDATE_TOKEN", workflow)
        self.assertIn("secrets.SNAP_TOKEN", workflow)
        self.assertNotIn('snapcraft promote ', workflow)
        self.assertIn('snapcraft release "$SNAP_NAME" "$CANDIDATE_ARM64" "$TARGET_CHANNEL"', workflow)
        self.assertIn('snapcraft release "$SNAP_NAME" "$CANDIDATE_AMD64" "$TARGET_CHANNEL"', workflow)
        self.assertIn("inputs.operation == 'edge' || inputs.operation == 'stable'", workflow)
        self.assertIn(
            "(inputs.operation == 'edge' && vars.SNAP_EDGE_PROMOTION_ENABLED == 'true' && secrets.SNAP_EDGE_TOKEN) || "
            "(inputs.operation == 'stable' && secrets.SNAP_TOKEN) || '' }}",
            workflow,
        )
        self.assertNotIn(
            "secrets.SNAP_EDGE_TOKEN || secrets.SNAP_TOKEN",
            workflow,
        )
        self.assertIn("A channel-scoped Snap Store credential is required", workflow)
        self.assertIn("Edge promotion is disabled", workflow)
        self.assertIn("Candidate changed during verification", workflow)
        self.assertIn('current_revision "$AMD64_TABLE" "$TARGET_CHANNEL"', workflow)
        self.assertIn('current_revision "$ARM64_TABLE" "$TARGET_CHANNEL"', workflow)
        self.assertIn("channel verification does not match", workflow)
        self.assertIn('snap download "$SNAP_NAME"', workflow)
        self.assertIn("download_and_verify_candidate amd64", workflow)
        self.assertIn("download_and_verify_candidate arm64", workflow)
        self.assertIn("gh attestation verify", workflow)
        self.assertIn("--signer-workflow", workflow)
        self.assertIn('--source-ref "refs/tags/$RELEASE_TAG"', workflow)
        self.assertIn('--source-digest "$RELEASE_COMMIT"', workflow)
        self.assertIn("--deny-self-hosted-runners", workflow)
        verification_function = workflow.split(
            "download_and_verify_candidate()", 1
        )[1].split("download_and_verify_candidate amd64", 1)[0]
        self.assertIn('if ! snap download "$SNAP_NAME"', verification_function)
        self.assertIn("if ! gh attestation verify", verification_function)
        self.assertIn("Attestation verification failed", verification_function)
        self.assertLess(
            workflow.index("gh attestation verify"),
            workflow.index('snapcraft release "$SNAP_NAME" "$CANDIDATE_ARM64" "$TARGET_CHANNEL"'),
        )
        self.assertIn(
            'snapcraft upload-metadata "$CANDIDATE_ARM64_SNAP" --force',
            workflow,
        )
        self.assertIn('if [ "$TARGET_CHANNEL" = "stable" ]; then', workflow)
        self.assertNotIn('if [ -n "${{ inputs.', workflow)

    def test_about_window_separates_authorship_sponsors_and_contributors(self):
        window = (REPO_ROOT / "src" / "nvbroadcast" / "ui" / "window.py").read_text()
        self.assertIn('developers=["Code by doczeus https://github.com/Hkshoonya"]', window)
        self.assertIn('add_credit_section("Project Sponsors", _APP_SPONSORS)', window)
        self.assertIn("Mattsky — GitHub Sponsor https://github.com/Mattsky", window)
        self.assertIn("from nvbroadcast.contributors import app_credit_sections", window)
        self.assertIn("maintainers, *contributions = app_credit_sections()", window)
        self.assertIn("about.add_credit_section(title, credits)", window)
        self.assertLess(
            window.index("about.add_credit_section(*maintainers)"),
            window.index('add_credit_section("Project Sponsors", _APP_SPONSORS)'),
        )
        self.assertLess(
            window.index('add_credit_section("Project Sponsors", _APP_SPONSORS)'),
            window.index("for title, credits in contributions:"),
        )
        self.assertNotIn("_APP_CONTRIBUTORS", window)
        self.assertNotIn('add_credit_section("Backers & Supporters"', window)


if __name__ == "__main__":
    unittest.main()
