import base64
import csv
import hashlib
import os
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest import mock

from scripts import install_runtime_variant as installer


class CudnnVersionedSonameTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.site = root / "runtime" / "site-packages"
        self.lib_dir = self.site / "nvidia" / "cudnn" / "lib"
        self.lib_dir.mkdir(parents=True)
        self.library_names = (
            "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_engines_precompiled.so.9",
        )
        for name in self.library_names:
            (self.lib_dir / name).write_bytes(b"\x7fELF")
        self.system_site = root / "system-site-packages"
        self.system_site.mkdir()
        self.record = self.make_record(self.site)

    def make_record(self, site, *, name="nvidia-cudnn-cu12", version="9.28.1.4",
                    libraries=None):
        dist_info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
        record = dist_info / "RECORD"
        with record.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            for name in self.library_names if libraries is None else libraries:
                library = Path("nvidia/cudnn/lib") / name
                file = site / library
                if not file.exists():
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(b"\x7fELF")
                content = file.read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
                writer.writerow([library.as_posix(), f"sha256={digest}", len(content)])
            writer.writerow([f"{dist_info.name}/METADATA", "", ""])
            writer.writerow([f"{dist_info.name}/RECORD", "", ""])
        return record

    def distribution(self, site):
        return next(metadata.distributions(name=installer.CUDNN_DISTRIBUTION, path=[str(site)]))

    def link(self):
        return installer.link_cudnn_versioned_sonames(self.distribution(self.site), self.site)

    def test_links_full_version_names_to_wheel_files_and_owns_them_for_upgrade(self):
        created = self.link()
        self.assertEqual(
            sorted(path.name for path in created),
            [
                "libcudnn.so.9.28.1",
                "libcudnn_engines_precompiled.so.9.28.1",
                "libcudnn_ops.so.9.28.1",
            ],
        )
        installed = {file.as_posix() for file in self.distribution(self.site).files}
        for path in created:
            self.assertEqual(os.readlink(path), path.name.removesuffix(".28.1"))
            self.assertIn(path.relative_to(self.site).as_posix(), installed)

    def test_is_idempotent_and_keeps_existing_files(self):
        existing = self.lib_dir / "libcudnn_ops.so.9.28.1"
        existing.write_bytes(b"wheel-provided")
        self.link()
        record = self.record.read_bytes()
        self.assertEqual(self.link(), [])
        self.assertEqual(self.record.read_bytes(), record)
        installed = {file.as_posix() for file in self.distribution(self.site).files}
        self.assertNotIn(existing.relative_to(self.site).as_posix(), installed)
        self.assertFalse(existing.is_symlink())
        self.assertEqual(existing.read_bytes(), b"wheel-provided")

    def test_inherited_cudnn_is_installed_privately_at_exact_selected_version(self):
        inherited_record = self.make_record(self.system_site)
        inherited_before = inherited_record.read_bytes()
        with mock.patch.object(installer.sys, "prefix", str(self.site.parent)), \
             mock.patch.object(installer.sysconfig, "get_path", return_value=str(self.site)), \
             mock.patch.object(metadata, "distribution", side_effect=(
                 self.distribution(self.system_site), self.distribution(self.site),
             )), mock.patch.object(installer, "run_pip") as pip:
            installer.prepare_cudnn_wheel()
        pip.assert_called_once_with(
            "install", "--force-reinstall", "--no-deps", "--only-binary=:all:",
            "nvidia-cudnn-cu12==9.28.1.4",
        )
        self.assertTrue((self.lib_dir / "libcudnn_ops.so.9.28.1").is_symlink())
        self.assertEqual(inherited_record.read_bytes(), inherited_before)

    def test_overlapping_wheel_ownership_stops_before_alias_writes(self):
        self.make_record(self.site, name="nvidia-cudnn-cu13", version="9.26.0.51")
        original_record = self.record.read_bytes()
        with mock.patch.object(installer.sys, "prefix", str(self.site.parent)), \
             mock.patch.object(installer.sysconfig, "get_path", return_value=str(self.site)), \
             mock.patch.object(metadata, "distribution", return_value=self.distribution(self.site)):
            with self.assertRaisesRegex(RuntimeError, "nvidia-cudnn-cu13.*same cuDNN libraries"):
                installer.prepare_cudnn_wheel()

        self.assertEqual(self.record.read_bytes(), original_record)
        self.assertEqual(sorted(path.name for path in self.lib_dir.iterdir()), sorted(self.library_names))

    def test_inherited_wheel_conflict_stops_before_private_pip_install(self):
        self.make_record(self.system_site)
        self.make_record(self.site, name="nvidia-cudnn-cu13", version="9.26.0.51")
        with mock.patch.object(installer.sys, "prefix", str(self.site.parent)), \
             mock.patch.object(installer.sysconfig, "get_path", return_value=str(self.site)), \
             mock.patch.object(metadata, "distribution", return_value=self.distribution(self.system_site)), \
             mock.patch.object(installer, "run_pip") as pip:
            with self.assertRaisesRegex(RuntimeError, "nvidia-cudnn-cu13.*same cuDNN libraries"):
                installer.prepare_cudnn_wheel()
        pip.assert_not_called()

    def test_altered_or_missing_library_stops_before_alias_writes(self):
        library = self.lib_dir / "libcudnn.so.9"
        original_record = self.record.read_bytes()
        for change in ("overwritten", "missing", "symlink"):
            with self.subTest(change=change):
                library.unlink(missing_ok=True)
                if change == "overwritten":
                    library.write_bytes(b"\x7fBAD")  # Same size as the original.
                elif change == "symlink":
                    library.symlink_to(self.lib_dir / "libcudnn_ops.so.9")
                with mock.patch.object(installer.sys, "prefix", str(self.site.parent)), \
                     mock.patch.object(installer.sysconfig, "get_path", return_value=str(self.site)), \
                     mock.patch.object(metadata, "distribution", return_value=self.distribution(self.site)):
                    with self.assertRaisesRegex(RuntimeError, "libcudnn.so.9.*wheel RECORD"):
                        installer.prepare_cudnn_wheel()
                self.assertEqual(self.record.read_bytes(), original_record)
                self.assertFalse((self.lib_dir / "libcudnn.so.9.28.1").exists())

    def test_unrelated_wheels_do_not_prevent_local_aliases(self):
        self.make_record(self.system_site, name="nvidia-cudnn-cu13", version="9.26.0.51")
        self.make_record(self.site, name="nvidia-cudnn-cu11", version="8.9.7.29",
                         libraries=("libcudnn.so.8",))
        with mock.patch.object(installer.sys, "prefix", str(self.site.parent)), \
             mock.patch.object(installer.sysconfig, "get_path", return_value=str(self.site)), \
             mock.patch.object(metadata, "distribution", return_value=self.distribution(self.site)):
            installer.prepare_cudnn_wheel()

        self.assertTrue((self.lib_dir / "libcudnn.so.9.28.1").is_symlink())

    def test_cuda_install_prepares_cudnn_before_probe(self):
        source = Path(installer.__file__).read_text()
        install_body = source[source.index("def install("):source.index("def main(")]
        self.assertLess(
            install_body.index("prepare_cudnn_wheel()"),
            install_body.index('"-m", "nvbroadcast.runtime"'),
        )


if __name__ == "__main__":
    unittest.main()
