import os
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest import mock

from scripts import install_runtime_variant as installer


def fake_versions(**versions):
    def version(name):
        try:
            return versions[name]
        except KeyError:
            raise metadata.PackageNotFoundError(name) from None
    return version


class CudnnVersionedSonameTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)
        self.lib_dir = self.site / "nvidia" / "cudnn" / "lib"
        self.lib_dir.mkdir(parents=True)
        for name in ("libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_engines_precompiled.so.9"):
            (self.lib_dir / name).write_bytes(b"\x7fELF")

    def link(self, **versions):
        with mock.patch.object(metadata, "version", fake_versions(**versions)):
            return installer.link_cudnn_versioned_sonames(self.site)

    def test_links_full_version_names_to_wheel_files(self):
        created = self.link(**{"nvidia-cudnn-cu12": "9.28.1.4"})
        self.assertEqual(
            sorted(path.name for path in created),
            [
                "libcudnn.so.9.28.1",
                "libcudnn_engines_precompiled.so.9.28.1",
                "libcudnn_ops.so.9.28.1",
            ],
        )
        for path in created:
            # Relative links keep the runtime generation relocatable.
            self.assertEqual(os.readlink(path), path.name.removesuffix(".28.1"))
            self.assertEqual(path.resolve(), (self.lib_dir / os.readlink(path)).resolve())

    def test_is_idempotent_and_keeps_existing_files(self):
        existing = self.lib_dir / "libcudnn_ops.so.9.28.1"
        existing.write_bytes(b"wheel-provided")
        self.link(**{"nvidia-cudnn-cu12": "9.28.1.4"})
        self.assertEqual(self.link(**{"nvidia-cudnn-cu12": "9.28.1.4"}), [])
        self.assertFalse(existing.is_symlink())
        self.assertEqual(existing.read_bytes(), b"wheel-provided")

    def test_without_cudnn_wheel_does_nothing(self):
        self.assertEqual(self.link(), [])
        self.assertEqual(len(list(self.lib_dir.iterdir())), 3)

    def test_cuda_install_links_cudnn_before_probe(self):
        source = Path(installer.__file__).read_text()
        install_body = source[source.index("def install("):source.index("def main(")]
        self.assertLess(
            install_body.index("link_cudnn_versioned_sonames()"),
            install_body.index('"-m", "nvbroadcast.runtime"'),
        )


if __name__ == "__main__":
    unittest.main()
