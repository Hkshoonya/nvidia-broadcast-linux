"""cuDNN versioned sub-library lookups must stay inside the wheel runtime."""

import io
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from nvbroadcast.core import platform

_STEMS = ("libcudnn", "libcudnn_graph", "libcudnn_ops", "libcudnn_engines_precompiled")


class _AliasFixture:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.wheel = root / "wheel"
        self.wheel.mkdir()
        for stem in _STEMS:
            (self.wheel / f"{stem}.so.9").write_bytes(b"")
        # A read-only wheel directory is the case the aliases must survive.
        self.wheel.chmod(stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(self.wheel.chmod, stat.S_IRWXU)
        self.cache = root / "cache"

    def _load(self, version=(9, 28, 1), cdll=None, alias_root=None):
        cdll = cdll or mock.Mock()
        with mock.patch.object(platform.ctypes, "CDLL", cdll), \
             mock.patch.object(platform, "_cudnn_wheel_version", return_value=version), \
             mock.patch.object(platform, "foreign_cudnn_libraries", return_value=[]), \
             mock.patch.dict(platform._CUDNN_ALIAS_DIRS, clear=True):
            alias_dir = platform.load_cudnn_through_aliases(
                self.wheel, alias_root or self.cache)
        return alias_dir, cdll


class CudnnAliasDirectoryTests(_AliasFixture, unittest.TestCase):
    def test_aliases_live_outside_the_read_only_wheel(self):
        alias_dir, cdll = self._load()
        self.assertEqual(alias_dir.parent, self.cache)
        for stem in _STEMS:
            target = (self.wheel / f"{stem}.so.9").resolve()
            for suffix in ("9", "9.28", "9.28.1"):
                alias = alias_dir / f"{stem}.so.{suffix}"
                self.assertTrue(alias.is_symlink(), alias)
                self.assertEqual(alias.resolve(), target)
        self.assertEqual(sorted(p.name for p in self.wheel.iterdir()),
                         sorted(f"{stem}.so.9" for stem in _STEMS))

    def test_libcudnn_is_loaded_through_the_alias_directory(self):
        # cuDNN searches its $ORIGIN, which is the directory it was opened from.
        alias_dir, cdll = self._load()
        cdll.assert_called_once_with(str(alias_dir / "libcudnn.so.9"),
                                     mode=platform.ctypes.RTLD_GLOBAL)

    def test_versioned_aliases_exist_before_libcudnn_is_loaded(self):
        # libcudnn.so.9 opens libcudnn_graph.so.<version> during its own load.
        seen = []
        cdll = mock.Mock(side_effect=lambda path, mode: seen.append(
            Path(path).with_name("libcudnn_graph.so.9.28.1").is_symlink()))
        self._load(cdll=cdll)
        self.assertEqual(seen, [True])

    def test_repeat_loads_reuse_the_directory(self):
        first, _ = self._load()
        second, _ = self._load()
        self.assertEqual(first, second)

    def test_repeat_preloads_in_one_process_load_once(self):
        cdll = mock.Mock()
        with mock.patch.object(platform.ctypes, "CDLL", cdll), \
             mock.patch.object(platform, "_cudnn_wheel_version", return_value=(9, 28, 1)), \
             mock.patch.object(platform, "foreign_cudnn_libraries", return_value=[]), \
             mock.patch.dict(platform._CUDNN_ALIAS_DIRS, clear=True):
            first = platform.load_cudnn_through_aliases(self.wheel, self.cache / "a")
            second = platform.load_cudnn_through_aliases(self.wheel, self.cache / "b")
        self.assertEqual(first, second)
        cdll.assert_called_once()

    def test_stale_alias_is_replaced(self):
        first, _ = self._load()
        stale = first / "libcudnn_ops.so.9.28.1"
        stale.unlink()
        stale.symlink_to("/usr/lib/libcudnn_ops.so.9.28.1")
        self._load()
        self.assertEqual(stale.resolve(), (self.wheel / "libcudnn_ops.so.9").resolve())

    def test_unwritable_cache_falls_back_to_a_private_temp_directory(self):
        blocked = self.cache / "blocked"
        blocked.parent.mkdir()
        blocked.write_bytes(b"not a directory")
        alias_dir, _ = self._load(alias_root=blocked)
        self.addCleanup(shutil.rmtree, alias_dir, True)
        self.assertTrue(alias_dir.name.startswith("nvbroadcast-cudnn-"))
        self.assertTrue((alias_dir / "libcudnn_graph.so.9.28.1").is_symlink())

    def test_other_major_versions_get_no_versioned_aliases(self):
        alias_dir, _ = self._load(version=(8, 9, 7))
        self.assertEqual(sorted(p.name for p in alias_dir.iterdir()),
                         sorted(f"{stem}.so.9" for stem in _STEMS))

    def test_unknown_version_still_loads_through_the_alias_directory(self):
        alias_dir, cdll = self._load(version=None)
        cdll.assert_called_once()
        self.assertTrue((alias_dir / "libcudnn_graph.so.9").is_symlink())

    def test_wheel_version_comes_from_the_owning_distribution(self):
        def dist(name, version, root):
            return SimpleNamespace(metadata={"Name": name}, version=version,
                                   locate_file=lambda rel: Path(root) / rel)
        lib = self.wheel.resolve()
        dists = [dist("nvidia-cublas-cu12", "12.9.1.4", "/x"),
                 dist("nvidia-cudnn-cu12", "9.29.0.40", "/elsewhere"),
                 dist("nvidia-cudnn-cu12", "9.28.1.4", "/site")]
        with mock.patch.object(platform.importlib.metadata, "distributions", return_value=dists):
            self.assertEqual(platform._cudnn_wheel_version(Path("/site/nvidia/cudnn/lib")), (9, 28, 1))
            self.assertIsNone(platform._cudnn_wheel_version(lib))

    def test_missing_or_unloadable_cudnn_is_a_no_op(self):
        self.wheel.chmod(stat.S_IRWXU)
        (self.wheel / "libcudnn.so.9").unlink()
        self.assertIsNone(self._load()[0])
        (self.wheel / "libcudnn.so.9").write_bytes(b"")
        alias_dir, _ = self._load(cdll=mock.Mock(side_effect=OSError("bad ELF")))
        self.assertIsNone(alias_dir)


class AliasCacheSymlinkTests(_AliasFixture, unittest.TestCase):
    """A configured cache path that resolves elsewhere is checked where it lands."""

    def test_symlinked_private_cache_loads_through_the_real_path(self):
        real = self.cache.parent / "real-cache"
        real.mkdir(mode=0o700)
        self.cache.symlink_to(real, target_is_directory=True)
        alias_dir, cdll = self._load()
        self.assertEqual(alias_dir.parent, real.resolve())
        self.assertEqual(stat.S_IMODE(alias_dir.stat().st_mode), 0o700)
        loaded = Path(cdll.call_args.args[0])
        self.assertEqual(loaded, alias_dir / "libcudnn.so.9")
        self.assertEqual(Path(os.path.realpath(loaded.parent)), alias_dir)
        self.assertFalse(any(p.is_symlink() for p in loaded.parent.parents))

    def test_cache_resolving_into_a_shared_directory_is_not_used(self):
        shared = self.cache.parent / "shared"
        shared.mkdir()
        shared.chmod(0o777)  # writable by others, not sticky
        self.addCleanup(shared.chmod, 0o700)
        self.cache.symlink_to(shared, target_is_directory=True)
        alias_dir, cdll = self._load()
        self.addCleanup(shutil.rmtree, alias_dir, True)
        self.assertTrue(alias_dir.name.startswith("nvbroadcast-cudnn-"))
        self.assertEqual(list(shared.iterdir()), [])
        cdll.assert_called_once_with(str(alias_dir / "libcudnn.so.9"),
                                     mode=platform.ctypes.RTLD_GLOBAL)

    def test_group_writable_alias_directory_is_not_used(self):
        key_dir, _ = self._load()
        key_dir.chmod(0o770)
        with mock.patch.dict(platform._CUDNN_ALIAS_DIRS, clear=True):
            alias_dir, _ = self._load()
        self.addCleanup(shutil.rmtree, alias_dir, True)
        self.assertNotEqual(alias_dir, key_dir)
        self.assertTrue(alias_dir.name.startswith("nvbroadcast-cudnn-"))

    def test_directory_owned_by_another_user_is_not_private(self):
        private = self.cache.parent / "mine"
        private.mkdir(mode=0o700)
        self.assertEqual(platform._private_directory(private), private.resolve())
        with mock.patch.object(platform.os, "geteuid", return_value=os.geteuid() + 1):
            self.assertIsNone(platform._private_directory(private))

    def test_sticky_shared_parent_is_allowed(self):
        sticky = self.cache.parent / "tmp"
        sticky.mkdir()
        sticky.chmod(0o1777)
        self.addCleanup(sticky.chmod, 0o700)
        mine = sticky / "mine"
        mine.mkdir(mode=0o700)
        self.assertEqual(platform._private_directory(mine), mine.resolve())


class WheelUpgradeTests(_AliasFixture, unittest.TestCase):
    """An in-place wheel upgrade must not keep the previous version's names."""

    def test_upgrade_removes_links_for_the_previous_version(self):
        old, _ = self._load(version=(9, 28, 1))
        self.assertTrue((old / "libcudnn_graph.so.9.28.1").is_symlink())
        new, cdll = self._load(version=(9, 29, 0))
        self.assertEqual(new, old)
        names = sorted(p.name for p in new.iterdir())
        self.assertFalse([n for n in names if ".so.9.28" in n], names)
        for stem in _STEMS:
            for suffix in ("9", "9.29", "9.29.0"):
                self.assertTrue((new / f"{stem}.so.{suffix}").is_symlink())
        self.assertEqual(len(names), 3 * len(_STEMS))

    def test_removed_sub_library_loses_its_aliases(self):
        self._load(version=(9, 28, 1))
        self.wheel.chmod(stat.S_IRWXU)
        (self.wheel / "libcudnn_ops.so.9").unlink()
        alias_dir, _ = self._load(version=(9, 28, 1))
        self.assertFalse([p for p in alias_dir.iterdir() if "libcudnn_ops" in p.name])

    def test_unknown_version_after_upgrade_keeps_only_major_names(self):
        self._load(version=(9, 28, 1))
        alias_dir, _ = self._load(version=None)
        self.assertEqual(sorted(p.name for p in alias_dir.iterdir()),
                         sorted(f"{stem}.so.9" for stem in _STEMS))


class PreloadUsesAliasDirectoryTests(unittest.TestCase):
    def test_cudnn_libraries_are_preloaded_from_the_alias_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_dirs = {}
            for pkg, names in (("nvidia.cublas", ["libcublas.so.12"]),
                               ("nvidia.cudnn", ["libcudnn.so.9", "libcudnn_ops.so.9"])):
                lib = root / pkg / "lib"
                lib.mkdir(parents=True)
                for name in names:
                    (lib / name).write_bytes(b"")
                pkg_dirs[pkg] = SimpleNamespace(
                    submodule_search_locations=[str(lib.parent)])
            alias_dir = root / "alias"
            alias_dir.mkdir()
            for name in ("libcudnn.so.9", "libcudnn_ops.so.9"):
                (alias_dir / name).symlink_to(root / "nvidia.cudnn" / "lib" / name)

            with mock.patch.object(platform, "IS_LINUX", True), \
                 mock.patch("importlib.util.find_spec", side_effect=pkg_dirs.get), \
                 mock.patch.object(platform, "load_cudnn_through_aliases",
                                   return_value=alias_dir) as aliases, \
                 mock.patch.object(platform, "_load_in_dependency_order") as load, \
                 mock.patch.dict(os.environ, {"CUDA_PATH": "/x"}):
                platform.preload_nvidia_runtime_libs()

        aliases.assert_called_once_with(root / "nvidia.cudnn" / "lib")
        self.assertEqual(load.call_args.args[0], [
            root / "nvidia.cublas" / "lib" / "libcublas.so.12",
            alias_dir / "libcudnn.so.9",
            alias_dir / "libcudnn_ops.so.9",
        ])


class ForeignCudnnDetectionTests(unittest.TestCase):
    def _maps(self, *paths):
        lines = "".join(
            f"7f00-7f01 r-xp 00000000 00:1f 42   {path}\n" for path in paths)
        return mock.patch("builtins.open", return_value=io.StringIO(lines))

    def test_reports_cudnn_files_outside_the_primary_directory(self):
        with self._maps("/w/lib/libcudnn.so.9", "/w/lib/libcudnn_ops.so.9",
                        "/usr/lib/libcudnn_graph.so.9.28.1", "/usr/lib/libc.so.6"):
            self.assertEqual(platform.foreign_cudnn_libraries(),
                             ["/usr/lib/libcudnn_graph.so.9.28.1"])

    def test_single_build_is_clean(self):
        with self._maps("/w/lib/libcudnn.so.9", "/w/lib/libcudnn_graph.so.9"):
            self.assertEqual(platform.foreign_cudnn_libraries(), [])


if __name__ == "__main__":
    unittest.main()
