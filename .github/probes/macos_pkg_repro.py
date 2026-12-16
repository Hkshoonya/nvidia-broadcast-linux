#!/usr/bin/env python3
"""Compare two unsigned Apple-tool packages after normalizing staged mtimes."""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from xml.etree import ElementTree as ET
import zlib


SOURCE = "d253e3751f57871e9eea70876cde0289f05ddd86"
COMPONENT = "nvbroadcast-component.pkg/"
MEMBERS = ("Distribution", COMPONENT + "PackageInfo", COMPONENT + "Bom",
           COMPONENT + "Payload", COMPONENT + "Scripts")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def pkgbuild_wrapper(args):
    tmp = Path(os.environ["TMPDIR"]).resolve()
    epoch = int(os.environ["NVB_PKG_PROBE_EPOCH"])
    summary = {}
    for option in ("--root", "--scripts"):
        assert args.count(option) == 1
        tree = Path(args[args.index(option) + 1]).resolve()
        assert tree.is_relative_to(tmp) and tree.is_dir()
        entries = [tree, *tree.rglob("*")]
        for path in reversed(entries):
            assert not path.is_symlink() and (path.is_dir() or path.is_file()), path
            os.utime(path, (epoch, epoch), follow_symlinks=False)
        assert all(path.stat().st_mtime_ns == epoch * 10**9 for path in entries)
        summary[option] = {"entries": len(entries), "all_mtimes": epoch}
    Path(os.environ["NVB_PKG_PROBE_STAGED_REPORT"]).write_text(json.dumps(summary))
    os.execv("/usr/bin/pkgbuild", ["pkgbuild", *args])


def build(work, wrapper, epoch):
    work.mkdir()
    tmp = work / "tmp"
    tmp.mkdir()
    env = os.environ.copy()
    env.pop("SOURCE_DATE_EPOCH", None)
    env.pop("PACKAGE_REV", None)
    env.update(TMPDIR=str(tmp), PATH=f"{wrapper.parent}:{env['PATH']}",
               NVB_PKG_PROBE_EPOCH=str(epoch), NVB_PKG_PROBE_STAGED_REPORT=str(work / "staged.json"))
    archive = subprocess.check_output(["git", "archive", SOURCE])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(work, filter="data")
    subprocess.run(["bash", "build-packages.sh", "pkg"], cwd=work, env=env, check=True)
    [pkg] = (work / "dist/pkg").glob("*.pkg")
    return pkg.read_bytes(), json.loads((work / "staged.json").read_text())


def xar(pkg):
    magic, header, version, length, size, checksum = struct.unpack_from(">4sHHQQI", pkg)
    assert (magic, header, version, checksum) == (b"xar!", 28, 1, 1)
    assert 0 < size < 128 * 1024 and 0 < length <= len(pkg) - header
    toc_bytes = pkg[header:header + length]
    raw_xml = zlib.decompress(toc_bytes)
    assert len(raw_xml) == size and b"<!DOCTYPE" not in raw_xml
    toc = ET.fromstring(raw_xml).find("toc")
    assert toc is not None and toc.find("signature") is None and toc.find("x-signature") is None
    heap = pkg[header + length:]
    toc_checksum = toc.find("checksum")
    assert toc_checksum is not None and toc_checksum.get("style") == "sha1"
    checksum_offset = int(toc_checksum.findtext("offset"))
    assert heap[checksum_offset:checksum_offset + 20] == hashlib.sha1(toc_bytes).digest()
    content, entries = {}, {}

    def walk(nodes, prefix=""):
        for item in nodes:
            name = prefix + item.findtext("name")
            if item.findtext("type") == "directory":
                walk(item.findall("file"), name + "/")
                continue
            assert item.findtext("type") == "file" and name not in content
            memo = item.find("data")
            offset, span = int(memo.findtext("offset")), int(memo.findtext("length"))
            assert 0 <= offset <= len(heap) and 0 <= span <= len(heap) - offset
            stored = heap[offset:offset + span]
            assert hashlib.sha1(stored).hexdigest() == memo.findtext("archived-checksum")
            style = memo.find("encoding").get("style")
            assert style in {"application/octet-stream", "application/x-gzip"}
            member = zlib.decompress(stored) if style == "application/x-gzip" else stored
            assert len(member) == int(memo.findtext("size"))
            assert hashlib.sha1(member).hexdigest() == memo.findtext("extracted-checksum")
            content[name] = member
            entries[name] = {
                "xar_encoding": style, "xar_archived_sha256": sha(stored),
                "member_sha256": sha(member), "member_size": len(member),
                "attributes": {tag: item.findtext(tag) for tag in
                               ("mtime", "ctime", "atime", "inode", "deviceno", "ea/time")},
            }

    walk(toc.findall("file"))
    assert set(content) == set(MEMBERS), set(content)
    return content, {"sha256": sha(pkg), "xar_toc_sha256": sha(raw_xml),
                     "xar_creation_time": toc.findtext("creation-time"), "members": entries}


def cpio(member):
    assert member[:3] == b"\x1f\x8b\x08"
    raw = gzip.decompress(member)
    normalized = bytearray(raw)
    offset, mtimes = 0, []
    while offset < len(raw):
        assert raw[offset:offset + 6] == b"070707"
        mtime = int(raw[offset + 48:offset + 59], 8)
        namesize = int(raw[offset + 59:offset + 65], 8)
        size = int(raw[offset + 65:offset + 76], 8)
        start = offset + 76
        end = start + namesize
        assert namesize >= 1 and end + size <= len(raw) and raw[end-1] == 0
        normalized[offset + 48:offset + 59] = b"0" * 11
        if raw[start:end-1] == b"TRAILER!!!":
            assert mtimes
            return {"entries": len(mtimes), "recorded_mtimes": sorted(set(mtimes)),
                    "gzip_header_mtime": struct.unpack_from("<I", member, 4)[0],
                    "raw_sha256": sha(raw), "mtime_normalized_raw_sha256": sha(normalized)}
        mtimes.append(mtime)
        offset = end + size
    raise ValueError("CPIO trailer not found")


def bom(data):
    magic, _, _, index_offset, _, vars_offset, _ = struct.unpack_from(">8s6I", data)
    assert magic == b"BOMStore"
    normalized, mtimes = bytearray(data), []
    nblocks = struct.unpack_from(">I", data, index_offset)[0]
    locations = [struct.unpack_from(">2I", data, index_offset + 4 + i * 8) for i in range(nblocks)]

    def block(i):
        start, length = locations[i]
        assert start + length <= len(data)
        return data[start:start + length]

    variables, pos = {}, vars_offset + 4
    for _ in range(struct.unpack_from(">I", data, vars_offset)[0]):
        index, span = struct.unpack_from(">IB", data, pos)
        pos += 5
        variables[data[pos:pos + span]] = index
        pos += span
    tag, _, child, _, path_count = struct.unpack_from(">4s4I", block(variables[b"Paths"]))
    assert tag == b"tree"
    visited = set()

    def leaf(i):
        assert i not in visited
        visited.add(i)
        node = block(i)
        is_leaf, count, _, _ = struct.unpack_from(">2H2I", node)
        assert 12 + count * 8 <= len(node)
        for k in range(count):
            first, _ = struct.unpack_from(">2I", node, 12 + k * 8)
            if is_leaf:
                _, record = struct.unpack(">2I", block(first))
                start, length = locations[record]
                assert length >= 31
                when = struct.unpack_from(">I", data, start + 14)[0]
                mtimes.append(when)
                normalized[start + 14:start + 18] = bytes(4)
            else:
                leaf(first)

    leaf(child)
    assert len(mtimes) == path_count
    return {"entries": path_count, "recorded_mtimes": sorted(set(mtimes)),
            "sha256": sha(data), "mtime_normalized_sha256": sha(normalized)}


def main():
    if Path(sys.argv[0]).name == "pkgbuild":
        pkgbuild_wrapper(sys.argv[1:])
        raise AssertionError("pkgbuild exec returned")
    assert output("git", "rev-parse", "HEAD^") == SOURCE
    assert output("/usr/bin/uname", "-m") == "arm64"
    epoch = int(output("git", "show", "-s", "--format=%ct", SOURCE))
    temp = Path(os.environ["RUNNER_TEMP"])
    report = {
        "source": SOURCE, "normalized_staged_epoch": epoch,
        "source_date_epoch_env_passed_to_pkgbuild": False,
        "runner_image": os.getenv("ImageVersion"),
        "macos": output("/usr/bin/sw_vers", "-productVersion"),
        "prior_unnormalized_control_runs": [49926379923, 49934677478],
        "builds": [],
    }
    with tempfile.TemporaryDirectory(prefix="nvb-pkg-repro-", dir=temp) as tmp:
        work = Path(tmp)
        wrapper = work / "bin/pkgbuild"
        wrapper.parent.mkdir()
        shutil.copy2(__file__, wrapper)
        wrapper.chmod(0o755)
        for label in ("first", "second"):
            data, staged = build(work / label, wrapper, epoch)
            content, manifest = xar(data)
            manifest["staged"] = staged
            manifest["bom"] = bom(content[COMPONENT + "Bom"])
            manifest["cpio"] = {name: cpio(content[COMPONENT + name]) for name in ("Payload", "Scripts")}
            report["builds"].append(manifest)
            if label == "first":
                time.sleep(2)
    first, second = report["builds"]
    report["comparison"] = {
        "unsigned_pkg_equal": first["sha256"] == second["sha256"],
        "xar_toc_equal": first["xar_toc_sha256"] == second["xar_toc_sha256"],
        "bom_equal": first["bom"]["sha256"] == second["bom"]["sha256"],
        "bom_mtime_normalized_equal": first["bom"]["mtime_normalized_sha256"]
        == second["bom"]["mtime_normalized_sha256"],
        "member_equal": {name: first["members"][name]["member_sha256"]
                         == second["members"][name]["member_sha256"] for name in MEMBERS},
        "raw_cpio_equal": {name: first["cpio"][name]["raw_sha256"]
                           == second["cpio"][name]["raw_sha256"] for name in ("Payload", "Scripts")},
        "mtime_normalized_cpio_equal": {name: first["cpio"][name]["mtime_normalized_raw_sha256"]
                                        == second["cpio"][name]["mtime_normalized_raw_sha256"]
                                        for name in ("Payload", "Scripts")},
    }
    (temp / "nvb-pkg-repro.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
