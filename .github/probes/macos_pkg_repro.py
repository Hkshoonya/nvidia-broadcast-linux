#!/usr/bin/env python3
"""Measure how Apple package metadata responds to SOURCE_DATE_EPOCH."""

from copy import deepcopy
from difflib import unified_diff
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


SOURCE = "e0a840abba25c8b88ff2b92a7178edc1a49efd61"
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
    summary["source_date_epoch"] = os.getenv("SOURCE_DATE_EPOCH")
    Path(os.environ["NVB_PKG_PROBE_STAGED_REPORT"]).write_text(json.dumps(summary))
    os.execv("/usr/bin/pkgbuild", ["pkgbuild", *args])


def build(work, wrapper, epoch, export_epoch):
    work.mkdir()
    tmp = work / "tmp"
    tmp.mkdir()
    env = os.environ.copy()
    env.pop("SOURCE_DATE_EPOCH", None)
    if export_epoch:
        env["SOURCE_DATE_EPOCH"] = str(epoch)
    env.pop("PACKAGE_REV", None)
    env.update(TMPDIR=str(tmp), PATH=f"{wrapper.parent}:{env['PATH']}",
               NVB_PKG_PROBE_EPOCH=str(epoch), NVB_PKG_PROBE_STAGED_REPORT=str(work / "staged.json"))
    archive = subprocess.check_output(["git", "archive", SOURCE])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(work, filter="data")
    subprocess.run(["bash", "build-packages.sh", "pkg"], cwd=work, env=env, check=True)
    [pkg] = (work / "dist/pkg").glob("*.pkg")
    staged = json.loads((work / "staged.json").read_text())
    assert staged["source_date_epoch"] == (str(epoch) if export_epoch else None)
    return pkg.read_bytes(), staged


def toc_without_build_metadata(toc):
    """Compare TOCs without known host attributes. Keep member data checksums."""
    stable = deepcopy(toc)
    creation_time = stable.find("creation-time")
    if creation_time is not None:
        creation_time.text = ""
    for item in stable.iter("file"):
        for tag in ("mtime", "ctime", "atime", "inode", "deviceno"):
            field = item.find(tag)
            if field is not None:
                field.text = ""
    return ET.canonicalize(ET.tostring(stable, encoding="unicode")).encode()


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
    stable_toc = toc_without_build_metadata(toc)
    return content, {"sha256": sha(pkg), "xar_toc_sha256": sha(raw_xml),
                     "xar_stable_toc_sha256": sha(stable_toc),
                     "xar_creation_time": toc.findtext("creation-time"), "members": entries}, stable_toc


def canonical_unsigned_product(pkg, epoch):
    """Normalize build-specific TOC fields in a validated unsigned test PKG."""
    original_members, _, _ = xar(pkg)
    header_format = ">4sHHQQI"
    magic, header, version, length, _, algorithm = struct.unpack_from(header_format, pkg)
    document = ET.fromstring(zlib.decompress(pkg[header:header + length]))
    toc = document.find("toc")
    utc = time.gmtime(epoch)
    toc.find("creation-time").text = time.strftime("%Y-%m-%dT%H:%M:%S", utc)
    for index, item in enumerate(toc.iter("file"), 1):
        file_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", utc)
        stable_fields = {
            "mtime": file_timestamp,
            "ctime": file_timestamp,
            "atime": file_timestamp,
            "inode": str(index),
            "deviceno": "0",
            "FinderCreateTime/time": toc.findtext("creation-time"),
            "FinderCreateTime/nanoseconds": "0",
        }
        for name, value in stable_fields.items():
            field = item.find(name)
            if field is not None:
                field.text = value
    xml = ET.tostring(document, encoding="utf-8", xml_declaration=True)
    compressed = zlib.compress(xml, level=9)
    heap = bytearray(pkg[header + length:])
    offset = int(toc.findtext("checksum/offset"))
    heap[offset:offset + 20] = hashlib.sha1(compressed).digest()
    result = struct.pack(header_format, magic, header, version, len(compressed), len(xml), algorithm)
    result += compressed + heap
    normalized_members, _, _ = xar(result)
    assert normalized_members == original_members
    return result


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
    assert output("git", "merge-base", "HEAD", SOURCE) == SOURCE
    assert output("/usr/bin/uname", "-m") == "arm64"
    epoch = int(output("git", "show", "-s", "--format=%ct", SOURCE))
    temp = Path(os.environ["RUNNER_TEMP"])
    report = {
        "source": SOURCE, "normalized_staged_epoch": epoch,
        "runner_image": os.getenv("ImageVersion"),
        "macos": output("/usr/bin/sw_vers", "-productVersion"),
        "prior_no_environment_probe_run": 49936717125,
        "builds": {},
    }
    stable_toc_lines = {}
    normalized_pkg_hashes = {}
    with tempfile.TemporaryDirectory(prefix="nvb-pkg-repro-", dir=temp) as tmp:
        work = Path(tmp)
        wrapper = work / "bin/pkgbuild"
        wrapper.parent.mkdir()
        shutil.copy2(__file__, wrapper)
        wrapper.chmod(0o755)
        for label in ("control", "first", "second"):
            data, staged = build(work / label, wrapper, epoch, export_epoch=label != "control")
            content, manifest, stable_toc = xar(data)
            pretty_toc = ET.fromstring(stable_toc)
            ET.indent(pretty_toc)
            stable_toc_lines[label] = ET.tostring(pretty_toc, encoding="unicode").splitlines()
            manifest["staged"] = staged
            manifest["bom"] = bom(content[COMPONENT + "Bom"])
            manifest["cpio"] = {name: cpio(content[COMPONENT + name]) for name in ("Payload", "Scripts")}
            report["builds"][label] = manifest
            normalized = work / f"{label}-normalized.pkg"
            normalized.write_bytes(canonical_unsigned_product(data, epoch))
            normalized_pkg_hashes[label] = sha(normalized.read_bytes())
            subprocess.run(
                ["/usr/sbin/pkgutil", "--expand-full", str(normalized), str(work / f"{label}-expanded")],
                check=True,
            )
            if label != "second":
                time.sleep(2)
    control, first, second = (report["builds"][key] for key in ("control", "first", "second"))
    epoch_time = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(epoch))
    report["comparison"] = {
        "unsigned_pkg_equal": first["sha256"] == second["sha256"],
        "normalized_unsigned_pkg_sha256": normalized_pkg_hashes,
        "normalized_unsigned_pkg_equal": len(set(normalized_pkg_hashes.values())) == 1,
        "normalized_pkgutil_expand_full_passed": True,
        "xar_toc_equal": first["xar_toc_sha256"] == second["xar_toc_sha256"],
        "xar_stable_toc_equal": first["xar_stable_toc_sha256"] == second["xar_stable_toc_sha256"],
        "xar_stable_toc_matches_control": first["xar_stable_toc_sha256"] == control["xar_stable_toc_sha256"],
        "xar_stable_toc_diff": list(unified_diff(
            stable_toc_lines["first"], stable_toc_lines["second"], "first", "second", n=1,
            lineterm="",
        )),
        "xar_creation_time_matches_epoch": {
            label: build["xar_creation_time"].removesuffix("Z") == epoch_time
            for label, build in report["builds"].items()
        },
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
