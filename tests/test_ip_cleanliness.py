"""Verify that the checked-out text is the public tree audited for this release.

Run on the source checkout. Release archives, compiled code and opaque assets
belong outside the checkout. By default unittest can coexist with bytecode it
just generated; the release audit calls scan_tree(..., allow_runtime_cache=False).
"""

import hashlib
import html
import importlib.util
import os
import re
import stat
import tempfile
import unicodedata
import unittest
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIGEST = "b5fccaf02599930e512a5965323ad80c34762b1e0203d443bca29e1f4609b1f3"
# Publicly specified filename prefixes and directory marker, normalized for
# spelling variations. No contributor identity or private phrase is embedded.
_PREFIXES = {"17b8b8867698c9ec2e1c8f7875d434b49eb6714930f5448b7cc96b6508d1a8a1",
             "224f22d0ff01e0f2e0f904197db706db5a5c717f103ce556ebf06c5dd33f19b7"}
PUBLIC_MARKERS = {3: _PREFIXES, 1: _PREFIXES | {"a0a66b9a2a8b5bc083bc768dce61fde595ade22fd5fdadb7d88aa4928df7569f"}}
EGG_FILES = {"PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt", "requires.txt", "top_level.txt"}
WORD = re.compile(r"[^\W_]+", re.UNICODE)
ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|x([0-9a-fA-F]{2}))")
BINARY_EXT = {".zip", ".whl", ".gz", ".bz2", ".xz", ".7z", ".tar", ".tgz",
              ".pyc", ".pyo", ".pyd", ".exe", ".dll", ".bin", ".npz", ".npy",
              ".pdf", ".pt", ".pkl", ".safetensors", ".so", ".jpg", ".jpeg", ".png"}


def normalize(text):
    def unescape(match):
        code = int(next(group for group in match.groups() if group is not None), 16)
        return chr(code) if code <= 0x10ffff else match[0]
    decoded = ESCAPE.sub(unescape, html.unescape(unquote(text)))
    return unicodedata.normalize("NFKC", decoded).casefold().replace("ё", "е")


def digest(words):
    return hashlib.sha256("".join(words).encode("utf-8")).hexdigest()


def restricted(text, catalog):
    words = WORD.findall(normalize(text))
    for offset in range(len(words)):
        spelling = "".join(words[offset:offset + 3])
        for width in (13, 16):
            if len(spelling) >= width and digest([spelling[:width]]) in PUBLIC_MARKERS[1]:
                return True
    for width, fingerprints in catalog.items():
        for offset in range(len(words) - width + 1):
            if digest(words[offset:offset + width]) in fingerprints:
                return True
    return False


def runtime_cache(path):
    # Only conventional bytecode for a checked public source file. Release
    # mode rejects these too. Symlinks and extra files are always inspected.
    if path.parent.name != "__pycache__" or path.suffix != ".pyc":
        return False
    try:
        source = Path(importlib.util.source_from_cache(str(path)))
        return source.is_file() and not source.is_symlink() and path.name == Path(
            importlib.util.cache_from_source(str(source))
        ).name
    except ValueError:
        return False


def scan_tree(root, catalog, *, allow_runtime_cache=True, seal=None):
    """Return counts only, so failures cannot print a restricted identifier."""
    counts = dict(files=0, matched_paths=0, matched_files=0, opaque_files=0, links=0)
    def fail(error):
        raise error
    for parent, directories, filenames in os.walk(root, onerror=fail, followlinks=False):
        parent = Path(parent)
        if parent == root and ".git" in directories:
            git = parent / ".git"
            if (git / "HEAD").is_file() and (git / "objects").is_dir() and not git.is_symlink():
                directories.remove(".git")
        for name in list(directories) + filenames:
            path = parent / name
            counts["matched_paths"] += int(restricted(path.relative_to(root).as_posix(), catalog))
            if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                counts["links"] += 1
                if name in directories:
                    directories.remove(name)
                continue
            if name in directories:
                disposable = name == "__pycache__" or path == root / "persona_truth_masking_bench.egg-info"
                if seal is not None and not (allow_runtime_cache and disposable):
                    seal[path.relative_to(root).as_posix() + "/"] = "dir"
                continue
            if allow_runtime_cache and runtime_cache(path):
                continue
            counts["files"] += 1
            if path.suffix.lower() in BINARY_EXT:
                counts["opaque_files"] += 1
                continue
            try:
                body = path.read_text(encoding="utf-8-sig")
            except UnicodeError:
                counts["opaque_files"] += 1
                continue
            if any(ord(c) < 32 and c not in "\r\n\t" for c in body):
                counts["opaque_files"] += 1
            counts["matched_files"] += int(restricted(body, catalog))
            if seal is not None:
                # Setuptools writes these disposable metadata files during an
                # editable install. Strict release mode inventories them too.
                package_metadata = path.parent == root / "persona_truth_masking_bench.egg-info" and name in EGG_FILES
                if allow_runtime_cache and package_metadata:
                    continue
                if path == root / "tests" / "test_ip_cleanliness.py":
                    body = re.sub(r'(?m)^RELEASE_DIGEST = "[0-9a-f]{64}"$', 'RELEASE_DIGEST = ""', body, count=1)
                relative = path.relative_to(root).as_posix()
                seal[relative] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return counts


def tree_digest(seal):
    inventory = "".join(name + "\0" + seal[name] + "\n" for name in sorted(seal))
    return hashlib.sha256(inventory.encode("utf-8")).hexdigest()


class ReleasePrivacyTest(unittest.TestCase):
    def test_entire_public_source_tree(self):
        seal = {}
        counts = scan_tree(ROOT, PUBLIC_MARKERS, seal=seal)
        self.assertGreater(counts.pop("files"), 12)
        self.assertFalse(any(counts.values()), counts)
        self.assertEqual(tree_digest(seal), RELEASE_DIGEST, "Files differ from the audited source release.")

    def test_injected_identifier_in_path_content_and_archive(self):
        # A made-up label can exercise every branch without exposing a donor.
        marker = ["sample", "identity"]
        keys = {1: {digest(marker)}, 2: {digest(marker)}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Sample_IDENTITY.txt").write_text(r"sAmple-Id\u0065ntity", encoding="utf-8")
            (root / "archive.zip").write_bytes(b"PK\x03\x04")
            seal = {}
            counts = scan_tree(root, keys, allow_runtime_cache=False, seal=seal)
            before = tree_digest(seal)
            (root / "extra.md").write_text("Previously unseen text.", encoding="utf-8")
            seal = {}
            scan_tree(root, keys, allow_runtime_cache=False, seal=seal)
            self.assertNotEqual(before, tree_digest(seal))
        self.assertEqual((counts["matched_paths"], counts["matched_files"], counts["opaque_files"]), (1, 1, 1))
