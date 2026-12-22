"""No path leads out of the workspace, however the links in it point."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hc.policy.paths import PathError, confine, is_protected, open_beneath
from hc.tools.files import FileError, load, save
from hc.tools.walk import walk_files

SECRET = b"outside"
NAMES = st.sampled_from(["a", "b", "c", ".env", ".git"])
PARTS = st.sampled_from(["a", "b", "c", "..", ".", "", ".env", ".git", "outside", "work"])
PATHS = st.builds(
    lambda start, parts: start + "/".join(parts),
    st.sampled_from(["", "/", "{root}/", "{root}/../", "{outside}/"]),
    st.lists(PARTS, max_size=6),
)
ENTRIES = st.lists(  # each is a file, a folder or a link, at a path that may lead through links
    st.tuples(st.lists(NAMES, min_size=1, max_size=3), st.sampled_from(["file", "folder"]) | PATHS),
    max_size=8,
)


@settings(max_examples=int(os.environ.get("HC_FUZZ", 300)), deadline=None)
@given(ENTRIES, PATHS)
def test_no_path_escapes(entries, asked):
    base = Path(tempfile.mkdtemp()).resolve()
    try:
        root, outside = base / "work", base / "outside"
        for folder in (root, outside):
            folder.mkdir()
        for name in ("a", "b", ".env"):
            (outside / name).write_bytes(SECRET)

        def fill(path: str) -> str:
            return path.format(root=root, outside=outside)

        for parts, kind in entries:
            place = root.joinpath(*parts)
            try:
                if not place.parent.resolve().is_relative_to(root) or place.is_symlink():
                    continue  # this set-up must not write outside itself
                if kind == "file":
                    place.write_bytes(b"inside")
                elif kind == "folder":
                    place.mkdir(parents=True)
                else:
                    place.symlink_to(fill(kind) or ".")
            except (OSError, RuntimeError):
                continue  # it exists, or its folder does not

        try:
            path = confine(root, fill(asked))
        except PathError:
            return
        assert Path(os.path.realpath(path)) == path
        assert path.is_relative_to(root) and not is_protected(path.relative_to(root))
        try:
            assert load(root, path, asked) != SECRET
        except FileError:
            pass
        for found in walk_files(root, path):
            assert Path(os.path.realpath(found)).is_relative_to(root)
        for name in ("a", "b", ".env"):
            assert (outside / name).read_bytes() == SECRET
    finally:
        shutil.rmtree(base)


@pytest.mark.parametrize("depth", ["file", "folder"])
def test_a_link_swapped_in_after_the_check_is_refused(tmp_path, depth):
    root, outside = tmp_path / "work", tmp_path / "outside"
    for folder in (root, outside):
        (folder / "sub").mkdir(parents=True)
        (folder / "sub/file").write_bytes(SECRET if folder == outside else b"inside")
    path = confine(root, "sub/file")
    new = confine(root, "sub/new/file")
    assert load(root, path, "sub/file") == b"inside"

    swapped = root / ("sub/file" if depth == "file" else "sub")
    swapped.rename(tmp_path / "away")
    swapped.symlink_to(outside / swapped.relative_to(root))
    with pytest.raises(FileError):
        load(root, path, "sub/file")
    with pytest.raises(FileError):
        save(root, path, b"overwritten", "sub/file", new=False)
    if depth == "folder":
        with pytest.raises(FileError):
            save(root, new, b"created", "sub/new/file", new=True)
        assert list(walk_files(root, root / "sub")) == []
    assert (outside / "sub/file").read_bytes() == SECRET
    assert not (outside / "sub/new").exists()


def test_a_new_file_does_not_replace_one_that_appeared(tmp_path):
    (tmp_path / "a").write_bytes(b"theirs")
    with pytest.raises(FileError, match="File exists"):
        save(tmp_path, tmp_path / "a", b"ours", "a", new=True)
    assert (tmp_path / "a").read_bytes() == b"theirs"


def test_no_descriptor_is_left_open(tmp_path):
    (tmp_path / "a/b").mkdir(parents=True)
    (tmp_path / "a/b/file").write_bytes(b"x")
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        os.close(open_beneath(tmp_path, tmp_path / "a/b/file", os.O_RDONLY))
        load(tmp_path, tmp_path / "a/b/file", "file")
        for bad in ("a/b", "a/b/none", "a/none/file"):
            with pytest.raises(FileError):
                load(tmp_path, tmp_path / bad, bad)
        next(walk_files(tmp_path))
        list(walk_files(tmp_path))
    assert len(os.listdir("/proc/self/fd")) == before
