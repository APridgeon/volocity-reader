import numpy as np
import pytest

from volocity_reader import DirectorySource, MetakitError, MetakitReader, open_library
from volocity_reader.metakit import Stream, read_bp_int


def test_images_are_listed_in_library_order_with_their_folder_names(library):
    path, stacks = library
    lib = open_library(path)
    assert [im.name for im in lib.images] == ["Plate/leaf_1", "Plate/leaf_2"]
    assert [(im.size_z, im.size_y, im.size_x) for im in lib.images] == [s.shape for s in stacks.values()]
    assert all(im.size_c == 1 and im.size_t == 1 and im.dtype == np.uint16 for im in lib.images)
    assert lib.images[0].pixel_size_um == pytest.approx(0.25)


def test_read_returns_the_stored_pixels(library):
    path, stacks = library
    lib = open_library(path)
    for i, stack in enumerate(stacks.values()):
        out = lib.read(i)
        assert out.dtype == np.uint16 and out.dtype.isnative
        assert np.array_equal(out, stack)
        assert np.array_equal(lib.read_plane(i, 1), stack[1])


def test_missing_channel_is_an_error(library):
    lib = open_library(library[0])
    with pytest.raises(IndexError):
        lib.read(0, channel=1)


def test_a_file_source_can_stand_in_for_the_filesystem(library):
    path, stacks = library
    opened = []

    class Recording(DirectorySource):
        def open(self, name):
            opened.append(name)
            return super().open(name)

    lib = open_library(source=Recording(path.parent), mvd2_name=path.name)
    assert np.array_equal(lib.read(1), stacks["leaf_2"])
    assert "Data/101.aisf" in opened


def test_images_without_pixel_files_are_dropped(library):
    path, _ = library
    (path.parent / "Data" / "100.aisf").unlink()
    lib = open_library(path)
    # Bio-Formats drops the stack but keeps the name list as is, so the remaining image takes the
    # first name; kept for compatibility with Bio-Formats/bioio.
    assert [im.name for im in lib.images] == ["Plate/leaf_1"]
    assert lib.images[0].size_z == 2


def test_metakit_rejects_other_files():
    with pytest.raises(MetakitError):
        MetakitReader(b"PK\x03\x04" + b"\x00" * 20)


@pytest.mark.parametrize(("raw", "value"), [(b"\x80", 0), (b"\x85", 5), (b"\x01\x80", 128), (b"\x00\x80", -1)])
def test_bp_int(raw, value):
    assert read_bp_int(Stream(raw)) == value
