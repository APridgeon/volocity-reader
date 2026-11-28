import numpy as np
import pytest
from conftest import make_library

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


class Recording(DirectorySource):
    def __init__(self, folder):
        super().__init__(folder)
        self.opened = []

    def open(self, name):
        self.opened.append(name)
        return super().open(name)


def test_opening_reads_no_pixel_files_until_an_image_is_used(library):
    path, stacks = library
    source = Recording(path.parent)
    lib = open_library(source=source, mvd2_name=path.name)
    assert source.opened == [path.name]
    assert [im.name for im in lib.images] == ["Plate/leaf_1", "Plate/leaf_2"]
    assert lib.images[1].pixel_size_um == pytest.approx(0.25)
    assert source.opened == [path.name]
    assert lib.images[1].size_z == 2
    assert source.opened == [path.name, "Data/101.aisf"]
    assert lib.images[1].shape == (1, 1, 2, 4, 6)
    assert source.opened == [path.name, "Data/101.aisf"]  # the header is read once


def test_read_matches_plane_by_plane_reads(library):
    lib = open_library(library[0])
    for im in lib.images:
        stack = lib.read(im.index)
        assert np.array_equal(stack, np.stack([lib.read_plane(im.index, z) for z in range(im.size_z)]))
        assert stack.flags.c_contiguous and stack.flags.writeable


def test_planes_past_the_end_of_the_file_read_as_zeros(library):
    lib = open_library(library[0])
    assert not lib.read_plane(0, z=99).any()


def test_big_endian_pixels_are_returned_in_native_order(tmp_path):
    rng = np.random.default_rng(1)
    stack = rng.integers(0, 65535, (2, 3, 130), dtype=np.uint16)
    lib = open_library(make_library(tmp_path / "lib", {"be": stack}, big_endian=True))
    assert lib.images[0].dtype == np.dtype(">u2")
    out = lib.read(0)
    assert out.dtype.isnative and np.array_equal(out, stack)
    assert np.array_equal(lib.read_plane(0, 1), stack[1])


def test_image_info_compares_and_prints_its_fields(library):
    a, b = open_library(library[0]), open_library(library[0])
    assert a.images[0] == b.images[0] and a.images[0] != b.images[1]
    assert repr(a.images[0]).startswith("ImageInfo(index=0, name='Plate/leaf_1', size_x=7, size_y=5, size_z=3")
