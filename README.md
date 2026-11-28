# volocity-reader

Read [Volocity](https://www.quorumtechnologies.com/volocity) image libraries (a `.mvd2` file next to its `Data/` folder) in pure Python, with numpy as the only dependency. No Java needed.

It's a port of the Volocity reader in [Bio-Formats](https://www.openmicroscopy.org/bio-formats/) (`VolocityReader`, plus the `ome-metakit` database reader), so it finds the same images with the same names, sizes and pixels. Because it's pure Python it also runs in the browser under [Pyodide](https://pyodide.org).

```bash
pip install git+https://github.com/APridgeon/volocity-reader
```

```python
from volocity_reader import open_library

lib = open_library("experiment/experiment.mvd2")   # Data/ must sit next to the .mvd2
for image in lib.images:
    print(image.index, image.name, image.shape, image.dtype, image.pixel_size_um, image.z_step_um)

stack = lib.read(0)                # (z, y, x) numpy array, channel 0, first timepoint
plane = lib.read_plane(0, z=3)     # one (y, x) plane
```

- `images` lists the stacks in library order. `name` is the sample's path in the library, e.g. `Plate/leaf_1`, and is the same as Bio-Formats' image name. Volocity often gives several images the same name.
- `shape` is `(t, c, z, y, x)`. `pixel_size_um` and `z_step_um` come from the library's calibration, or are `None` if it has none.
- Opening a library reads only the `.mvd2`, and checks which pixel files exist and how big they are. An image's pixel-file header is read the first time you use its size, `shape`, `dtype` or pixels. In a OneDrive, Dropbox or iCloud folder this means listing a library doesn't download its pixel data: only the images you use are fetched. `name`, `channel_names`, `pixel_size_um` and `z_step_um` are there straight away.
- `read` reads a whole stack straight into one numpy array, with one read per run of consecutive planes.
- To read from somewhere other than the local disk (e.g. browser `File` objects, or a zip), pass `open_library(source=..., mvd2_name=...)` with an object that has `exists(name)`, `size(name)`, `open(name)` and `list(directory)` for paths relative to the library folder (`"Data/12.aisf"`).

## Compatibility

On a 36-image library (1024 × 1344 × 11–41 slices, 16-bit), every image was pixel-identical to Bio-Formats 8.5.0 (read through `bioio-bioformats`), with the same names, pixel size and z-step. Opening it takes about 3 ms (Bio-Formats: about 10 s), and stacks read at several GB/s from a warm disk cache. A 4,300-row, 180-image library opens in about 20 ms.

Bio-Formats' quirks are kept on purpose so results match it. For example, when an image's pixel file is missing it drops the image but not its name, so later images shift names.

Not supported: LZO-compressed "clipping" data (raises `NotImplementedError`). RGB and multi-channel libraries follow Bio-Formats' logic but haven't been checked against real files. Please open an issue with an example if one reads wrongly.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests build tiny synthetic libraries, so no real data is shipped.

## Licence

GPL-2.0-or-later, as Bio-Formats' Volocity reader and ome-metakit are. Copyright for the original Java code is held by the Open Microscopy Environment (University of Wisconsin-Madison, Glencoe Software, Inc., University of Dundee).
