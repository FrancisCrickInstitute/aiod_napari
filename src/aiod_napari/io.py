import contextlib
from functools import partial
from pathlib import Path

import aiod_utils.io
import aiod_utils.rle
from bioio_base.dimensions import DEFAULT_DIMENSION_ORDER_WITH_SAMPLES
from bioio_base.reader import Reader

# Layer metadata key for the file that stands for the whole image a layer
# shows, which is what the image is keyed and run by. Usually the file read,
# but e.g. a binary-only OME-TIFF member reads as its entire fileset, so the
# fileset's companion stands for it
ENTRY_POINT_KEY = "fileset_entry_point"
# Layer metadata key for the axis letters of the layer's data (e.g. "CZYX").
# Readers differ on size-1 axes (Bio-Formats keeps T=1, others drop it), so
# they can't be inferred from the image's dimensions
AXES_KEY = "axes"


def get_bioio_reader(path: str | Path):
    # resolve_reader is the only detection to use: bioio's own would probe
    # Bio-Formats for files aiod_utils deliberately excludes (e.g. CSVs, which
    # the catch-all filename pattern hands us too)
    try:
        reader = aiod_utils.io.resolve_reader(path)
    except FileNotFoundError:
        return None
    if reader is None:
        return None
    return partial(bioio_reader, bioio_reader_class=reader)


def bioio_reader(path: str | Path, bioio_reader_class: Reader | None = None):
    # Load the image with utils loader, keeping defaults
    path = Path(path)
    bioio_img = aiod_utils.io.load_image(
        path,
        reader=bioio_reader_class,
    )
    return prepare_bioio_as_napari_layer(bioio_img, path)


def prepare_bioio_as_napari_layer(bioio_img, path):
    """Return LaterData tuple"""
    dim_order = "".join(
        d
        for d in DEFAULT_DIMENSION_ORDER_WITH_SAMPLES
        if d in bioio_img.standard_metadata.dimensions_present
    )
    # Construct attributes and metadata for the layer object
    # Keys are valid napari Layer constructor arguments
    # on scale values: https://github.com/napari/napari/issues/6968
    entry_point = aiod_utils.io.fileset_entry_point(path)
    # A file can read fine yet have no image ID, e.g. a binary-only member
    # whose companion isn't named .companion.ome, read without Bio-Formats.
    # Naming the layer is not worth failing the load over
    try:
        name = aiod_utils.io.get_image_id(entry_point).stem
    except ValueError:
        name = entry_point.stem
    layer_attributes = {
        "name": name,
        "rgb": aiod_utils.io.guess_rgba(bioio_img),
        "scale": [getattr(bioio_img.scale, d) or 1 for d in dim_order if d != "S"],
        "metadata": {
            "path": path,
            ENTRY_POINT_KEY: entry_point,
            AXES_KEY: dim_order,
            "bioio_metadata": {
                "standard": bioio_img.standard_metadata,
                "ome": None,
                "reader": bioio_img.metadata,
            },
            "pixel_sizes": None,
            "dimensions": bioio_img.dims,
            "dtype": bioio_img.dtype,
        },
    }
    # OME-Zarr readers raise ValueError when they can't build OME metadata
    # (e.g. big-endian pixels, non-schema values), which the layer can do without
    with contextlib.suppress(NotImplementedError, ValueError):
        layer_attributes["metadata"]["bioio_metadata"]["ome"] = bioio_img.ome_metadata
    # NOTE: https://github.com/bioio-devs/bioio/issues/25 issue for adding units
    with contextlib.suppress(NotImplementedError):
        layer_attributes["metadata"]["pixel_sizes"] = bioio_img.physical_pixel_sizes
    # Load image in napari-friendly order (with RGB dimension last)
    layer_data = aiod_utils.io.load_image_data(
        bioio_img,
        as_dask=True,
        dim_order=dim_order,
        rgb_as_channels=False,
    )
    # Napari layer data tuple
    # TODO: multichannel images could be split into separate layers here
    return [
        (
            layer_data,
            layer_attributes,
            "image",
        )
    ]


def get_rle_reader(path: str | list[str]):
    # If the path is a list, take the first element to get the extension
    if isinstance(path, list):
        path = path[0]
    path = Path(path)
    # Return our reader if the extension is in the accepted extensions
    return rle_reader if path.suffix in aiod_utils.rle.EXTENSIONS else None


def rle_reader(paths: str | list[str]):
    if not isinstance(paths, list):
        paths = [paths]
    # Container for Napari layers
    layer_tuples = []
    # Loop over each given file
    for path in paths:
        # Load & decode the RLE
        encoded_mask = aiod_utils.rle.load_encoding(path)
        # NOTE: Only doing this to insert type as metadata
        mask_type = aiod_utils.rle.check_rle_type(encoded_mask)
        mask, metadata = aiod_utils.rle.decode(encoded_mask, mask_type)
        # Flatten metadata if needed
        if "metadata" in metadata:
            metadata = metadata["metadata"]
        # TODO: Handle scale metadata if given for downsampled masks
        layer_tuples.append(
            (
                mask,
                {
                    "name": Path(path).stem,
                    "metadata": {
                        "path": path,
                        "mask_type": mask_type,
                        **metadata,
                    },
                },
                "labels",
            )
        )
    return layer_tuples


def rle_writer(path: str, data, attributes: dict) -> list[str]:
    # Check the suffix and add if necessary
    # NOTE: Not sure if needed and what Napari handles
    suffix = Path(path).suffix
    if suffix == "":
        path = Path(path).with_suffix(".rle")
    elif suffix not in aiod_utils.rle.EXTENSIONS:
        return None
    # Encode the data
    # TODO: Get the attributes and insert as metadata into the RLE
    metadata = attributes.get("metadata", {})
    encoded_mask = aiod_utils.rle.encode(data, metadata=metadata)
    # Save the encoded mask
    aiod_utils.rle.save_encoding(encoded_mask, path)
    return [path]
