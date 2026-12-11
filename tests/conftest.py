import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow/compute-intensive tests (excluded by default).",
    )
    parser.addoption(
        "--full-models",
        action="store_true",
        default=False,
        help="Run the full model suite (all tasks, models, and variants) instead of the smoke test.",
    )
    parser.addoption(
        "--one-per-model",
        action="store_true",
        default=False,
        help="Run one variant per model (first available) for every task, instead of the smoke test.",
    )
    parser.addoption(
        "--one-model",
        action="store",
        nargs="?",
        const="mito,Empanada,MitoNet v1",
        default=None,
        metavar="TASK,MODEL,VARIANT",
        help='Run a single specific combination, e.g. pytest --one-model "mito,Empanada,MitoNet v1". Bare --one-model uses the smoke-test default.',
    )
    parser.addoption(
        "--pipeline-timeout",
        action="store",
        default=180,
        type=int,
        metavar="SECONDS",
        help="Seconds to wait for the inference pipeline before the test is failed (default: 300).",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="slow test; use --run-slow to run")
    for item in items:
        if item.get_closest_marker("slow"):
            item.add_marker(skip_slow)


@pytest.fixture
def binary_only_fileset(tmp_path):
    """
    A binary-only OME-TIFF fileset (the AIOD-371 Leica/Viventis layout): one
    TIFF per channel, each embedding only a pointer to a companion file that
    holds the real metadata, as in aiod_utils' tests. Channel c is filled
    with c + 1. Returns (members, companion).
    """
    import uuid

    import numpy as np
    import tifffile

    ome_ns = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
    shape = (3, 8, 8)  # ZYX per channel file
    companion = tmp_path / "ome-tiff.companion.ome"
    companion_uuid = f"urn:uuid:{uuid.uuid4()}"
    members, channels, tiff_data = [], [], []
    for c in range(2):
        member = tmp_path / f"t0001_Ch{c + 1}.tif"
        member_uuid = f"urn:uuid:{uuid.uuid4()}"
        tifffile.imwrite(
            member,
            np.full(shape, c + 1, dtype=np.uint16),
            description=(
                f'<OME xmlns="{ome_ns}" UUID="{member_uuid}">'
                f'<BinaryOnly MetadataFile="{companion.name}" UUID="{companion_uuid}"/>'
                "</OME>"
            ),
            metadata=None,
            photometric="minisblack",
        )
        members.append(member)
        channels.append(f'<Channel ID="Channel:0:{c}" SamplesPerPixel="1"/>')
        tiff_data.append(
            f'<TiffData FirstC="{c}" FirstZ="0" FirstT="0" IFD="0" '
            f'PlaneCount="{shape[0]}">'
            f'<UUID FileName="{member.name}">{member_uuid}</UUID></TiffData>'
        )
    companion.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<OME xmlns="{ome_ns}" UUID="{companion_uuid}">'
        '<Image ID="Image:0" Name="Position 1">'
        '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
        f'SizeX="{shape[2]}" SizeY="{shape[1]}" SizeZ="{shape[0]}" SizeC="2" '
        'SizeT="1" PhysicalSizeX="0.5" PhysicalSizeY="0.5" PhysicalSizeZ="2">'
        + "".join(channels)
        + "".join(tiff_data)
        + "</Pixels></Image></OME>"
    )
    return members, companion


@pytest.fixture
def without_bioformats(monkeypatch):
    """
    As if the bioformats extra were not installed, whether or not it is:
    importing it fails, and bioio's plugin discovery doesn't list it.
    """
    import builtins
    import sys

    import aiod_utils.io as aiod_io

    real_get_plugins = aiod_io.get_plugins
    real_import = builtins.__import__

    def get_plugins(use_cache=True):
        return {
            ext: kept
            for ext, plugins in real_get_plugins(use_cache=use_cache).items()
            if (
                kept := [
                    p for p in plugins if p.entrypoint.name != aiod_io.BIOFORMATS_PLUGIN
                ]
            )
        }

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] == "bioio_bioformats":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(aiod_io, "get_plugins", get_plugins)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "bioio_bioformats", raising=False)
    # The reader table caches get_plugins()
    aiod_io._reader_table.cache_clear()
    yield
    aiod_io._reader_table.cache_clear()
