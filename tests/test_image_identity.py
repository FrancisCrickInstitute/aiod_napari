"""
Tests for keying per-image state by image_id rather than by filename stem.

Two images can share a stem (cells.tif and cells.png), and napari renames
duplicate layers ("cells", "cells [1]"), so neither the stem nor the layer name
is a usable identity. These pin the two halves of the fix: ImageId keys for the
dicts, and path-based layer resolution instead of name lookups.
"""

import types
from pathlib import Path

import numpy as np
import pytest
from aiod_utils.io import ImageGroups, get_image_id
from napari.layers import Image

from aiod_napari.inference import data_selection
from aiod_napari.io import ENTRY_POINT_KEY
from aiod_napari.utils import (
    find_image_layer,
    get_image_layer_path,
    require_image_layer,
)


def make_layer(name, path=None, metadata_path=None):
    """An Image layer with the path recorded the way napari or our reader would."""
    layer = Image(np.zeros((4, 4)), name=name)
    if metadata_path is not None:
        layer.metadata["path"] = metadata_path
    if path is not None:
        layer._source = types.SimpleNamespace(path=str(path))
    return layer


class TestImageIdAsKey:
    """
    The dict key is the ImageId itself, so these pin the properties the widget
    relies on it for (rather than re-testing aiod_utils' parsing).
    """

    def test_same_stem_different_extension_are_distinct(self):
        assert get_image_id(Path("/data/cells.tif")) != get_image_id(
            Path("/data/cells.png")
        )

    def test_key_ignores_the_parent_directory(self):
        # Deliberate: these two genuinely cannot be told apart downstream, so
        # they must collide here where the widget can warn about it
        assert get_image_id(Path("/a/cells.tif")) == get_image_id(Path("/b/cells.tif"))

    def test_key_is_hashable_and_stable_across_calls(self):
        path = Path("/data/cells.ome.tiff")
        assert {get_image_id(path): path}[get_image_id(path)] == path

    def test_key_carries_the_segment_flow_image_id(self):
        assert get_image_id(Path("/data/cells.ome.tiff")).value == "cells_ome_tiff"


class TestFindImageLayer:
    def test_finds_by_source_path(self, make_napari_viewer_proxy):
        viewer = make_napari_viewer_proxy()
        path = Path("/data/cells.tif")
        viewer.add_layer(make_layer("cells", path=path))
        assert find_image_layer(viewer, path) is not None

    def test_finds_by_metadata_path_for_sample_data(self, make_napari_viewer_proxy):
        # Sample data records its path in metadata only, with no layer source
        viewer = make_napari_viewer_proxy()
        path = Path("/data/cells.tif")
        viewer.add_layer(make_layer("cells", metadata_path=path))
        assert find_image_layer(viewer, path) is not None

    def test_distinguishes_same_stem_images_napari_renamed(
        self, make_napari_viewer_proxy
    ):
        # The failure a name lookup cannot avoid: napari makes the second layer
        # "cells [1]", so viewer.layers["cells"] silently returns the first
        viewer = make_napari_viewer_proxy()
        tif, png = Path("/data/cells.tif"), Path("/data/cells.png")
        viewer.add_layer(make_layer("cells", path=tif))
        viewer.add_layer(make_layer("cells", path=png))
        assert find_image_layer(viewer, tif) is not find_image_layer(viewer, png)
        assert get_image_layer_path(find_image_layer(viewer, png)) == png

    def test_survives_a_renamed_layer(self, make_napari_viewer_proxy):
        viewer = make_napari_viewer_proxy()
        path = Path("/data/cells.tif")
        layer = make_layer("cells", path=path)
        viewer.add_layer(layer)
        layer.name = "whatever the user typed"
        assert find_image_layer(viewer, path) is layer

    def test_member_layer_is_found_by_its_fileset_entry_point(
        self, make_napari_viewer_proxy
    ):
        # A member of a binary-only fileset reads as the whole fileset, so it
        # must be found (and not reloaded) by the companion that stands for it
        viewer = make_napari_viewer_proxy()
        member = Path("/data/t0001_Ch1.tif")
        companion = Path("/data/data.companion.ome")
        layer = make_layer("data", path=member, metadata_path=member)
        layer.metadata[ENTRY_POINT_KEY] = companion
        viewer.add_layer(layer)
        assert get_image_layer_path(layer) == companion
        assert find_image_layer(viewer, companion) is layer
        assert find_image_layer(viewer, member) is None

    def test_returns_none_when_absent(self, make_napari_viewer_proxy):
        viewer = make_napari_viewer_proxy()
        assert find_image_layer(viewer, Path("/data/missing.tif")) is None

    def test_ignores_preprocess_preview_layers(self, make_napari_viewer_proxy):
        # get_image_layer_path deliberately skips preview layers, so a preview
        # of an image must not be mistaken for the image itself
        viewer = make_napari_viewer_proxy()
        path = Path("/data/cells.tif")
        preview = make_layer("cells preview", path=path)
        preview.metadata["preprocess"] = True
        viewer.add_layer(preview)
        assert find_image_layer(viewer, path) is None

    def test_require_raises_with_the_path_in_the_message(
        self, make_napari_viewer_proxy
    ):
        viewer = make_napari_viewer_proxy()
        with pytest.raises(ValueError, match="missing.tif"):
            require_image_layer(viewer, Path("/data/missing.tif"))


class TestDataWidgetRegistration:
    @pytest.fixture
    def data_widget(self, make_napari_viewer_proxy):
        # DataWidget alone, so these do not depend on the Segment-Flow
        # submodule being checked out (which the full Inference widget needs)
        return data_selection.DataWidget(make_napari_viewer_proxy())

    def test_same_stem_different_extension_both_kept(self, data_widget):
        tif, png = Path("/data/cells.tif"), Path("/data/cells.png")
        assert data_widget._register_path(tif)
        assert data_widget._register_path(png)
        assert set(data_widget.image_path_dict.values()) == {tif, png}

    def test_same_name_across_directories_is_refused(self, data_widget):
        # Nothing downstream can separate these, so reject the second rather
        # than overwrite the first and silently run on one image
        first, second = Path("/a/cells.tif"), Path("/b/cells.tif")
        assert data_widget._register_path(first)
        assert not data_widget._register_path(second)
        assert list(data_widget.image_path_dict.values()) == [first]

    def test_re_registering_the_same_path_is_idempotent(self, data_widget):
        path = Path("/data/cells.tif")
        assert data_widget._register_path(path)
        assert data_widget._register_path(path)
        assert list(data_widget.image_path_dict.values()) == [path]

    def test_removal_uses_the_same_key(self, data_widget, make_napari_viewer_proxy):
        # on_layer_removed has to derive the key the same way registration did,
        # or entries leak and the run includes images no longer in the viewer
        tif, png = Path("/data/cells.tif"), Path("/data/cells.png")
        data_widget._register_path(tif)
        data_widget._register_path(png)
        layer = make_layer("cells", path=png)
        data_widget.on_layer_removed(types.SimpleNamespace(value=layer))
        assert list(data_widget.image_path_dict.values()) == [tif]

    def test_pathless_layers_are_skipped(self, make_napari_viewer_proxy):
        # An array added straight to the viewer has no file behind it, so there
        # is no image_id to key it by - it must be skipped, not crash the widget
        viewer = make_napari_viewer_proxy()
        viewer.add_layer(make_layer("just an array"))
        widget = data_selection.DataWidget(viewer)
        assert widget.image_path_dict == {}

    def test_registration_keys_by_image_id(self, data_widget):
        # update_file_count reads the extension straight off the key, and
        # progress tracking matches records against it
        path = Path("/data/cells.ome.tiff")
        data_widget._register_path(path)
        (key,) = data_widget.image_path_dict
        assert (key.stem, key.ext) == ("cells", ".ome.tiff")

    def test_removal_of_sample_data_layer(self, data_widget):
        # Path in metadata only - previously handled by a layer-name fallback
        path = Path("/data/cells.tif")
        data_widget._register_path(path)
        layer = make_layer("cells", metadata_path=path)
        data_widget.on_layer_removed(types.SimpleNamespace(value=layer))
        assert data_widget.image_path_dict == {}

    @pytest.mark.parametrize("dialog", ["dir", "files"])
    def test_selection_loads_a_fileset_once(
        self, data_widget, monkeypatch, binary_only_fileset, dialog
    ):
        # One image per fileset, keyed by its companion, rather than one full
        # read of the whole fileset per member file. Non-images are skipped
        # with one message, which leaves out hidden files
        members, companion = binary_only_fileset
        folder = companion.parent
        plain, notes, ds_store = (
            folder / "plain.png",
            folder / "notes.txt",
            folder / ".DS_Store",
        )
        for f in (plain, notes, ds_store):
            f.write_bytes(b"")
        selected = [*members, companion, plain, notes, ds_store]
        monkeypatch.setattr(
            data_selection.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: str(folder)),
        )
        monkeypatch.setattr(
            data_selection.QFileDialog,
            "getOpenFileNames",
            staticmethod(lambda *a, **k: ([str(p) for p in selected], "")),
        )
        counted, loaded, messages = [], [], []
        monkeypatch.setattr(
            data_widget, "update_file_count", lambda paths: counted.extend(paths)
        )
        monkeypatch.setattr(
            data_widget, "view_images", lambda imgs_to_load: loaded.extend(imgs_to_load)
        )
        monkeypatch.setattr(data_selection, "show_info", messages.append)
        if dialog == "dir":
            data_widget.browse_imgs_dir()
        else:
            data_widget.browse_imgs_files()
        assert sorted(counted) == sorted(loaded) == sorted([companion, plain])
        assert len(messages) == 1
        assert "notes.txt" in messages[0]
        assert ".DS_Store" not in messages[0]

    def test_zarr_folder_selected_in_the_folder_dialog_is_one_image(
        self, data_widget, monkeypatch, tmp_path
    ):
        store = tmp_path / "img.zarr"
        store.mkdir()
        (store / "zarr.json").write_text("{}")
        monkeypatch.setattr(
            data_selection.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: str(store)),
        )
        loaded = []
        monkeypatch.setattr(data_widget, "update_file_count", lambda paths: None)
        monkeypatch.setattr(
            data_widget, "view_images", lambda imgs_to_load: loaded.extend(imgs_to_load)
        )
        data_widget.browse_imgs_dir()
        assert loaded == [store]


class TestLayersSharingAnImage:
    """Two layers can show one image, e.g. two members of a fileset dropped."""

    @pytest.fixture
    def viewer_and_widget(self, make_napari_viewer_proxy, monkeypatch):
        viewer = make_napari_viewer_proxy()
        widget = data_selection.DataWidget(viewer)
        # on_layer_added flags the Nextflow subwidget of the full plugin
        widget.parent = types.SimpleNamespace(
            subwidgets={"nxf": types.SimpleNamespace(all_loaded=False)}
        )
        messages = []
        monkeypatch.setattr(data_selection, "show_info", messages.append)
        return viewer, widget, messages

    def member_layer(self, member, companion):
        layer = make_layer(member.stem, path=member, metadata_path=member)
        layer.metadata[ENTRY_POINT_KEY] = companion
        return layer

    def test_second_member_is_not_registered_again(
        self, viewer_and_widget, binary_only_fileset
    ):
        viewer, widget, messages = viewer_and_widget
        members, companion = binary_only_fileset
        for member in members:
            viewer.add_layer(self.member_layer(member, companion))
        assert list(widget.image_path_dict.values()) == [companion]
        assert len(messages) == 1
        assert str(companion) in messages[0]

    def test_members_shown_before_the_widget_opens_are_ready_to_run(
        self, make_napari_viewer_proxy, binary_only_fileset
    ):
        # Both layers register the companion; that must not read as an image
        # still loading, or run_pipeline waits for a load that never comes
        members, companion = binary_only_fileset
        viewer = make_napari_viewer_proxy()
        for member in members:
            viewer.add_layer(self.member_layer(member, companion))
        widget = data_selection.DataWidget(viewer)
        assert list(widget.image_path_dict.values()) == [companion]
        assert widget.existing_loaded

    def test_image_stays_selected_until_its_last_layer_is_removed(
        self, viewer_and_widget, binary_only_fileset
    ):
        viewer, widget, _ = viewer_and_widget
        members, companion = binary_only_fileset
        first, second = (self.member_layer(m, companion) for m in members)
        viewer.add_layer(first)
        viewer.add_layer(second)
        viewer.layers.remove(first)
        assert list(widget.image_path_dict.values()) == [companion]
        viewer.layers.remove(second)
        assert widget.image_path_dict == {}

    def test_removing_a_refused_duplicate_keeps_the_original(self, viewer_and_widget):
        # /b/cells.tif shares an image ID with /a/cells.tif, so it was refused;
        # removing its layer must not drop /a/cells.tif from the selection
        viewer, widget, _ = viewer_and_widget
        kept = make_layer("cells", path=Path("/a/cells.tif"))
        refused = make_layer("cells", path=Path("/b/cells.tif"))
        viewer.add_layer(kept)
        viewer.add_layer(refused)
        viewer.layers.remove(refused)
        assert list(widget.image_path_dict.values()) == [Path("/a/cells.tif")]

    def test_reopening_a_refused_image_selects_it_once_the_clash_is_gone(
        self, viewer_and_widget
    ):
        # The refused /b layer stays in the viewer unselected; opening /b again
        # after /a is gone must select it, not say it is already segmented
        viewer, widget, messages = viewer_and_widget
        kept = make_layer("cells", path=Path("/a/cells.tif"))
        viewer.add_layer(kept)
        viewer.add_layer(make_layer("cells", path=Path("/b/cells.tif")))
        viewer.layers.remove(kept)
        messages.clear()
        viewer.add_layer(make_layer("cells", path=Path("/b/cells.tif")))
        assert list(widget.image_path_dict.values()) == [Path("/b/cells.tif")]
        assert "segmented once" in messages[0]

    def test_reselecting_a_shown_image_does_not_keep_it_counted(
        self, viewer_and_widget
    ):
        viewer, widget, _ = viewer_and_widget
        path = Path("/a/cells.tif")
        layer = make_layer("cells", path=path)
        viewer.add_layer(layer)
        widget._load_selection(ImageGroups(images=[path], skipped={}))
        viewer.layers.remove(layer)
        assert widget._pending_paths == {}
        assert widget.img_counts.text() == widget.init_file_msg

    def test_layer_without_an_image_id_is_skipped_with_a_message(
        self, viewer_and_widget, tmp_path
    ):
        # e.g. a plain folder napari's builtin reader stacked
        viewer, widget, messages = viewer_and_widget
        viewer.add_layer(make_layer("stack", path=tmp_path / "folder"))
        assert widget.image_path_dict == {}
        assert len(messages) == 1


def test_failed_load_is_reported_once(make_napari_viewer_proxy, qtbot, monkeypatch):
    # pytest-qt fails the test on any exception re-raised in the main thread,
    # which is how thread_worker reports errors nothing else handles
    widget = data_selection.DataWidget(make_napari_viewer_proxy())
    widget.parent = types.SimpleNamespace(
        subwidgets={"nxf": types.SimpleNamespace(all_loaded=False)}
    )
    errors = []
    monkeypatch.setattr("napari.utils.notifications.show_error", errors.append)

    def fail(path):
        raise ValueError("unreadable")

    monkeypatch.setattr(data_selection.aiod_io, "load_image", fail)
    path = Path("/data/cells.tif")
    widget.update_file_count(paths=[path])
    widget.view_images(imgs_to_load=[path])
    qtbot.waitUntil(lambda: widget.load_img_counter == 1, timeout=5000)
    assert len(errors) == 1
    assert "unreadable" in errors[0]
    assert widget._pending_paths == {}
