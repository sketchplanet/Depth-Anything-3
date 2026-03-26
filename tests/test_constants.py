"""Tests for depth_anything_3.utils.constants module."""

from depth_anything_3.utils.constants import (
    DEFAULT_EXPORT_DIR,
    DEFAULT_GALLERY_DIR,
    DEFAULT_GRADIO_DIR,
    DEFAULT_MODEL,
    DTU_SCENES,
    ETH3D_FILTER_KEYS,
    ETH3D_SCENES,
    EVAL_REF_VIEW_STRATEGY,
    SCANNETPP_SCENES,
    SEVENSCENES_SCENES,
    THRESH_FOR_REF_SELECTION,
)


class TestDefaults:
    def test_default_model_is_string(self):
        assert isinstance(DEFAULT_MODEL, str)
        assert len(DEFAULT_MODEL) > 0

    def test_default_export_dir_is_string(self):
        assert isinstance(DEFAULT_EXPORT_DIR, str)

    def test_default_gallery_dir_is_string(self):
        assert isinstance(DEFAULT_GALLERY_DIR, str)

    def test_default_gradio_dir_is_string(self):
        assert isinstance(DEFAULT_GRADIO_DIR, str)

    def test_thresh_for_ref_selection(self):
        assert isinstance(THRESH_FOR_REF_SELECTION, int)
        assert THRESH_FOR_REF_SELECTION > 0


class TestEvalConstants:
    def test_eval_ref_view_strategy(self):
        assert EVAL_REF_VIEW_STRATEGY in ["first", "saddle_balanced", "auto", "mid"]


class TestDatasetScenes:
    def test_dtu_scenes_non_empty(self):
        assert len(DTU_SCENES) > 0
        for scene in DTU_SCENES:
            assert scene.startswith("scan")

    def test_eth3d_scenes_non_empty(self):
        assert len(ETH3D_SCENES) > 0

    def test_eth3d_filter_keys_are_valid_scenes(self):
        for scene in ETH3D_FILTER_KEYS:
            assert scene in ETH3D_SCENES, f"{scene} in filter keys but not in scenes list"

    def test_sevenscenes_scenes(self):
        assert len(SEVENSCENES_SCENES) == 7
        assert "chess" in SEVENSCENES_SCENES

    def test_scannetpp_scenes(self):
        assert len(SCANNETPP_SCENES) > 0
