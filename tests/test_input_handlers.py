"""Tests for depth_anything_3.services.input_handlers module."""

import os

import pytest
import typer

from depth_anything_3.services.input_handlers import (
    ImageHandler,
    ImagesHandler,
    InputHandler,
    parse_export_feat,
)


class TestParseExportFeat:
    def test_empty_string(self):
        assert parse_export_feat("") == []

    def test_single_index(self):
        assert parse_export_feat("0") == [0]

    def test_multiple_indices(self):
        assert parse_export_feat("0,1,2") == [0, 1, 2]

    def test_whitespace_handling(self):
        assert parse_export_feat(" 0 , 1 , 2 ") == [0, 1, 2]

    def test_large_indices(self):
        assert parse_export_feat("10,20,30") == [10, 20, 30]

    def test_invalid_format_raises(self):
        with pytest.raises(typer.BadParameter):
            parse_export_feat("a,b,c")

    def test_mixed_invalid_raises(self):
        with pytest.raises(typer.BadParameter):
            parse_export_feat("0,abc,2")

    def test_trailing_comma(self):
        result = parse_export_feat("1,2,")
        assert result == [1, 2]


class TestInputHandler:
    def test_validate_existing_path(self, tmp_image_file):
        result = InputHandler.validate_path(tmp_image_file)
        assert result == tmp_image_file

    def test_validate_nonexistent_path(self):
        with pytest.raises(typer.BadParameter):
            InputHandler.validate_path("/nonexistent/path/file.txt")

    def test_handle_export_dir_creates_new(self, tmp_dir):
        new_dir = os.path.join(tmp_dir, "new_export")
        result = InputHandler.handle_export_dir(new_dir)
        assert result == new_dir
        assert os.path.isdir(new_dir)

    def test_handle_export_dir_auto_cleanup(self, tmp_dir):
        export_dir = os.path.join(tmp_dir, "export")
        os.makedirs(export_dir)
        sentinel = os.path.join(export_dir, "old_file.txt")
        with open(sentinel, "w") as f:
            f.write("old")

        result = InputHandler.handle_export_dir(export_dir, auto_cleanup=True)
        assert result == export_dir
        assert os.path.isdir(export_dir)
        assert not os.path.exists(sentinel)


class TestImageHandler:
    def test_process_valid_image(self, tmp_image_file):
        result = ImageHandler.process(tmp_image_file)
        assert result == [tmp_image_file]

    def test_process_nonexistent_image(self):
        with pytest.raises(typer.BadParameter):
            ImageHandler.process("/nonexistent/image.png")


class TestImagesHandler:
    def test_process_valid_directory(self, tmp_images_dir):
        result = ImagesHandler.process(tmp_images_dir, "png")
        assert len(result) == 3
        for path in result:
            assert path.endswith(".png")

    def test_process_sorted_output(self, tmp_images_dir):
        result = ImagesHandler.process(tmp_images_dir, "png")
        assert result == sorted(result)

    def test_process_nonexistent_directory(self):
        with pytest.raises(typer.BadParameter):
            ImagesHandler.process("/nonexistent/dir", "png")

    def test_process_no_matching_files(self, tmp_dir):
        empty = os.path.join(tmp_dir, "no_images")
        os.makedirs(empty)
        with open(os.path.join(empty, "data.txt"), "w") as f:
            f.write("text")
        with pytest.raises(typer.BadParameter, match="No image files found"):
            ImagesHandler.process(empty, "png")

    def test_process_multiple_extensions(self, tmp_images_dir):
        import shutil

        jpg_path = os.path.join(tmp_images_dir, "extra.jpg")
        shutil.copy(
            os.path.join(tmp_images_dir, "img_000.png"),
            jpg_path,
        )
        result = ImagesHandler.process(tmp_images_dir, "png,jpg")
        assert len(result) == 4
