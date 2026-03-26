"""Tests for depth_anything_3.cli module (detect_input_type and constants)."""

import os

from depth_anything_3.cli import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, detect_input_type


class TestImageExtensions:
    def test_common_image_formats(self):
        for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
            assert ext in IMAGE_EXTENSIONS

    def test_tiff_formats(self):
        assert ".tiff" in IMAGE_EXTENSIONS
        assert ".tif" in IMAGE_EXTENSIONS


class TestVideoExtensions:
    def test_common_video_formats(self):
        for ext in [".mp4", ".avi", ".mov", ".mkv"]:
            assert ext in VIDEO_EXTENSIONS

    def test_additional_formats(self):
        for ext in [".flv", ".wmv", ".webm", ".m4v"]:
            assert ext in VIDEO_EXTENSIONS


class TestDetectInputType:
    def test_nonexistent_path(self):
        assert detect_input_type("/nonexistent/path/foo.png") == "unknown"

    def test_single_image(self, tmp_image_file):
        assert detect_input_type(tmp_image_file) == "image"

    def test_image_extensions(self, tmp_dir):
        for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"]:
            path = os.path.join(tmp_dir, f"test{ext}")
            with open(path, "wb") as f:
                f.write(b"\x00" * 10)
            assert detect_input_type(path) == "image", f"Failed for extension {ext}"

    def test_video_file(self, tmp_video_file):
        assert detect_input_type(tmp_video_file) == "video"

    def test_video_extensions(self, tmp_dir):
        for ext in [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".m4v"]:
            path = os.path.join(tmp_dir, f"test{ext}")
            with open(path, "wb") as f:
                f.write(b"\x00" * 10)
            assert detect_input_type(path) == "video", f"Failed for extension {ext}"

    def test_unknown_file_type(self, tmp_dir):
        path = os.path.join(tmp_dir, "test.xyz")
        with open(path, "w") as f:
            f.write("data")
        assert detect_input_type(path) == "unknown"

    def test_directory_with_images(self, tmp_images_dir):
        assert detect_input_type(tmp_images_dir) == "images"

    def test_colmap_directory(self, tmp_colmap_dir):
        assert detect_input_type(tmp_colmap_dir) == "colmap"

    def test_empty_directory(self, tmp_dir):
        empty = os.path.join(tmp_dir, "empty")
        os.makedirs(empty)
        assert detect_input_type(empty) == "unknown"

    def test_directory_with_non_image_files(self, tmp_dir):
        misc_dir = os.path.join(tmp_dir, "misc")
        os.makedirs(misc_dir)
        with open(os.path.join(misc_dir, "data.txt"), "w") as f:
            f.write("text")
        with open(os.path.join(misc_dir, "config.json"), "w") as f:
            f.write("{}")
        assert detect_input_type(misc_dir) == "unknown"
