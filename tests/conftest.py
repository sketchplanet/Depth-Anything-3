import os
import tempfile

import pytest


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def tmp_image_file(tmp_dir):
    """Create a minimal valid PNG file for testing."""
    import struct
    import zlib

    path = os.path.join(tmp_dir, "test.png")
    width, height = 2, 2

    def create_png(w, h):
        def chunk(chunk_type, data):
            c = chunk_type + data
            crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
            return struct.pack(">I", len(data)) + c + crc

        header = b"\x89PNG\r\n\x1a\n"
        ihdr_data = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        ihdr = chunk(b"IHDR", ihdr_data)
        raw_data = b""
        for _ in range(h):
            raw_data += b"\x00" + b"\xff\x00\x00" * w
        compressed = zlib.compress(raw_data)
        idat = chunk(b"IDAT", compressed)
        iend = chunk(b"IEND", b"")
        return header + ihdr + idat + iend

    with open(path, "wb") as f:
        f.write(create_png(width, height))
    return path


@pytest.fixture
def tmp_video_file(tmp_dir):
    """Create a minimal test video file path (extension only, no real video)."""
    path = os.path.join(tmp_dir, "test.mp4")
    with open(path, "wb") as f:
        f.write(b"\x00" * 100)
    return path


@pytest.fixture
def tmp_images_dir(tmp_dir, tmp_image_file):
    """Create a directory with multiple test images."""
    import shutil

    images_dir = os.path.join(tmp_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    for i in range(3):
        shutil.copy(tmp_image_file, os.path.join(images_dir, f"img_{i:03d}.png"))
    return images_dir


@pytest.fixture
def tmp_colmap_dir(tmp_dir, tmp_images_dir):
    """Create a minimal COLMAP-like directory structure."""
    import shutil

    colmap_dir = os.path.join(tmp_dir, "colmap_project")
    os.makedirs(colmap_dir, exist_ok=True)
    images_dest = os.path.join(colmap_dir, "images")
    shutil.copytree(tmp_images_dir, images_dest)
    sparse_dir = os.path.join(colmap_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)
    return colmap_dir
