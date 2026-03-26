"""Tests for depth_anything_3.specs module."""

import numpy as np
import torch

from depth_anything_3.specs import Gaussians, Prediction


class TestPrediction:
    def test_create_minimal(self):
        depth = np.random.rand(2, 64, 64).astype(np.float32)
        pred = Prediction(depth=depth, is_metric=1)
        assert pred.depth is depth
        assert pred.is_metric == 1

    def test_optional_fields_default_none(self):
        depth = np.zeros((1, 32, 32), dtype=np.float32)
        pred = Prediction(depth=depth, is_metric=0)
        assert pred.sky is None
        assert pred.conf is None
        assert pred.extrinsics is None
        assert pred.intrinsics is None
        assert pred.processed_images is None
        assert pred.gaussians is None
        assert pred.aux is None
        assert pred.scale_factor is None

    def test_all_fields(self):
        n, h, w = 3, 64, 64
        depth = np.random.rand(n, h, w).astype(np.float32)
        sky = np.random.rand(n, h, w).astype(np.float32)
        conf = np.random.rand(n, h, w).astype(np.float32)
        ext = np.random.rand(n, 4, 4).astype(np.float32)
        ixt = np.random.rand(n, 3, 3).astype(np.float32)
        imgs = np.random.randint(0, 255, (n, h, w, 3), dtype=np.uint8)

        pred = Prediction(
            depth=depth,
            is_metric=1,
            sky=sky,
            conf=conf,
            extrinsics=ext,
            intrinsics=ixt,
            processed_images=imgs,
            aux={"key": "value"},
            scale_factor=2.5,
        )
        assert pred.sky is sky
        assert pred.conf is conf
        assert pred.extrinsics is ext
        assert pred.intrinsics is ixt
        assert pred.processed_images is imgs
        assert pred.aux == {"key": "value"}
        assert pred.scale_factor == 2.5


class TestGaussians:
    def test_create(self):
        b, g = 1, 100
        means = torch.randn(b, g, 3)
        scales = torch.randn(b, g, 3)
        rotations = torch.randn(b, g, 4)
        harmonics = torch.randn(b, g, 3, 4)
        opacities = torch.randn(b, g)

        gs = Gaussians(
            means=means,
            scales=scales,
            rotations=rotations,
            harmonics=harmonics,
            opacities=opacities,
        )
        assert gs.means is means
        assert gs.scales is scales
        assert gs.rotations is rotations
        assert gs.harmonics is harmonics
        assert gs.opacities is opacities

    def test_shapes(self):
        b, g, d_sh = 2, 50, 9
        gs = Gaussians(
            means=torch.randn(b, g, 3),
            scales=torch.randn(b, g, 3),
            rotations=torch.randn(b, g, 4),
            harmonics=torch.randn(b, g, 3, d_sh),
            opacities=torch.randn(b, g, 1, d_sh),
        )
        assert gs.means.shape == (b, g, 3)
        assert gs.scales.shape == (b, g, 3)
        assert gs.rotations.shape == (b, g, 4)
        assert gs.harmonics.shape == (b, g, 3, d_sh)
        assert gs.opacities.shape == (b, g, 1, d_sh)
