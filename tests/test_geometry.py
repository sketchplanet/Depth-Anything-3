"""Tests for depth_anything_3.utils.geometry module."""

import numpy as np
import torch

from depth_anything_3.utils.geometry import (
    affine_inverse_np,
    as_homogeneous,
    homogenize_points,
    homogenize_vectors,
    map_pdf_to_opacity,
    mat_to_quat,
    quat_to_mat,
    sample_image_grid,
    standardize_quaternion,
    transpose_last_two_axes,
)


class TestAsHomogeneous:
    def test_4x4_tensor_passthrough(self):
        ext = torch.eye(4).unsqueeze(0)
        result = as_homogeneous(ext)
        assert result.shape == (1, 4, 4)
        assert torch.allclose(result, ext)

    def test_3x4_tensor_to_4x4(self):
        ext = torch.randn(2, 3, 4)
        result = as_homogeneous(ext)
        assert result.shape == (2, 4, 4)
        assert torch.allclose(result[:, :3, :], ext)
        assert result[0, 3, 3] == 1.0
        assert result[0, 3, 0] == 0.0

    def test_4x4_ndarray_passthrough(self):
        ext = np.eye(4).reshape(1, 4, 4)
        result = as_homogeneous(ext)
        assert result.shape == (1, 4, 4)
        np.testing.assert_array_equal(result, ext)

    def test_3x4_ndarray_to_4x4(self):
        ext = np.random.randn(2, 3, 4)
        result = as_homogeneous(ext)
        assert result.shape == (2, 4, 4)
        np.testing.assert_array_equal(result[:, :3, :], ext)
        assert result[0, 3, 3] == 1.0

    def test_invalid_shape_tensor(self):
        import pytest

        with pytest.raises(ValueError):
            as_homogeneous(torch.randn(2, 2))

    def test_invalid_shape_ndarray(self):
        import pytest

        with pytest.raises(ValueError):
            as_homogeneous(np.random.randn(2, 2))

    def test_invalid_type(self):
        import pytest

        with pytest.raises(TypeError):
            as_homogeneous([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    def test_batched_3x4(self):
        ext = torch.randn(3, 5, 3, 4)
        result = as_homogeneous(ext)
        assert result.shape == (3, 5, 4, 4)


class TestTransposeLastTwoAxes:
    def test_2d(self):
        arr = np.array([[1, 2, 3], [4, 5, 6]])
        result = transpose_last_two_axes(arr)
        np.testing.assert_array_equal(result, arr.T)

    def test_3d(self):
        arr = np.random.randn(2, 3, 4)
        result = transpose_last_two_axes(arr)
        assert result.shape == (2, 4, 3)

    def test_1d_passthrough(self):
        arr = np.array([1, 2, 3])
        result = transpose_last_two_axes(arr)
        np.testing.assert_array_equal(result, arr)


class TestAffineInverseNp:
    def test_identity(self):
        A = np.eye(4).reshape(1, 4, 4)
        result = affine_inverse_np(A)
        np.testing.assert_allclose(result, A, atol=1e-10)

    def test_translation_only(self):
        A = np.eye(4).reshape(1, 4, 4)
        A[0, 0, 3] = 5.0
        A[0, 1, 3] = 3.0
        A[0, 2, 3] = -1.0
        result = affine_inverse_np(A)
        np.testing.assert_allclose(result[0, 0, 3], -5.0, atol=1e-10)
        np.testing.assert_allclose(result[0, 1, 3], -3.0, atol=1e-10)
        np.testing.assert_allclose(result[0, 2, 3], 1.0, atol=1e-10)

    def test_inverse_composition_is_identity(self):
        A = np.eye(4)
        theta = np.pi / 4
        A[:3, :3] = np.array(
            [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
        )
        A[:3, 3] = [1, 2, 3]
        A = A.reshape(1, 4, 4)
        A_inv = affine_inverse_np(A)
        product = A[0] @ A_inv[0]
        np.testing.assert_allclose(product, np.eye(4), atol=1e-10)


class TestQuatToMat:
    def test_identity_quaternion(self):
        quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        mat = quat_to_mat(quat)
        expected = torch.eye(3).unsqueeze(0)
        assert torch.allclose(mat, expected, atol=1e-6)

    def test_90_degree_z_rotation(self):
        angle = torch.tensor(torch.pi / 2)
        quat = torch.tensor([[0.0, 0.0, torch.sin(angle / 2), torch.cos(angle / 2)]])
        mat = quat_to_mat(quat)
        expected = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        assert torch.allclose(mat, expected, atol=1e-5)

    def test_output_shape(self):
        quat = torch.randn(5, 4)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        mat = quat_to_mat(quat)
        assert mat.shape == (5, 3, 3)

    def test_batched(self):
        quat = torch.randn(3, 7, 4)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        mat = quat_to_mat(quat)
        assert mat.shape == (3, 7, 3, 3)


class TestMatToQuat:
    def test_identity_matrix(self):
        mat = torch.eye(3).unsqueeze(0)
        quat = mat_to_quat(mat)
        assert quat.shape == (1, 4)
        reconstructed = quat_to_mat(quat)
        assert torch.allclose(reconstructed, mat, atol=1e-5)

    def test_roundtrip(self):
        quat_orig = torch.randn(10, 4)
        quat_orig = quat_orig / quat_orig.norm(dim=-1, keepdim=True)
        mat = quat_to_mat(quat_orig)
        quat_recovered = mat_to_quat(mat)
        mat_recovered = quat_to_mat(quat_recovered)
        assert torch.allclose(mat, mat_recovered, atol=1e-5)

    def test_invalid_shape(self):
        import pytest

        with pytest.raises(ValueError):
            mat_to_quat(torch.randn(2, 4))


class TestStandardizeQuaternion:
    def test_positive_real_unchanged(self):
        quat = torch.tensor([[0.1, 0.2, 0.3, 0.5]])
        result = standardize_quaternion(quat)
        assert torch.allclose(result, quat)

    def test_negative_real_flipped(self):
        quat = torch.tensor([[0.1, 0.2, 0.3, -0.5]])
        result = standardize_quaternion(quat)
        expected = torch.tensor([[-0.1, -0.2, -0.3, 0.5]])
        assert torch.allclose(result, expected)


class TestHomogenizePoints:
    def test_basic(self):
        points = torch.tensor([[1.0, 2.0, 3.0]])
        result = homogenize_points(points)
        expected = torch.tensor([[1.0, 2.0, 3.0, 1.0]])
        assert torch.allclose(result, expected)

    def test_2d_points(self):
        points = torch.tensor([[1.0, 2.0]])
        result = homogenize_points(points)
        assert result.shape == (1, 3)
        assert result[0, 2] == 1.0


class TestHomogenizeVectors:
    def test_basic(self):
        vectors = torch.tensor([[1.0, 2.0, 3.0]])
        result = homogenize_vectors(vectors)
        expected = torch.tensor([[1.0, 2.0, 3.0, 0.0]])
        assert torch.allclose(result, expected)


class TestSampleImageGrid:
    def test_shape(self):
        coords, indices = sample_image_grid((4, 6))
        assert coords.shape == (4, 6, 2)
        assert indices.shape == (4, 6, 2)

    def test_coordinates_range(self):
        coords, _ = sample_image_grid((10, 10))
        assert coords.min() > 0
        assert coords.max() < 1

    def test_indices_values(self):
        _, indices = sample_image_grid((3, 4))
        assert indices[0, 0, 0] == 0
        assert indices[0, 0, 1] == 0
        assert indices[2, 3, 0] == 2
        assert indices[2, 3, 1] == 3


class TestMapPdfToOpacity:
    def test_basic(self):
        pdf = torch.tensor([0.0, 0.5, 1.0])
        result = map_pdf_to_opacity(pdf)
        assert result.shape == pdf.shape

    def test_zero_pdf(self):
        result = map_pdf_to_opacity(torch.tensor([0.0]))
        assert result.item() == 0.0

    def test_one_pdf(self):
        result = map_pdf_to_opacity(torch.tensor([1.0]))
        assert abs(result.item() - 1.0) < 1e-6

    def test_with_opacity_mapping(self):
        pdf = torch.tensor([0.5])
        mapping = {"initial": 0.0, "final": 2.0, "warm_up": 100}
        result = map_pdf_to_opacity(pdf, global_step=50, opacity_mapping=mapping)
        assert result.shape == (1,)
