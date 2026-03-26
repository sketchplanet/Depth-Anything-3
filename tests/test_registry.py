"""Tests for depth_anything_3.registry module."""

from collections import OrderedDict
from pathlib import Path

from depth_anything_3.registry import MODEL_REGISTRY, get_all_models


class TestGetAllModels:
    def test_returns_ordered_dict(self):
        result = get_all_models()
        assert isinstance(result, OrderedDict)

    def test_non_empty(self):
        result = get_all_models()
        assert len(result) > 0, "Should find at least one model config"

    def test_keys_are_strings(self):
        result = get_all_models()
        for key in result:
            assert isinstance(key, str)

    def test_values_are_yaml_paths(self):
        result = get_all_models()
        for name, path in result.items():
            assert isinstance(path, str)
            assert path.endswith(".yaml"), f"Path for {name} should end with .yaml"
            assert Path(path).exists(), f"Config file should exist: {path}"

    def test_sorted_by_name(self):
        result = get_all_models()
        names = list(result.keys())
        assert names == sorted(names), "Model names should be sorted alphabetically"

    def test_known_models_present(self):
        result = get_all_models()
        assert "da3-large" in result, "da3-large should be in registry"

    def test_no_yaml_extension_in_keys(self):
        result = get_all_models()
        for key in result:
            assert not key.endswith(".yaml"), f"Key {key} should not include .yaml extension"


class TestModelRegistry:
    def test_global_registry_is_ordered_dict(self):
        assert isinstance(MODEL_REGISTRY, OrderedDict)

    def test_global_registry_matches_function(self):
        fresh = get_all_models()
        assert list(MODEL_REGISTRY.keys()) == list(fresh.keys())
