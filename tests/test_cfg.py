"""Tests for depth_anything_3.cfg module."""

import os
import tempfile

import pytest
from omegaconf import DictConfig, ListConfig, OmegaConf

from depth_anything_3.cfg import (
    create_object,
    import_item,
    load_config,
    resolve_inheritance,
    resolve_recursive,
    to_dict_recursive,
)


class TestImportItem:
    def test_import_builtin(self):
        result = import_item("os.path", "join")
        assert result is os.path.join

    def test_import_class(self):
        result = import_item("collections", "OrderedDict")
        from collections import OrderedDict

        assert result is OrderedDict

    def test_import_nonexistent_raises(self):
        with pytest.raises(ModuleNotFoundError):
            import_item("nonexistent.module", "Foo")

    def test_import_nonexistent_attr_raises(self):
        with pytest.raises(AttributeError):
            import_item("os.path", "nonexistent_function")


class TestLoadConfig:
    def test_load_yaml_file(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write("key: value\nnested:\n  a: 1\n  b: 2\n")
            f.flush()
            path = f.name

        try:
            config = load_config(path)
            assert config.key == "value"
            assert config.nested.a == 1
            assert config.nested.b == 2
        finally:
            os.unlink(path)

    def test_load_with_argv_overrides(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write("key: value\ncount: 5\n")
            f.flush()
            path = f.name

        try:
            config = load_config(path, argv=["count=10"])
            assert config.count == 10
            assert config.key == "value"
        finally:
            os.unlink(path)

    def test_load_known_model_config(self):
        from depth_anything_3.registry import MODEL_REGISTRY

        if "da3-large" in MODEL_REGISTRY:
            config = load_config(MODEL_REGISTRY["da3-large"])
            assert config is not None


class TestResolveInheritance:
    def test_no_inheritance(self):
        config = OmegaConf.create({"key": "value"})
        result = resolve_inheritance(config)
        assert result.key == "value"

    def test_list_config_passthrough(self):
        config = OmegaConf.create([1, 2, 3])
        result = resolve_inheritance(config)
        assert list(result) == [1, 2, 3]

    def test_with_inheritance(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write("parent_key: parent_value\nshared: from_parent\n")
            f.flush()
            parent_path = f.name

        try:
            config = OmegaConf.create(
                {"__inherit__": parent_path, "child_key": "child_value", "shared": "from_child"}
            )
            result = resolve_inheritance(config)
            assert result.parent_key == "parent_value"
            assert result.child_key == "child_value"
            assert result.shared == "from_child"
        finally:
            os.unlink(parent_path)


class TestResolveRecursive:
    def test_identity_resolver(self):
        config = OmegaConf.create({"a": 1, "b": {"c": 2}})
        result = resolve_recursive(config, lambda x: x)
        assert result.a == 1
        assert result.b.c == 2

    def test_with_list(self):
        config = OmegaConf.create([{"a": 1}, {"b": 2}])
        result = resolve_recursive(config, lambda x: x)
        assert result[0].a == 1
        assert result[1].b == 2


class TestCreateObject:
    def test_as_params(self):
        config = OmegaConf.create(
            {
                "__object__": {
                    "path": "collections",
                    "name": "OrderedDict",
                    "args": "as_params",
                }
            }
        )
        result = create_object(config)
        from collections import OrderedDict

        assert isinstance(result, OrderedDict)

    def test_unknown_args_type_raises(self):
        config = OmegaConf.create(
            {
                "__object__": {
                    "path": "collections",
                    "name": "OrderedDict",
                    "args": "invalid_type",
                }
            }
        )
        with pytest.raises(NotImplementedError, match="Unknown args type"):
            create_object(config)


class TestToDictRecursive:
    def test_simple_dict(self):
        config = OmegaConf.create({"a": 1, "b": "two"})
        result = to_dict_recursive(config)
        assert isinstance(result, dict)
        assert result == {"a": 1, "b": "two"}

    def test_nested_dict(self):
        config = OmegaConf.create({"outer": {"inner": 42}})
        result = to_dict_recursive(config)
        assert result == {"outer": {"inner": 42}}

    def test_list_config(self):
        config = OmegaConf.create([1, 2, 3])
        result = to_dict_recursive(config)
        assert isinstance(result, list)
        assert result == [1, 2, 3]

    def test_mixed_nested(self):
        config = OmegaConf.create({"items": [{"name": "a"}, {"name": "b"}]})
        result = to_dict_recursive(config)
        assert result == {"items": [{"name": "a"}, {"name": "b"}]}

    def test_scalar_passthrough(self):
        assert to_dict_recursive(42) == 42
        assert to_dict_recursive("hello") == "hello"
        assert to_dict_recursive(None) is None
