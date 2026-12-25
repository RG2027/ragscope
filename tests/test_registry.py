import pytest

from ragscope import registry
from ragscope.types import RagscopeError


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(
        registry, "_plugins", {kind: dict(names) for kind, names in registry._plugins.items()}
    )


def test_plugin_files_are_found_automatically():
    assert "recursive" in registry.available("chunker")
    assert "vector" in registry.available("retriever")


def test_registered_class_can_be_created_with_params(clean_registry):
    @registry.register("chunker", "every-n")
    class EveryN:
        def __init__(self, n):
            self.n = n

    assert registry.create("chunker", "every-n", n=3).n == 3


def test_unknown_name_lists_the_available_ones():
    with pytest.raises(RagscopeError, match="nope.*recursive"):
        registry.create("chunker", "nope")


def test_wrong_param_names_the_plugin_and_the_param():
    with pytest.raises(RagscopeError, match="recursive.*chunk_sise"):
        registry.create("chunker", "recursive", chunk_sise=100)


def test_the_same_name_cannot_be_registered_twice(clean_registry):
    with pytest.raises(RagscopeError, match="already"):

        @registry.register("chunker", "recursive")
        class Other:
            pass
