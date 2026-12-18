"""``groundkit.providers`` stays import-compatible after thinning to the ports.

The package ``__init__`` binds only the Protocol ports eagerly; concrete clients
resolve through a PEP 562 ``__getattr__``. These tests pin that every name the
barrel exported before still imports, that ``__all__``/``dir()`` list them, and
that importing the ports alone no longer pulls in the concrete client modules.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import groundkit.providers as providers

_PREVIOUS_PUBLIC_NAMES = (
    "ChatProtocol",
    "EmbeddingProtocol",
    "InMemoryEmbedder",
    "OllamaChat",
    "OllamaEmbedder",
    "OpenAICompatChat",
    "OpenAICompatibleEmbedder",
    "RedactingChat",
    "ScriptedChatProvider",
    "build_chat",
    "build_embedder",
)

_DEFINING_MODULE = {
    "InMemoryEmbedder": "groundkit.providers.embeddings",
    "OllamaEmbedder": "groundkit.providers.embeddings",
    "OpenAICompatibleEmbedder": "groundkit.providers.embeddings",
    "build_embedder": "groundkit.providers.embeddings",
    "OllamaChat": "groundkit.providers.llm",
    "OpenAICompatChat": "groundkit.providers.llm",
    "RedactingChat": "groundkit.providers.llm",
    "ScriptedChatProvider": "groundkit.providers.llm",
    "build_chat": "groundkit.providers.llm",
    "ChatProtocol": "groundkit.providers.protocols",
    "EmbeddingProtocol": "groundkit.providers.protocols",
}


@pytest.mark.parametrize("name", _PREVIOUS_PUBLIC_NAMES)
def test_every_previous_public_name_still_imports(name: str) -> None:
    resolved = getattr(providers, name)
    defining = importlib.import_module(_DEFINING_MODULE[name])
    assert resolved is getattr(defining, name)


def test_all_and_dir_list_every_previous_name() -> None:
    assert set(_PREVIOUS_PUBLIC_NAMES) <= set(providers.__all__)
    assert set(_PREVIOUS_PUBLIC_NAMES) <= set(dir(providers))


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        providers.NoSuchProvider  # type: ignore[attr-defined]  # noqa: B018


def test_importing_ports_does_not_load_concrete_clients() -> None:
    code = (
        "import sys\n"
        "import groundkit.providers.protocols\n"
        "bad = [m for m in ('groundkit.providers.embeddings', 'groundkit.providers.llm')"
        " if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
