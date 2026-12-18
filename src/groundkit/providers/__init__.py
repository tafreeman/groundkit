"""Provider boundary: embedding providers (Ollama default, OpenAI-compatible
opt-in), the chat/completion seam behind query rewrite and synthesis, and the
anonymization pass that runs before any text leaves the process (Phases 1/5).

Only the Protocol ports (:class:`ChatProtocol`, :class:`EmbeddingProtocol`) are
bound eagerly. The concrete clients and factories are resolved lazily on first
attribute access (PEP 562), so a core module importing
``groundkit.providers.protocols`` no longer executes the embedding and chat
client modules as a side effect of the package ``__init__``. Every previously
exported name still resolves: ``from groundkit.providers import OllamaChat``
works exactly as before. Type checkers read the concrete names from the
sibling ``__init__.pyi`` stub, which keeps them out of this module's imports.
"""

from __future__ import annotations

import importlib
from typing import Any, Final

from groundkit.providers.protocols import ChatProtocol, EmbeddingProtocol

#: Lazily resolved public name -> the submodule that defines it.
_LAZY: Final[dict[str, str]] = {
    "InMemoryEmbedder": "groundkit.providers.embeddings",
    "OllamaEmbedder": "groundkit.providers.embeddings",
    "OpenAICompatibleEmbedder": "groundkit.providers.embeddings",
    "build_embedder": "groundkit.providers.embeddings",
    "OllamaChat": "groundkit.providers.llm",
    "OpenAICompatChat": "groundkit.providers.llm",
    "RedactingChat": "groundkit.providers.llm",
    "ScriptedChatProvider": "groundkit.providers.llm",
    "build_chat": "groundkit.providers.llm",
}

__all__ = [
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
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})
