"""Type stub for :mod:`groundkit.providers`.

The runtime ``__init__`` binds only the Protocol ports and resolves the concrete
clients lazily (PEP 562). This stub gives type checkers the real names without
an import in the runtime module, so static readers see the package as ports-only.
"""

from groundkit.providers.embeddings import InMemoryEmbedder as InMemoryEmbedder
from groundkit.providers.embeddings import OllamaEmbedder as OllamaEmbedder
from groundkit.providers.embeddings import OpenAICompatibleEmbedder as OpenAICompatibleEmbedder
from groundkit.providers.embeddings import build_embedder as build_embedder
from groundkit.providers.llm import OllamaChat as OllamaChat
from groundkit.providers.llm import OpenAICompatChat as OpenAICompatChat
from groundkit.providers.llm import RedactingChat as RedactingChat
from groundkit.providers.llm import ScriptedChatProvider as ScriptedChatProvider
from groundkit.providers.llm import build_chat as build_chat
from groundkit.providers.protocols import ChatProtocol as ChatProtocol
from groundkit.providers.protocols import EmbeddingProtocol as EmbeddingProtocol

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
