"""Config tests: local-first defaults and fail-closed validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from groundkit.config import (
    DEFAULT_OLLAMA_BASE_URL,
    ChatConfig,
    ChunkingConfig,
    EmbeddingConfig,
    GroundkitConfig,
    IndexConfig,
    RetrievalConfig,
    resolve_chat_config,
    resolve_chunking_config,
    resolve_embedding_config,
)
from groundkit.errors import ConfigurationError


class TestChunkingConfig:
    def test_overlap_must_be_less_than_size(self) -> None:
        with pytest.raises(ValidationError, match="chunk_overlap"):
            ChunkingConfig(chunk_size=100, chunk_overlap=100)

    def test_unknown_keys_fail_closed(self) -> None:
        with pytest.raises(ValidationError):
            ChunkingConfig(chunk_sizes=512)  # type: ignore[call-arg]


class TestResolveChunkingConfig:
    def test_all_none_gives_defaults(self) -> None:
        resolved = resolve_chunking_config(chunk_size=None, chunk_overlap=None)
        assert resolved == ChunkingConfig()

    def test_chunk_size_override(self) -> None:
        resolved = resolve_chunking_config(chunk_size=1024, chunk_overlap=None)
        defaults = ChunkingConfig()
        assert resolved.chunk_size == 1024
        assert resolved.chunk_overlap == defaults.chunk_overlap
        assert resolved.separators == defaults.separators

    def test_chunk_overlap_override(self) -> None:
        resolved = resolve_chunking_config(chunk_size=None, chunk_overlap=128)
        defaults = ChunkingConfig()
        assert resolved.chunk_size == defaults.chunk_size
        assert resolved.chunk_overlap == 128

    def test_both_overrides_and_separators(self) -> None:
        resolved = resolve_chunking_config(
            chunk_size=800, chunk_overlap=80, separators=["\n\n", "\n", ""]
        )
        assert resolved == ChunkingConfig(
            chunk_size=800, chunk_overlap=80, separators=["\n\n", "\n", ""]
        )

    def test_invalid_chunk_size_translates_to_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="chunk_size") as excinfo:
            resolve_chunking_config(chunk_size=0, chunk_overlap=None)
        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_negative_chunk_overlap_translates_to_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="chunk_overlap") as excinfo:
            resolve_chunking_config(chunk_size=512, chunk_overlap=-1)
        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_overlap_gte_size_translates_to_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="chunk_overlap") as excinfo:
            resolve_chunking_config(chunk_size=128, chunk_overlap=128)
        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_small_chunk_size_with_default_overlap_fails_closed(self) -> None:
        with pytest.raises(ConfigurationError, match="chunk_overlap") as excinfo:
            resolve_chunking_config(chunk_size=32, chunk_overlap=None)
        assert isinstance(excinfo.value.__cause__, ValidationError)


class TestEmbeddingConfig:
    def test_local_first_defaults(self) -> None:
        c = EmbeddingConfig()
        assert c.provider == "ollama"
        assert c.model_name == "nomic-embed-text"
        assert c.base_url == DEFAULT_OLLAMA_BASE_URL

    def test_unrecognized_provider_rejected(self) -> None:
        with pytest.raises(ValidationError):
            EmbeddingConfig(provider="voyage")  # type: ignore[arg-type]

    def test_config_never_holds_a_key_value(self) -> None:
        with pytest.raises(ValidationError):
            EmbeddingConfig(api_key="sk-nope")  # type: ignore[call-arg]


class TestResolveEmbeddingConfig:
    """Tests for the promoted ``resolve_embedding_config`` (moved from ``cli.py``).

    This is a refactor, not a defect fix (SPEC.md §8): the behaviour under
    test already existed as the private ``cli._resolve_embedding_config``
    before the move, so these are new-surface tests over the promoted
    function rather than regression tests, and there is no unfixed-code
    state to show them failing against. What they prove is that the move
    preserved behaviour exactly -- the same thing the untouched existing
    suite (``TestEmbeddingConfig`` above, and ``tests/test_cli.py``'s
    embed-flag tests) already proves by continuing to pass unmodified.
    """

    def test_all_none_gives_defaults(self) -> None:
        resolved = resolve_embedding_config(
            provider=None, model_name=None, dimensions=None, base_url=None
        )
        assert resolved == EmbeddingConfig()

    def test_provider_override(self) -> None:
        resolved = resolve_embedding_config(
            provider="inmemory", model_name=None, dimensions=None, base_url=None
        )
        defaults = EmbeddingConfig()
        assert resolved.provider == "inmemory"
        assert resolved.model_name == defaults.model_name
        assert resolved.dimensions == defaults.dimensions
        assert resolved.base_url == defaults.base_url

    def test_model_name_override(self) -> None:
        resolved = resolve_embedding_config(
            provider=None, model_name="all-minilm", dimensions=None, base_url=None
        )
        defaults = EmbeddingConfig()
        assert resolved.model_name == "all-minilm"
        assert resolved.provider == defaults.provider
        assert resolved.dimensions == defaults.dimensions
        assert resolved.base_url == defaults.base_url

    def test_dimensions_override(self) -> None:
        resolved = resolve_embedding_config(
            provider=None, model_name=None, dimensions=384, base_url=None
        )
        defaults = EmbeddingConfig()
        assert resolved.dimensions == 384
        assert resolved.provider == defaults.provider
        assert resolved.model_name == defaults.model_name
        assert resolved.base_url == defaults.base_url

    def test_base_url_override(self) -> None:
        resolved = resolve_embedding_config(
            provider=None, model_name=None, dimensions=None, base_url="http://example:1234"
        )
        defaults = EmbeddingConfig()
        assert resolved.base_url == "http://example:1234"
        assert resolved.provider == defaults.provider
        assert resolved.model_name == defaults.model_name
        assert resolved.dimensions == defaults.dimensions

    def test_all_fields_override_together(self) -> None:
        resolved = resolve_embedding_config(
            provider="openai_compatible",
            model_name="text-embedding-3-small",
            dimensions=1536,
            base_url="https://api.example.com",
        )
        assert resolved == EmbeddingConfig(
            provider="openai_compatible",
            model_name="text-embedding-3-small",
            dimensions=1536,
            base_url="https://api.example.com",
        )

    def test_invalid_dimensions_translates_to_configuration_error(self) -> None:
        """A bad ``dimensions`` must raise ``ConfigurationError``, not ``ValidationError``.

        Untranslated, ``ValidationError`` is not a ``GroundkitError``, so
        ``cli.main``'s handler would never catch it and the command would
        exit on a raw pydantic traceback instead of a one-line ``error:``
        message.
        """
        with pytest.raises(ConfigurationError, match="dimensions") as excinfo:
            resolve_embedding_config(provider=None, model_name=None, dimensions=0, base_url=None)
        assert isinstance(excinfo.value.__cause__, ValidationError)


class TestResolveChatConfig:
    """Tests for ``resolve_chat_config`` -- the exact peer of
    ``resolve_embedding_config`` (its own docstring), ported from
    ``TestResolveEmbeddingConfig`` above field-for-field.
    ``timeout_seconds`` (added so a slow/CPU-only chat backend can widen its
    own timeout without a source edit -- see its override test below) is
    this resolver's equivalent of ``dimensions``'s ``gt=0`` bound.
    """

    def test_all_none_gives_defaults(self) -> None:
        resolved = resolve_chat_config(
            provider=None, model_name=None, base_url=None, api_key_env=None
        )
        assert resolved == ChatConfig()

    def test_provider_override(self) -> None:
        resolved = resolve_chat_config(
            provider="openai_compatible", model_name=None, base_url=None, api_key_env=None
        )
        defaults = ChatConfig()
        assert resolved.provider == "openai_compatible"
        assert resolved.model_name == defaults.model_name
        assert resolved.base_url == defaults.base_url
        assert resolved.api_key_env == defaults.api_key_env

    def test_model_name_override(self) -> None:
        resolved = resolve_chat_config(
            provider=None, model_name="llama3.2:1b", base_url=None, api_key_env=None
        )
        defaults = ChatConfig()
        assert resolved.model_name == "llama3.2:1b"
        assert resolved.provider == defaults.provider
        assert resolved.base_url == defaults.base_url
        assert resolved.api_key_env == defaults.api_key_env

    def test_base_url_override(self) -> None:
        resolved = resolve_chat_config(
            provider=None, model_name=None, base_url="http://example:1234", api_key_env=None
        )
        defaults = ChatConfig()
        assert resolved.base_url == "http://example:1234"
        assert resolved.provider == defaults.provider
        assert resolved.model_name == defaults.model_name
        assert resolved.api_key_env == defaults.api_key_env

    def test_api_key_env_override(self) -> None:
        resolved = resolve_chat_config(
            provider=None, model_name=None, base_url=None, api_key_env="MY_CHAT_KEY"
        )
        defaults = ChatConfig()
        assert resolved.api_key_env == "MY_CHAT_KEY"
        assert resolved.provider == defaults.provider
        assert resolved.model_name == defaults.model_name
        assert resolved.base_url == defaults.base_url

    def test_timeout_seconds_override(self) -> None:
        """A slow/CPU-only chat backend needs more than the 60s default (2026-09-07:
        groundkit's own ``eval-gated`` CI job failed with ``ReadTimeout`` at exactly
        that default against a CPU-only runner)."""
        resolved = resolve_chat_config(
            provider=None,
            model_name=None,
            base_url=None,
            api_key_env=None,
            timeout_seconds=180.0,
        )
        defaults = ChatConfig()
        assert resolved.timeout_seconds == 180.0
        assert resolved.provider == defaults.provider
        assert resolved.model_name == defaults.model_name
        assert resolved.base_url == defaults.base_url
        assert resolved.api_key_env == defaults.api_key_env

    def test_timeout_seconds_none_keeps_default(self) -> None:
        resolved = resolve_chat_config(
            provider=None, model_name=None, base_url=None, api_key_env=None, timeout_seconds=None
        )
        assert resolved.timeout_seconds == ChatConfig().timeout_seconds

    def test_all_fields_override_together(self) -> None:
        resolved = resolve_chat_config(
            provider="openai_compatible",
            model_name="gpt-4o-mini",
            base_url="https://api.example.com",
            api_key_env="MY_CHAT_KEY",
            timeout_seconds=120.0,
        )
        assert resolved == ChatConfig(
            provider="openai_compatible",
            model_name="gpt-4o-mini",
            base_url="https://api.example.com",
            api_key_env="MY_CHAT_KEY",
            timeout_seconds=120.0,
        )

    def test_invalid_provider_translates_to_configuration_error(self) -> None:
        """A bad ``provider`` must raise ``ConfigurationError``, not ``ValidationError``.

        The same translation ``resolve_embedding_config`` performs for a bad
        ``dimensions`` (see its own test's docstring): untranslated,
        ``ValidationError`` is not a ``GroundkitError``, so ``cli.main``'s
        handler would never catch it and the command would exit on a raw
        pydantic traceback instead of a one-line ``error:`` message.
        ``provider``'s ``Literal`` is exercised here rather than
        ``timeout_seconds``'s ``gt=0`` bound (covered by the test below)
        because argparse's own ``choices=`` blocks this value on the real
        CLI path, but ``resolve_chat_config`` is called directly here,
        bypassing that.
        """
        with pytest.raises(ConfigurationError, match="provider") as excinfo:
            resolve_chat_config(
                provider="voyage",  # type: ignore[arg-type]
                model_name=None,
                base_url=None,
                api_key_env=None,
            )
        assert isinstance(excinfo.value.__cause__, ValidationError)

    def test_invalid_timeout_seconds_translates_to_configuration_error(self) -> None:
        """A non-positive ``timeout_seconds`` must raise ``ConfigurationError``, not
        ``ValidationError`` -- the same translation the test above covers for
        ``provider``, exercised here through ``ChatConfig.timeout_seconds``'s own
        ``gt=0`` bound (``--chat-timeout-seconds`` carries no argparse-level bound,
        so this translation is this field's only fail-closed check on the CLI path).
        """
        with pytest.raises(ConfigurationError, match="timeout_seconds") as excinfo:
            resolve_chat_config(
                provider=None,
                model_name=None,
                base_url=None,
                api_key_env=None,
                timeout_seconds=0.0,
            )
        assert isinstance(excinfo.value.__cause__, ValidationError)


class TestRetrievalConfig:
    def test_threshold_off_is_explicit_none(self) -> None:
        assert RetrievalConfig().score_threshold is None

    def test_bm25_b_bounded(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalConfig(bm25_b=1.5)


class TestGroundkitConfig:
    def test_index_dir_is_required(self) -> None:
        with pytest.raises(ValidationError):
            GroundkitConfig()  # type: ignore[call-arg]

    def test_frozen(self) -> None:
        c = GroundkitConfig(index=IndexConfig(index_dir="idx"))
        with pytest.raises(ValidationError):
            c.retrieval = RetrievalConfig()
