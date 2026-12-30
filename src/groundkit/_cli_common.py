"""Argument helpers shared by the ``grk`` commands and the serve composition root.

Lives apart from :mod:`groundkit.cli` and :mod:`groundkit.serve` because both need
it and ``cli`` imports ``serve``: keeping these here avoids an import cycle. The
``--embed-*`` flag set, its resolution into an :class:`~groundkit.config.EmbeddingConfig`,
and the pinned LanceDB layout are single-sourced here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from groundkit.config import EmbeddingConfig, resolve_embedding_config
from groundkit.errors import ConfigurationError
from groundkit.retrieval.rerank import DEFAULT_RERANK_MODEL, CrossEncoderReranker

#: ``--embed-*`` flags shared by ``ingest --dense`` and ``search --mode
#: {dense,hybrid}``, and the ``argparse.Namespace`` attribute each maps to.
EMBED_FLAG_ATTRS: tuple[str, ...] = (
    "embed_provider",
    "embed_model",
    "embed_dimensions",
    "embed_base_url",
)


def embed_flags_supplied(args: argparse.Namespace) -> bool:
    """True if any ``--embed-*`` flag was explicitly supplied."""
    return any(getattr(args, attr) is not None for attr in EMBED_FLAG_ATTRS)


def resolve_embedding_args(args: argparse.Namespace) -> EmbeddingConfig:
    """Unpack ``--embed-*`` flags from ``args`` and delegate to the promoted resolver.

    See :func:`groundkit.config.resolve_embedding_config` for the defaulting
    rule, the ``ValidationError`` -> ``ConfigurationError`` translation, and
    why passing ``args.embed_*`` straight through here type-checks under
    ``mypy --strict`` with no ``cast``: ``argparse.Namespace`` attributes are
    typed ``Any``, which is assignable to that function's typed keyword
    parameters.

    Raises:
        ConfigurationError: A supplied ``--embed-*`` value violates an
            :class:`~groundkit.config.EmbeddingConfig` invariant.
    """
    return resolve_embedding_config(
        provider=args.embed_provider,
        model_name=args.embed_model,
        dimensions=args.embed_dimensions,
        base_url=args.embed_base_url,
    )


def dense_store_path(index_dir: Path, collection: str) -> Path:
    """The pinned LanceDB layout: ``<index-dir>/<collection>.lance``.

    A directory, sibling of ``<collection>.sqlite3``, opened with the default
    table name. One function rather than the expression repeated at each of
    the three places that need it — ``ingest --dense``, the read lifecycle
    below, and ``serve``'s per-collection factory — because it is a layout
    every one of them must agree on: two callers disagreeing would not fail,
    they would search vectors that join against no chunk id in the SQLite
    they were paired with, which is the silently-thin-result class
    :data:`~groundkit.runtime.CollectionVectorStoreFactory` describes.

    Callers are responsible for having validated ``collection`` first — this
    interpolates it into a path and checks nothing.
    """
    return index_dir / f"{collection}.lance"


def validate_rerank_args(
    args: argparse.Namespace,
    *,
    reason: str = "without --rerank there is no reranker for it to configure",
) -> None:
    """Fail closed when ``--rerank-model`` is supplied without ``--rerank``.

    Args:
        args: Parsed CLI namespace containing ``rerank`` and ``rerank_model``.
        reason: Trailing clause appended after ``"--rerank-model requires --rerank; "``.

    Raises:
        ConfigurationError: ``args.rerank_model`` was supplied while ``args.rerank``
            is false.
    """
    if not args.rerank and args.rerank_model is not None:
        raise ConfigurationError(f"--rerank-model requires --rerank; {reason}")


def build_reranker_from_args(
    args: argparse.Namespace,
    *,
    reason: str = "without --rerank there is no reranker for it to configure",
) -> CrossEncoderReranker | None:
    """Validate ``--rerank`` / ``--rerank-model`` and construct a reranker when enabled.

    Constructing :class:`~groundkit.retrieval.rerank.CrossEncoderReranker` is
    lazy and never imports ``torch`` or ``sentence_transformers``; model loading
    happens on the first :meth:`~CrossEncoderReranker.rerank` call.

    Returns:
        A :class:`~groundkit.retrieval.rerank.CrossEncoderReranker` configured
        with ``args.rerank_model`` (defaulting to :data:`DEFAULT_RERANK_MODEL`)
        when ``args.rerank`` is true, otherwise ``None``.

    Raises:
        ConfigurationError: ``--rerank-model`` was supplied without ``--rerank``.
    """
    validate_rerank_args(args, reason=reason)
    if not args.rerank:
        return None
    return CrossEncoderReranker(args.rerank_model or DEFAULT_RERANK_MODEL)
