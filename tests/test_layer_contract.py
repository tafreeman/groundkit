"""Enforce the package layers from ``.archify/analysis.config.json``.

The config is the single source of the layer map: Archify reads it for the
architecture view, and this test reads it to fail CI when an import points
upward. Dependencies point downward only::

    cli -> service, answer-evals, providers, core, kernel
    service -> core, kernel
    answer-evals -> providers, core, kernel
    providers -> kernel
    core -> kernel
    kernel -> (nothing)

Every ``import`` anywhere in the AST counts, including ones inside
``if TYPE_CHECKING:`` blocks and function bodies, and so does every parent
package ``__init__.py`` that an import executes at runtime. A name that
``groundkit.providers`` loads lazily also counts as its defining submodule,
whether it is imported or read as an attribute. Complements
``test_deterministic_core.py``, which expresses per-module rules (for example
"providers.protocols yes, providers.llm no") that a layer glob cannot.

Prove it bites: make ``providers/query_rewrite.py`` import ``MAX_QUERY_LEN``
from ``groundkit.retrieval.search`` and this test fails.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_CONFIG = _REPO / ".archify" / "analysis.config.json"
_SRC = _REPO / "src"
_PACKAGE = "groundkit"
_SOURCE_SUFFIXES = (".py", ".pyi")
_EXTRA_ROOTS = ("evals", "scripts")
_LAZY_PACKAGE = "groundkit.providers"
# Read from the runtime module: the ``.pyi`` stub that type checkers see has no ``_LAZY``.
_LAZY: dict[str, str] = vars(importlib.import_module(_LAZY_PACKAGE))["_LAZY"]


@dataclass(frozen=True)
class _Rule:
    allow: frozenset[str]
    reason: str


def _glob_to_regex(glob: str) -> re.Pattern[str]:
    """Translate a POSIX glob (``**`` crosses ``/``, ``*`` and ``?`` do not)."""
    out: list[str] = []
    i = 0
    while i < len(glob):
        ch = glob[i]
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    return re.compile("".join(out) + r"\Z")


@cache
def _config() -> dict[str, object]:
    loaded: dict[str, object] = json.loads(_CONFIG.read_text(encoding="utf-8"))
    return loaded


def _layers() -> list[tuple[str, list[re.Pattern[str]]]]:
    boundaries = _config()["boundaries"]
    assert isinstance(boundaries, dict)
    return [
        (name, [_glob_to_regex(g) for g in globs]) for name, globs in boundaries["layers"].items()
    ]


def _rules() -> dict[str, _Rule]:
    boundaries = _config()["boundaries"]
    assert isinstance(boundaries, dict)
    return {r["from"]: _Rule(frozenset(r["allow"]), r["reason"]) for r in boundaries["rules"]}


def _layer_of(rel: str, layers: list[tuple[str, list[re.Pattern[str]]]]) -> str | None:
    for name, patterns in layers:
        if any(p.match(rel) for p in patterns):
            return name
    return None


def _source_files() -> list[str]:
    """POSIX repo-relative paths of every file the contract covers."""
    roots = [_SRC / _PACKAGE, *(_REPO / r for r in _EXTRA_ROOTS)]
    files: list[str] = []
    for root in roots:
        for path in root.rglob("*"):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            if path.suffix == ".py" or (root == _SRC / _PACKAGE and path.suffix == ".pyi"):
                files.append(path.relative_to(_REPO).as_posix())
    return sorted(files)


def _module_file(module: str) -> str | None:
    """Repo-relative path of the file that defines ``module``, if it is ours."""
    base = module.replace(".", "/")
    for suffix in _SOURCE_SUFFIXES:
        if (_SRC / f"{base}{suffix}").is_file():
            return f"src/{base}{suffix}"
    for suffix in _SOURCE_SUFFIXES:
        if (_SRC / base / f"__init__{suffix}").is_file():
            return f"src/{base}/__init__{suffix}"
    return None


def _runtime_inits(module: str) -> list[str]:
    """Parent-package ``__init__.py`` files that importing ``module`` executes."""
    parts = module.split(".")
    found = []
    for n in range(1, len(parts) + 1):
        init = f"src/{'/'.join(parts[:n])}/__init__.py"
        if (_REPO / init).is_file():
            found.append(init)
    return found


def _importer_package(rel: str) -> list[str] | None:
    """Dotted package parts of a file under ``src/``, for relative imports."""
    if not rel.startswith("src/"):
        return None
    parts = rel[len("src/") :].split("/")
    return parts[:-1]


def _lazy_modules(package: str, name: str) -> list[str]:
    """Modules that define the lazy export ``name`` of ``package`` (``*`` for all).

    ``groundkit.providers`` resolves some names in ``__getattr__``, so an import
    of one executes a submodule that no import statement spells out. The table is
    the package's own ``_LAZY``, so a new export is covered without edits here.
    """
    lazy = _LAZY if package == _LAZY_PACKAGE else {}
    if name == "*":
        return sorted(set(lazy.values()))
    return [lazy[name]] if name in lazy else []


def _lazy_attribute_reads(tree: ast.AST, bound: dict[str, set[str]]) -> list[tuple[int, str]]:
    """(line, module) for lazy exports read as attributes, ``providers.OllamaChat``.

    ``bound`` maps each name to every dotted path an import in the file binds it
    to. Scope is not tracked, so a read counts if any of those paths is lazy:
    reusing an alias can only refuse more, never less.
    """
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        parts = [node.attr]
        value = node.value
        while isinstance(value, ast.Attribute):
            parts.insert(0, value.attr)
            value = value.value
        if not isinstance(value, ast.Name) or value.id not in bound:
            continue
        for path in sorted(bound[value.id]):
            package = ".".join([path, *parts[:-1]])
            found.extend((node.lineno, m) for m in _lazy_modules(package, parts[-1]))
    return found


def _imported_modules(rel: str, tree: ast.AST) -> list[tuple[int, str]]:
    """(line, absolute dotted module) for every groundkit import in the tree."""
    package = _importer_package(rel)
    found: list[tuple[int, str]] = []
    bound: defaultdict[str, set[str]] = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, a.name) for a in node.names)
            for a in node.names:
                top = a.name.split(".")[0]
                bound[a.asname or top].add(a.name if a.asname else top)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if package is None:
                    continue
                keep = len(package) - (node.level - 1)
                if keep < 0:
                    continue
                prefix = package[:keep]
                base = ".".join([*prefix, *([node.module] if node.module else [])])
            else:
                base = node.module or ""
            if not base:
                continue
            found.append((node.lineno, base))
            found.extend((node.lineno, f"{base}.{a.name}") for a in node.names if a.name != "*")
            found.extend((node.lineno, m) for a in node.names for m in _lazy_modules(base, a.name))
            for a in node.names:
                bound[a.asname or a.name].add(f"{base}.{a.name}")
    found.extend(_lazy_attribute_reads(tree, bound))
    return [(ln, m) for ln, m in found if m == _PACKAGE or m.startswith(f"{_PACKAGE}.")]


def _targets(module: str) -> list[str]:
    """Files an import of ``module`` touches: the module plus runtime parent inits.

    ``from a.b import c`` yields both ``a.b`` and ``a.b.c``; ``a.b.c`` only counts
    as a file when it exists, so a plain name import resolves to ``a/b/__init__``.
    """
    files = _runtime_inits(module)
    own = _module_file(module)
    if own is not None and own not in files:
        files.append(own)
    return files


def _file_violations(rel: str, src_layer: str, tree: ast.AST) -> list[str]:
    """Every upward import in one file, given the layer the file belongs to."""
    layers = _layers()
    rule = _rules()[src_layer]
    violations: list[str] = []
    seen: set[tuple[int, str]] = set()
    for line, module in _imported_modules(rel, tree):
        for target in _targets(module):
            if target == rel or (line, target) in seen:
                continue
            seen.add((line, target))
            dst_layer = _layer_of(target, layers)
            if dst_layer is None or dst_layer == src_layer or dst_layer in rule.allow:
                continue
            violations.append(
                f"{rel}:{line} imports {module} ({src_layer} -> {dst_layer}): {rule.reason}"
                f" [resolved to {target}]"
            )
    return violations


@cache
def _violations() -> tuple[list[str], list[str]]:
    layers = _layers()
    unmatched: list[str] = []
    violations: list[str] = []
    for rel in _source_files():
        src_layer = _layer_of(rel, layers)
        if src_layer is None:
            unmatched.append(rel)
            continue
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"), filename=rel)
        violations.extend(_file_violations(rel, src_layer, tree))
    return unmatched, violations


def test_modules_and_layers_are_identical() -> None:
    config = _config()
    groups = config["modules"]["groups"]  # type: ignore[index]
    layers = config["boundaries"]["layers"]  # type: ignore[index]
    assert groups == layers


def test_every_layer_has_a_rule() -> None:
    assert set(_rules()) == {name for name, _ in _layers()}


def test_every_source_file_belongs_to_a_layer() -> None:
    unmatched, _ = _violations()
    assert not unmatched, "files matching no layer in .archify/analysis.config.json:\n" + "\n".join(
        unmatched
    )


def test_imports_point_downward_only() -> None:
    _, violations = _violations()
    assert not violations, "layer violations:\n" + "\n".join(violations)


def test_glob_matching_semantics() -> None:
    deep = _glob_to_regex("src/groundkit/utils/**")
    assert deep.match("src/groundkit/utils/a/b.py")
    assert not deep.match("src/groundkit/utilsx/a.py")
    flat = _glob_to_regex("src/groundkit/*.py")
    assert flat.match("src/groundkit/cli.py")
    assert not flat.match("src/groundkit/service/api.py")


def test_resolver_counts_parent_init_and_submodule() -> None:
    assert "src/groundkit/providers/__init__.py" in _targets("groundkit.providers.protocols")
    assert _module_file("groundkit.retrieval.search") == "src/groundkit/retrieval/search.py"
    assert _module_file("groundkit.retrieval.nope") is None


_PROBES = [
    ("src/groundkit/retrieval/probe.py", "core"),
    ("src/groundkit/service/probe.py", "service"),
]

_LAZY_SPELLINGS = [
    "from groundkit.providers import {name}",
    "from groundkit.providers import {name} as alias",
    "from ..providers import {name}",
    "from groundkit.providers import *",
    "import groundkit.providers\ngroundkit.providers.{name}",
    "import groundkit.providers as p\np.{name}",
    "import groundkit\ngroundkit.providers.{name}",
    "from groundkit import providers\nproviders.{name}",
    "from .. import providers as p\np.{name}",
]


def _probe(rel: str, layer: str, source: str) -> list[str]:
    return _file_violations(rel, layer, ast.parse(source))


@pytest.mark.parametrize(("rel", "layer"), _PROBES)
@pytest.mark.parametrize("spelling", _LAZY_SPELLINGS)
def test_lazy_provider_export_is_refused(spelling: str, rel: str, layer: str) -> None:
    found = _probe(rel, layer, spelling.format(name="OllamaChat"))
    assert any("src/groundkit/providers/llm.py" in v for v in found), found


@pytest.mark.parametrize("name", sorted(_LAZY))
def test_every_lazy_export_is_counted_as_its_defining_module(name: str) -> None:
    found = _probe(*_PROBES[0], f"from groundkit.providers import {name}")
    defining = _module_file(_LAZY[name])
    assert any(f"[resolved to {defining}]" in v for v in found), found


@pytest.mark.parametrize(("rel", "layer"), _PROBES)
# A star import takes the lazy names too, so it has no allowed form.
@pytest.mark.parametrize("spelling", [s for s in _LAZY_SPELLINGS if not s.endswith("*")])
def test_eager_protocol_stays_allowed(spelling: str, rel: str, layer: str) -> None:
    assert _probe(rel, layer, spelling.format(name="ChatProtocol")) == []


_LAZY_IMPORT = "def f():\n    import groundkit.providers as p\n    p.OllamaChat\n"
_OTHER_IMPORT = "def g():\n    import pathlib as p\n    p.Path\n"
_OTHER_FROM_IMPORT = "def g():\n    from os import path as p\n    p.sep\n"


@pytest.mark.parametrize(
    "source",
    [
        _LAZY_IMPORT + _OTHER_IMPORT,
        _OTHER_IMPORT + _LAZY_IMPORT,
        _LAZY_IMPORT + _OTHER_FROM_IMPORT,
        _OTHER_FROM_IMPORT + _LAZY_IMPORT,
    ],
)
def test_a_reused_alias_does_not_hide_a_lazy_read(source: str) -> None:
    found = _probe(*_PROBES[0], source)
    assert any("src/groundkit/providers/llm.py" in v for v in found), found
