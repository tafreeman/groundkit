# Errors

groundkit's own error types all descend from `GroundkitError`, so one `except
GroundkitError` covers its configuration, ingestion, storage and retrieval failures.
Invalid arguments still raise `ValueError`, including Pydantic's `ValidationError`
when a model is built from bad fields.

The hierarchy follows the *fail closed* rule. An unconfigured provider raises
`ProviderNotConfiguredError` instead of falling back to another one, and a collection
whose embedding identity does not match the retriever's raises `IndexIdentityError`
instead of searching anyway. There is no cross-provider embedding fallback at all,
because vectors from two different models in one index corrupt it without raising
anything (SPEC.md §2).

::: groundkit.errors
