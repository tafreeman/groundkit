# Errors

Every exception groundkit raises descends from `GroundkitError`, so you can catch the
whole surface without catching `Exception`.

The hierarchy follows the *fail closed* rule. An unconfigured provider raises
`ProviderNotConfiguredError` instead of falling back to another one, and a collection
whose embedding identity does not match the retriever's raises `IndexIdentityError`
instead of searching anyway. There is no cross-provider embedding fallback at all,
because vectors from two different models in one index corrupt it without raising
anything (SPEC.md §2).

::: groundkit.errors
