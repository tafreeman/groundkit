# Errors

Every failure groundkit raises descends from `GroundkitError`, so a caller can catch the
whole surface without catching `Exception`.

The hierarchy is the *fail closed* principle made concrete. An unconfigured provider
raises `ProviderNotConfiguredError` instead of falling back to another. A collection
whose embedding identity does not match the retriever's raises `IndexIdentityError`
instead of searching anyway. There is no cross-provider embedding fallback at all, because
mixed semantic spaces corrupt an index silently (SPEC.md §2).

::: groundkit.errors
