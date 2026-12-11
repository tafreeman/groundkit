# Configuration

groundkit's configuration objects are typed, frozen and fail-closed, so an unknown key
raises an error at construction time, and there is no lenient mode.

API keys are never stored as configuration values. Instead, `EmbeddingConfig` carries
the *name* of the environment variable to read at call time, which means a key cannot
end up in a configuration dump, a log line or an index manifest (SPEC.md §7).

!!! warning "`base_url` decides where your text goes, not `provider`"

    `EmbeddingConfig.base_url` is unconstrained operator input. Pointing the `ollama`
    provider at a remote host sends full document text over the network while the config
    still reads as local. See [The LLM boundary](../architecture/llm-boundary.md).

::: groundkit.config
