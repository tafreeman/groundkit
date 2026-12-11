# Eval harness

Most of the harness is reached through `grk eval`. The [eval harness
guide](../guides/evals.md) covers what it measures and how to reproduce any report it
writes.

The two modules below have no CLI verb and are called from Python. One *writes* a corpus,
which the read-only eval surface is not the place for. The other answers a question about
a report after the fact, not during a run.

## Significance

`significant` is decided by the percentile confidence interval, never by
`p_value_two_sided`; the two are computed independently. The p-value is a Monte Carlo
achieved significance level over the observed deltas, with a `(r + 1) / (B + 1)`
correction, so it has a floor and is never reported as exactly zero.

The unit of resampling is a query. Pairing is checked by query id, so a missing or
reordered query raises, and the generator is seeded per call so a result does not depend
on call order. See [Is a delta real?](../guides/evals.md#is-a-delta-real).

::: groundkit.evals.significance

## BEIR adaptation

Each adapted gold quote is the whole document text, because BEIR relevance is per document
and a groundkit judgment is a verbatim quote. A score over the adapted set is **not**
comparable to a published BEIR number; the guide's [warning on that
point](../guides/evals.md#running-the-harness-over-another-corpus) says why.

A BEIR corpus is an untrusted download. Every identifier that becomes part of a path is
validated as a single path component and containment-checked, and bad input is rejected
before anything is written.

::: groundkit.evals.beir
