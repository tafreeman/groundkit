"""Golden-corpus synthesis + advisory-judge pass tests (``evals/synthesis_eval.py``).

This is the producer ``KNOWN_LIMITATIONS.md`` named as missing: before this
module existed, ``EvalReport.synthesis`` (``SynthesisReport``) was
"structure without a producer". These tests exercise
``run_synthesis_eval`` directly, bypassing ``run_eval``/the CLI entirely —
``tests/test_runner.py`` covers the ``run_eval`` wiring (stage selection,
``ConfigurationError`` when ``judge`` is given without ``chat``) and
``tests/test_cli.py`` covers ``--judge``'s argument validation. Splitting it
this way keeps each layer's tests from needing to drive the two below it.

``_SynthesisEvalScriptedChat`` is a module-local scripted ``ChatProtocol``
double, distinct from every other test module's own fake and from
``groundkit.providers.llm.ScriptedChatProvider`` (a production-facing type
this test suite never touches) — matching ``tests/test_echo.py`` and
``tests/test_synthesis.py``'s stated convention. Its script is a plain FIFO
queue: for a run with a judge, both the internal ``Synthesizer`` and the
injected ``FaithfulnessJudge`` are driven off the SAME chat instance,
matching exactly how ``groundkit.cli._cmd_eval`` constructs them (one
``chat``, reused). Async code under test is driven with ``asyncio.run()``
inside plain ``def`` test functions — pytest-asyncio is not a dependency of
this repo.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from groundkit.contracts import RetrievalResult
from groundkit.errors import ChatError
from groundkit.evals.synthesis_eval import (
    DEFAULT_SYNTHESIS_MAX_CONCURRENT,
    hash_prompt_template,
    run_synthesis_eval,
)
from groundkit.providers.judge import DEFAULT_JUDGE_PROMPT, FaithfulnessJudge
from groundkit.providers.llm import RedactingChat
from groundkit.providers.protocols import ChatProtocol
from groundkit.providers.redaction import RedactionConfig
from groundkit.providers.synthesis import DEFAULT_SYNTHESIS_PROMPT


class _SynthesisEvalScriptedChat:
    """FIFO-scripted ``ChatProtocol`` double: each call returns the next
    entry in ``script``, regardless of ``prompt``/``system``.

    Fails closed once exhausted (raises :class:`~groundkit.errors.ChatError`)
    rather than cycling, mirroring
    :class:`~groundkit.providers.llm.ScriptedChatProvider`'s own rule.
    """

    def __init__(
        self,
        script: list[str],
        *,
        provider: str = "synthesis-eval-scripted",
        model_name: str = "synthesis-eval-scripted-v1",
    ) -> None:
        self._script = list(script)
        self._index = 0
        self._provider = provider
        self._model_name = model_name
        self.calls: list[str] = []

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model_name

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append(prompt)
        if self._index >= len(self._script):
            raise ChatError(
                f"_SynthesisEvalScriptedChat's script exhausted after {len(self._script)} "
                "completion(s)"
            )
        text = self._script[self._index]
        self._index += 1
        return text


def _result(
    *,
    content: str = "quokkas are marsupials native to Western Australia",
    document_id: str = "doc-1",
    chunk_id: str = "chunk-1",
    source: str = "doc.txt",
) -> RetrievalResult:
    """A structurally valid RetrievalResult fixture."""
    return RetrievalResult(
        content=content,
        score=1.0,
        document_id=document_id,
        chunk_id=chunk_id,
        source=source,
        start_offset=0,
        end_offset=len(content),
    )


def _verdict_json(*, faithful: bool, unsupported_claims: list[str] | None = None) -> str:
    return json.dumps(
        {
            "faithful": faithful,
            "unsupported_claims": [] if unsupported_claims is None else unsupported_claims,
            "reasoning": "scripted verdict",
        }
    )


class TestOutcomeSplitWithoutJudge:
    """answered / abstained / rejected, no judge configured."""

    def test_three_way_split_counted_correctly(self) -> None:
        chat = _SynthesisEvalScriptedChat(
            [
                "the answer is here [1]",  # answered
                "I cannot answer this from the given sources",  # abstained
                "see [99] for details",  # rejected: marker out of range
            ]
        )
        query_results = [
            ("query-answered", [_result()]),
            ("query-abstained", [_result()]),
            ("query-rejected", [_result()]),
        ]

        report = asyncio.run(run_synthesis_eval(query_results, chat=chat, input_stage="bm25"))

        assert report.answered_count == 1
        assert report.abstained_count == 1
        assert report.rejected_count == 1

    def test_judge_fields_all_none_when_no_judge_given(self) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25")
        )

        assert report.judge_provider is None
        assert report.judge_model is None
        assert report.judge_prompt_hash is None
        assert report.judged_count is None
        assert report.faithful_count is None
        assert report.unfaithful_count is None
        assert report.judge_error_count is None

    def test_input_stage_and_identities_recorded_verbatim(self) -> None:
        chat = _SynthesisEvalScriptedChat(
            ["the answer is here [1]"], provider="my-provider", model_name="my-model"
        )
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="fusion")
        )

        assert report.input_stage == "fusion"
        assert report.synthesis_provider == "my-provider"
        assert report.synthesis_model == "my-model"

    def test_redacted_false_for_a_bare_chat(self) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25")
        )
        assert report.redacted is False

    def test_redacted_true_when_chat_is_wrapped_in_redacting_chat(self) -> None:
        inner = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        chat: ChatProtocol = RedactingChat(inner, RedactionConfig())
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25")
        )
        assert report.redacted is True


class TestPromptHashes:
    def test_synthesis_prompt_hash_matches_the_template_actually_used(self) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        template = DEFAULT_SYNTHESIS_PROMPT
        report = asyncio.run(
            run_synthesis_eval(
                [("q", [_result()])],
                chat=chat,
                input_stage="bm25",
                synthesis_prompt_template=template,
            )
        )
        assert report.synthesis_prompt_hash == hashlib.sha256(template.encode("utf-8")).hexdigest()

    def test_judge_prompt_hash_is_read_off_the_judge_not_a_caller_argument(self) -> None:
        """The judge's *own* template decides the hash.

        The earlier version of this test built the judge with the default
        template and passed that same default in, so it asserted only that two
        copies of one constant hash alike -- it could not have failed if the
        hash were computed from the caller's argument instead of the judge's
        real prompt. Building the judge with a non-default template is what
        makes the assertion mean anything.
        """
        custom = DEFAULT_JUDGE_PROMPT + "\n\nAnswer tersely."
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]", _verdict_json(faithful=True)])
        judge = FaithfulnessJudge(chat, prompt_template=custom)
        report = asyncio.run(
            run_synthesis_eval(
                [("q", [_result()])],
                chat=chat,
                input_stage="bm25",
                judge=judge,
            )
        )
        assert report.judge_prompt_hash == hashlib.sha256(custom.encode("utf-8")).hexdigest()
        assert (
            report.judge_prompt_hash
            != hashlib.sha256(DEFAULT_JUDGE_PROMPT.encode("utf-8")).hexdigest()
        )

    def test_judge_identity_is_the_judges_chat_not_the_synthesis_chat(self) -> None:
        """Judge provenance must survive a judge that uses a different provider.

        On the ``grk eval --judge`` path the synthesis chat and the judge's
        chat are the same object, which is exactly why reading provenance off
        the synthesis chat stayed correct in every test while being wrong in
        principle. Here they differ, so the two disagree unless the report
        reads the judge.
        """
        synth_chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        judge_chat = _SynthesisEvalScriptedChat(
            [_verdict_json(faithful=True)],
            provider="other-provider",
            model_name="other-model",
        )
        judge = FaithfulnessJudge(judge_chat)
        report = asyncio.run(
            run_synthesis_eval(
                [("q", [_result()])],
                chat=synth_chat,
                input_stage="bm25",
                judge=judge,
            )
        )
        assert report.judge_provider == "other-provider"
        assert report.judge_model == "other-model"
        assert report.synthesis_provider == synth_chat.provider
        assert report.judge_provider != report.synthesis_provider

    def test_hash_prompt_template_is_plain_sha256_hex(self) -> None:
        assert hash_prompt_template("hello") == hashlib.sha256(b"hello").hexdigest()


class TestJudgeTallies:
    """Judge verdicts and errors, driven through one shared scripted chat."""

    def test_judge_runs_over_answered_and_abstained_but_not_rejected(self) -> None:
        # Call order: query A's synth, then A's judge; query B's synth, then
        # B's judge; query C's synth only — C is rejected, so its judge call
        # never happens and the script must not provision one.
        chat = _SynthesisEvalScriptedChat(
            [
                "the answer is here [1]",  # A: answered
                _verdict_json(faithful=True),  # A's verdict
                "I cannot answer this from the given sources",  # B: abstained
                _verdict_json(faithful=False, unsupported_claims=["a claim"]),  # B's verdict
                "see [99] for details",  # C: rejected, never judged
            ]
        )
        judge = FaithfulnessJudge(chat)
        query_results = [
            ("query-a", [_result()]),
            ("query-b", [_result()]),
            ("query-c", [_result()]),
        ]

        report = asyncio.run(
            run_synthesis_eval(query_results, chat=chat, input_stage="bm25", judge=judge)
        )

        assert report.answered_count == 1
        assert report.abstained_count == 1
        assert report.rejected_count == 1
        assert report.judged_count == 2
        assert report.faithful_count == 1
        assert report.unfaithful_count == 1
        assert report.judge_error_count == 0
        # Exactly 5 calls made — proves C's judge call never fired.
        assert len(chat.calls) == 5

    def test_all_unfaithful_tallied_correctly(self) -> None:
        """Guards the direction the mixed-verdict cases cannot distinguish.

        A tally that counted judge *calls* rather than reading each verdict
        would pass every mixed case and fail only here, where the correct
        answer is that nothing is faithful.
        """
        chat = _SynthesisEvalScriptedChat(
            [
                "answer A",
                _verdict_json(faithful=False),
                "answer B",
                _verdict_json(faithful=False),
            ]
        )
        judge = FaithfulnessJudge(chat)
        query_results = [
            ("q1", [_result()]),
            ("q2", [_result()]),
        ]
        report = asyncio.run(
            run_synthesis_eval(query_results, chat=chat, input_stage="bm25", judge=judge)
        )
        assert report.faithful_count == 0
        assert report.unfaithful_count == 2
        assert report.judged_count == 2

    def test_judge_provider_and_model_identity_recorded(self) -> None:
        chat = _SynthesisEvalScriptedChat(
            ["the answer is here [1]", _verdict_json(faithful=True)],
            provider="judge-provider",
            model_name="judge-model",
        )
        judge = FaithfulnessJudge(chat)
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25", judge=judge)
        )
        assert report.judge_provider == "judge-provider"
        assert report.judge_model == "judge-model"

    def test_malformed_verdict_counted_as_judge_error_not_faithful_or_unfaithful(self) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]", "not valid json at all"])
        judge = FaithfulnessJudge(chat)
        report = asyncio.run(
            run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25", judge=judge)
        )
        assert report.judged_count == 1
        assert report.faithful_count == 0
        assert report.unfaithful_count == 0
        assert report.judge_error_count == 1

    def test_tallies_sum_to_judged_count(self) -> None:
        """The invariant SynthesisReport._validate_judge_fields itself enforces —
        exercised end to end here rather than only unit-tested on the schema.
        """
        chat = _SynthesisEvalScriptedChat(
            [
                "the answer is here [1]",
                _verdict_json(faithful=True),
                "the answer is here [1]",
                "not valid json",
            ]
        )
        judge = FaithfulnessJudge(chat)
        report = asyncio.run(
            run_synthesis_eval(
                [("q1", [_result()]), ("q2", [_result()])],
                chat=chat,
                input_stage="bm25",
                judge=judge,
            )
        )
        assert (
            report.faithful_count is not None
            and report.unfaithful_count is not None
            and report.judge_error_count is not None
        )
        total = report.faithful_count + report.unfaithful_count + report.judge_error_count
        assert total == report.judged_count


class TestChatErrorPropagation:
    """A genuine provider failure is never mistaken for a per-query outcome."""

    def test_chat_error_from_synthesis_propagates_unmodified(self) -> None:
        chat = _SynthesisEvalScriptedChat([])  # exhausted immediately
        with pytest.raises(ChatError):
            asyncio.run(run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25"))

    def test_chat_error_from_judge_propagates_unmodified(self) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])  # no scripted verdict
        judge = FaithfulnessJudge(chat)
        with pytest.raises(ChatError):
            asyncio.run(
                run_synthesis_eval([("q", [_result()])], chat=chat, input_stage="bm25", judge=judge)
            )


class _ConcurrencyTrackingChat:
    """Async chat double that yields and records peak in-flight concurrency."""

    def __init__(self, *, delay_seconds: float = 0.02) -> None:
        self._delay_seconds = delay_seconds
        self._in_flight = 0
        self.peak = 0
        self.calls = 0

    @property
    def provider(self) -> str:
        return "concurrency-tracker"

    @property
    def model_name(self) -> str:
        return "concurrency-tracker-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        self.calls += 1
        self._in_flight += 1
        self.peak = max(self.peak, self._in_flight)
        try:
            await asyncio.sleep(self._delay_seconds)
            if '"faithful"' in prompt:
                return _verdict_json(faithful=True)
            return "grounded answer [1]"
        finally:
            self._in_flight -= 1


class _PromptKeyedAsyncChat:
    """Async chat double keyed by query marker with staggered delays."""

    def __init__(
        self,
        synth_responses: dict[str, tuple[float, str]],
        judge_responses: dict[str, tuple[float, str]],
    ) -> None:
        self._synth_responses = synth_responses
        self._judge_responses = judge_responses

    @property
    def provider(self) -> str:
        return "prompt-keyed"

    @property
    def model_name(self) -> str:
        return "prompt-keyed-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        table = self._judge_responses if '"faithful"' in prompt else self._synth_responses
        for key, (delay, response) in table.items():
            if key in prompt:
                await asyncio.sleep(delay)
                return response
        raise ChatError(f"no scripted response for prompt: {prompt!r}")


class _SiblingTrackingErrorChat:
    """Async chat double where queries fail at different times alongside a slow sibling."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.finished: list[str] = []

    @property
    def provider(self) -> str:
        return "sibling-tracker"

    @property
    def model_name(self) -> str:
        return "sibling-tracker-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        if "query-0" in prompt:
            self.started.append("query-0")
            await asyncio.sleep(0.03)
            raise ChatError("error-from-query-0")
        if "query-1" in prompt:
            self.started.append("query-1")
            await asyncio.sleep(0)
            raise ChatError("error-from-query-1")
        if "query-2" in prompt:
            self.started.append("query-2")
            await asyncio.sleep(0.05)
            self.finished.append("query-2")
            return "sibling answer [1]"
        raise ChatError(f"unexpected prompt: {prompt!r}")


class TestBoundedConcurrency:
    """Bounded asyncio concurrency, validation, determinism, and sibling settling."""

    def test_default_max_concurrent_is_positive(self) -> None:
        assert DEFAULT_SYNTHESIS_MAX_CONCURRENT >= 1

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_invalid_max_concurrent_raises_value_error(self, bad_value: int) -> None:
        chat = _SynthesisEvalScriptedChat(["the answer is here [1]"])
        with pytest.raises(ValueError, match="max_concurrent"):
            asyncio.run(
                run_synthesis_eval(
                    [("q", [_result()])],
                    chat=chat,
                    input_stage="bm25",
                    max_concurrent=bad_value,
                )
            )
        assert chat.calls == []

    def test_peak_in_flight_concurrency_respects_max_concurrent(self) -> None:
        chat = _ConcurrencyTrackingChat(delay_seconds=0.02)
        judge = FaithfulnessJudge(chat)
        query_results = [(f"query-{i}", [_result()]) for i in range(8)]

        report = asyncio.run(
            run_synthesis_eval(
                query_results,
                chat=chat,
                input_stage="bm25",
                judge=judge,
                max_concurrent=3,
            )
        )

        assert chat.peak == 3
        assert report.answered_count == 8
        assert report.judged_count == 8
        assert report.faithful_count == 8

    def test_concurrent_tallies_match_serial_execution(self) -> None:
        synth_responses = {
            "q-ans-faith": (0.04, "grounded answer [1]"),
            "q-ans-unfaith": (0.01, "grounded answer [1]"),
            "q-abs-faith": (0.03, "I cannot answer from the provided sources"),
            "q-abs-jerr": (0.02, "I cannot answer from the provided sources"),
            "q-rej": (0.005, "invalid citation [99]"),
        }
        judge_responses = {
            "q-ans-faith": (0.02, _verdict_json(faithful=True)),
            "q-ans-unfaith": (0.03, _verdict_json(faithful=False, unsupported_claims=["x"])),
            "q-abs-faith": (0.01, _verdict_json(faithful=True)),
            "q-abs-jerr": (0.005, "not valid json"),
        }
        query_results = [(key, [_result()]) for key in synth_responses]

        serial_chat = _PromptKeyedAsyncChat(synth_responses, judge_responses)
        serial_report = asyncio.run(
            run_synthesis_eval(
                query_results,
                chat=serial_chat,
                input_stage="bm25",
                judge=FaithfulnessJudge(serial_chat),
                max_concurrent=1,
            )
        )

        concurrent_chat = _PromptKeyedAsyncChat(synth_responses, judge_responses)
        concurrent_report = asyncio.run(
            run_synthesis_eval(
                query_results,
                chat=concurrent_chat,
                input_stage="bm25",
                judge=FaithfulnessJudge(concurrent_chat),
                max_concurrent=4,
            )
        )

        assert concurrent_report == serial_report
        assert concurrent_report.answered_count == 2
        assert concurrent_report.abstained_count == 2
        assert concurrent_report.rejected_count == 1
        assert concurrent_report.judged_count == 4
        assert concurrent_report.faithful_count == 2
        assert concurrent_report.unfaithful_count == 1
        assert concurrent_report.judge_error_count == 1

    def test_chat_error_propagates_in_query_order_after_siblings_settle(self) -> None:
        chat = _SiblingTrackingErrorChat()
        query_results = [
            ("query-0", [_result()]),
            ("query-1", [_result()]),
            ("query-2", [_result()]),
        ]

        with pytest.raises(ChatError, match="error-from-query-0"):
            asyncio.run(
                run_synthesis_eval(
                    query_results,
                    chat=chat,
                    input_stage="bm25",
                    max_concurrent=3,
                )
            )

        assert set(chat.started) == {"query-0", "query-1", "query-2"}
        assert chat.finished == ["query-2"]
