import asyncio
import json

import pytest
from pydantic import BaseModel

from ragscope.config import JudgeConfig, ModelConfig
from ragscope.judge import Judge
from ragscope.tracing import trace
from ragscope.types import RagscopeError


class Verdict(BaseModel):
    reason: str
    verdict: int


GOOD = json.dumps({"reason": "clear", "verdict": 1})


def openai_judge(stub, **extra):
    model = ModelConfig(provider="openai", model="judge/model", base_url=stub.url, **extra)
    return Judge(JudgeConfig(llm=model, embedding=model))


def ask(judge):
    """Returns the answer (or the error) and the span of the call."""

    async def go():
        try:
            return await judge.ask("Is it good?", Verdict)
        except RagscopeError as error:
            return error
        finally:
            await judge.close()

    with trace("q") as t:
        result = asyncio.run(go())
    return result, t.spans[1]


def test_answer_is_parsed_and_the_call_is_traced(openai_stub):
    openai_stub.content = GOOD
    answer, call = ask(openai_judge(openai_stub, price={"input_per_1m": 1.0, "output_per_1m": 10.0}))
    assert (answer.reason, answer.verdict) == ("clear", 1)
    assert (call.kind, call.model, call.input_tokens, call.output_tokens) == ("llm", "judge/model", 100, 20)
    assert call.cost_usd == pytest.approx(0.0003)


def test_cost_reported_by_the_provider_is_used(openai_stub):
    openai_stub.content = GOOD
    openai_stub.usage["cost"] = 0.002
    _, call = ask(openai_judge(openai_stub))
    assert call.cost_usd == pytest.approx(0.002)


def test_retry_after_a_broken_answer_counts_both_calls(openai_stub):
    openai_stub.contents = ["not json", GOOD]
    openai_stub.usage["cost"] = 0.002
    answer, call = ask(openai_judge(openai_stub))
    assert answer.verdict == 1
    assert (call.input_tokens, call.cost_usd) == (200, pytest.approx(0.004))


def test_judge_that_never_returns_json_is_a_short_error_with_known_usage(openai_stub):
    openai_stub.content = "never json"
    error, call = ask(openai_judge(openai_stub))
    assert "judge/model" in str(error) and "Verdict" in str(error)
    assert len(str(error)) < 300
    assert call.input_tokens == 100 * len(openai_stub.requests)


def test_refused_key_is_a_short_error(openai_stub):
    openai_stub.status = 401
    error, _ = ask(openai_judge(openai_stub))
    assert "judge/model" in str(error) and "401" in str(error)
    assert len(openai_stub.requests) == 1


def test_judge_gets_room_for_long_answers(openai_stub):
    openai_stub.content = GOOD
    ask(openai_judge(openai_stub))
    assert openai_stub.requests[0]["body"]["max_tokens"] == 8192


def test_sampling_settings_are_sent_only_when_configured(openai_stub):
    """RAGAS always sends temperature and top_p, but many current models refuse them."""
    openai_stub.content = GOOD
    ask(openai_judge(openai_stub))
    ask(openai_judge(openai_stub, temperature=0))
    default, configured = (r["body"] for r in openai_stub.requests)
    assert "temperature" not in default and "top_p" not in default
    assert configured["temperature"] == 0 and "top_p" not in configured


def test_fake_judge_explains_that_it_does_not_know_a_question_type():
    fake = ModelConfig(provider="fake")
    error, _ = ask(Judge(JudgeConfig(llm=fake, embedding=fake)))
    assert "fake judge" in str(error) and "Verdict" in str(error)


def test_ragas_usage_reporting_is_off_unless_the_user_turns_it_on(monkeypatch):
    import os

    fake = ModelConfig(provider="fake")
    monkeypatch.delenv("RAGAS_DO_NOT_TRACK")
    Judge(JudgeConfig(llm=fake, embedding=fake))
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "false")
    Judge(JudgeConfig(llm=fake, embedding=fake))
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "false"
