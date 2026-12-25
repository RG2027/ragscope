import pytest

from ragscope.config import ModelConfig
from ragscope.llm import build_embedder, build_llm
from ragscope.tracing import trace
from ragscope.types import RagscopeError


def openai_config(stub, **extra):
    return ModelConfig(provider="openai", model="some/model", base_url=stub.url, **extra)


def test_chat_uses_the_configured_url_key_and_model(openai_stub):
    assert build_llm(openai_config(openai_stub)).complete("Hello?") == "Stub answer."
    request = openai_stub.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer test-key"
    assert request["body"]["model"] == "some/model"
    assert request["body"]["messages"] == [{"role": "user", "content": "Hello?"}]


def test_temperature_is_sent_only_when_configured(openai_stub):
    build_llm(openai_config(openai_stub)).complete("a")
    build_llm(openai_config(openai_stub, temperature=0)).complete("b")
    assert "temperature" not in openai_stub.requests[0]["body"]
    assert openai_stub.requests[1]["body"]["temperature"] == 0


def test_chat_records_tokens_and_cost_from_the_configured_price(openai_stub):
    llm = build_llm(openai_config(openai_stub, price={"input_per_1m": 1.0, "output_per_1m": 10.0}))
    with trace("q") as t:
        llm.complete("Hello?")
    call = t.spans[1]
    assert (call.kind, call.model) == ("llm", "some/model")
    assert (call.input_tokens, call.output_tokens) == (100, 20)
    assert call.cost_usd == pytest.approx(0.0003)


def test_chat_uses_the_cost_reported_by_the_provider(openai_stub):
    openai_stub.usage["cost"] = 0.0042
    with trace("q") as t:
        build_llm(openai_config(openai_stub)).complete("Hello?")
    assert t.spans[1].cost_usd == pytest.approx(0.0042)


def test_provider_without_usage_leaves_tokens_and_cost_unknown(openai_stub):
    openai_stub.usage = None
    with trace("q") as t:
        build_llm(openai_config(openai_stub)).complete("Hello?")
    assert (t.spans[1].input_tokens, t.spans[1].cost_usd) == (None, None)


def test_empty_answer_is_an_error(openai_stub):
    openai_stub.content = ""
    with pytest.raises(RagscopeError, match="empty answer"):
        build_llm(openai_config(openai_stub)).complete("Hello?")


def test_embeddings_keep_the_input_order_and_record_tokens(openai_stub):
    embedder = build_embedder(openai_config(openai_stub, price={"input_per_1m": 1.0}))
    with trace("setup") as t:
        vectors = embedder.embed(["a", "b", "c"])
    assert vectors == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    assert openai_stub.requests[0]["body"]["input"] == ["a", "b", "c"]
    assert (t.spans[1].kind, t.spans[1].input_tokens) == ("embedding", 100)
    assert t.spans[1].cost_usd == pytest.approx(0.0001)


def test_many_texts_are_sent_in_batches(openai_stub):
    vectors = build_embedder(openai_config(openai_stub)).embed([str(i) for i in range(150)])
    assert len(vectors) == 150
    assert [len(r["body"]["input"]) for r in openai_stub.requests] == [64, 64, 22]


def test_base_url_can_come_from_the_environment(openai_stub, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", openai_stub.url)
    build_llm(ModelConfig(provider="openai", model="m")).complete("Hello?")
    assert len(openai_stub.requests) == 1


def test_empty_base_url_in_env_file_means_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    llm = build_llm(ModelConfig(provider="openai", model="m"))
    assert llm.base_url == "https://api.openai.com/v1"


@pytest.mark.parametrize("build", [build_llm, build_embedder])
def test_missing_key_names_the_variable(build):
    with pytest.raises(RagscopeError, match="MY_KEY"):
        build(ModelConfig(provider="openai", model="m", api_key_env="MY_KEY"))


def test_fake_llm_answers_from_the_context():
    prompt = "Context:\nTea is hot. Shipping takes three days.\n\nQuestion: How long does shipping take?"
    with trace("q") as t:
        answer = build_llm(ModelConfig(provider="fake")).complete(prompt)
    assert answer == "Shipping takes three days."
    assert t.spans[1].cost_usd == 0.0
    assert t.spans[1].input_tokens > 0


def test_fake_embeddings_are_stable_and_reflect_shared_words():
    embedder = build_embedder(ModelConfig(provider="fake"))
    coffee, coffee_again, question, other = embedder.embed(
        ["fresh coffee beans", "fresh coffee beans", "are the coffee beans fresh", "reset your password"]
    )

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert coffee == coffee_again
    assert dot(coffee, question) > dot(coffee, other)


def test_fake_embedding_of_text_without_words_is_not_a_zero_vector():
    [vector] = build_embedder(ModelConfig(provider="fake")).embed(["???"])
    assert any(vector)


@pytest.mark.parametrize(
    "call", [lambda c: build_llm(c).complete("a"), lambda c: build_embedder(c).embed(["a"])]
)
def test_provider_error_is_a_clear_error(openai_stub, call):
    openai_stub.status = 401
    with pytest.raises(RagscopeError, match="some/model.*401"):
        call(openai_config(openai_stub))


def test_local_embeddings_are_free_and_report_tokens(fake_fastembed):
    embedder = build_embedder(ModelConfig(provider="local", model="some/model"))
    with trace("setup") as t:
        assert embedder.embed(["a b c", "de"]) == [[5.0, 1.0], [2.0, 1.0]]
    call = t.spans[1]
    assert (call.kind, call.model, call.input_tokens, call.cost_usd) == ("embedding", "some/model", 4, 0.0)
    assert fake_fastembed == [("embedding", "some/model")]


def test_there_is_no_local_chat_model():
    with pytest.raises(RagscopeError, match="local.*embedding"):
        build_llm(ModelConfig(provider="local", model="m"))
