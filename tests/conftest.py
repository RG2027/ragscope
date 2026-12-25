"""Shared fixtures. The whole suite runs offline, without an API key."""

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType

import pytest

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Remove real credentials and refuse every connection that leaves this machine."""
    # Away from the repo, so a developer's real .env file is never loaded.
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")

    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        if isinstance(address, tuple) and address[0] not in LOCAL_HOSTS:
            raise AssertionError(f"Test tried to reach the network: {address[0]}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


class OpenAIStub:
    """A local server that speaks the OpenAI format and remembers what it was asked."""

    def __init__(self):
        self.requests = []
        self.content = "Stub answer."
        self.contents = []  # answers to give first, one per chat call
        self.status = 200
        self.usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "auth": self.headers["Authorization"], "body": body})
                payload = json.dumps(stub.reply(self.path, body)).encode()
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def reply(self, path, body):
        if path.endswith("/embeddings"):
            data = [
                {"object": "embedding", "index": i, "embedding": [float(i), 1.0]}
                for i in range(len(body["input"]))
            ]
            # Reversed on purpose: clients must order by index.
            reply = {"object": "list", "model": body["model"], "data": data[::-1]}
        else:
            content = self.contents.pop(0) if self.contents else self.content
            message = {"role": "assistant", "content": content}
            reply = {
                "id": "stub-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }
        if self.usage is not None:
            reply["usage"] = self.usage
        return reply


@pytest.fixture
def openai_stub(monkeypatch):
    stub = OpenAIStub()
    thread = threading.Thread(target=stub.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    yield stub
    stub.server.shutdown()
    stub.server.server_close()


@pytest.fixture
def fake_fastembed(monkeypatch):
    """Stands in for fastembed, which would download a model. Returns the models that were loaded."""
    loaded = []

    class TextEmbedding:
        def __init__(self, model_name):
            loaded.append(("embedding", model_name))

        def embed(self, documents):
            return (Vector([float(len(text)), 1.0]) for text in documents)

        def token_count(self, texts):
            return sum(len(text.split()) for text in texts)

    class Vector(list):
        def tolist(self):
            return list(self)

    class TextCrossEncoder:
        def __init__(self, model_name):
            loaded.append(("reranker", model_name))

        def rerank(self, query, documents):
            return (float(position) for position, _ in enumerate(documents))

    main, cross = ModuleType("fastembed"), ModuleType("fastembed.rerank.cross_encoder")
    main.TextEmbedding, cross.TextCrossEncoder = TextEmbedding, TextCrossEncoder
    monkeypatch.setitem(sys.modules, "fastembed", main)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", ModuleType("fastembed.rerank"))
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", cross)
    return loaded
