import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from digikala_assistant.llm.ollama import OllamaClient
from digikala_assistant.llm.types import Message, PermanentError, TransientError

REPLY = {
    "message": {"role": "assistant", "content": '{"ok": true}'},
    "prompt_eval_count": 12,
    "eval_count": 5,
}


@pytest.fixture
def server():
    state = {"status": 200, "reply": REPLY, "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            state["seen"].append(json.loads(self.rfile.read(length)))
            body = json.dumps(state["reply"]).encode("utf-8")
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", state
    httpd.shutdown()
    httpd.server_close()


def test_complete_sends_schema_and_maps_usage(server):
    url, state = server
    schema = {"type": "object"}
    client = OllamaClient("tiny", base_url=url, response_schema=schema)

    response = client.complete([Message("user", "سلام")], temperature=0.0, max_tokens=50)

    assert response.text == '{"ok": true}'
    assert response.model == "tiny"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 5)
    assert response.latency_s >= 0
    payload = state["seen"][0]
    assert payload["format"] == schema
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0.0, "num_predict": 50}
    assert payload["messages"] == [{"role": "user", "content": "سلام"}]


def test_json_mode_without_schema_requests_json(server):
    url, state = server
    OllamaClient("tiny", base_url=url).complete([Message("user", "x")], json_mode=True)
    assert state["seen"][0]["format"] == "json"


def test_server_errors_are_transient_and_client_errors_permanent(server):
    url, state = server
    client = OllamaClient("tiny", base_url=url)

    state["status"] = 500
    with pytest.raises(TransientError):
        client.complete([Message("user", "x")])

    state["status"] = 404
    with pytest.raises(PermanentError):
        client.complete([Message("user", "x")])


def test_unreachable_server_is_transient():
    client = OllamaClient("tiny", base_url="http://127.0.0.1:1", timeout=2.0)
    with pytest.raises(TransientError):
        client.complete([Message("user", "x")])


def test_reply_without_message_is_permanent(server):
    url, state = server
    state["reply"] = {"unexpected": True}
    with pytest.raises(PermanentError):
        OllamaClient("tiny", base_url=url).complete([Message("user", "x")])
