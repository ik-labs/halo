"""Tests for the chat client against a stand-in HTTP server on this machine."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fairplay.chat import ChatError, ContextFull, OpenAICompatibleChat
from fairplay.match import BASH_TOOL


class Endpoint:
    """Serves ``answers`` in order, as (status, body) pairs, and keeps what it was sent."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, self.headers["Authorization"], body))
                status, answer = outer.answers.pop(0)
                payload = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                return

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def tool_reply(finish_reason="tool_calls"):
    call = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    usage = {"prompt_tokens": 12, "completion_tokens": 5}
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": usage}


@pytest.fixture
def no_waiting(monkeypatch):
    monkeypatch.setattr("fairplay.chat.time.sleep", lambda seconds: None)


def test_request_shape_and_a_tool_call_reply_without_text(no_waiting):
    endpoint = Endpoint([(200, tool_reply())])
    try:
        chat = OpenAICompatibleChat(base_url=endpoint.url + "/", api_key="test-key", model="m", temperature=0.3)
        message = chat.complete([{"role": "user", "content": "hi"}], [BASH_TOOL])
    finally:
        endpoint.close()
    path, authorization, body = endpoint.requests[0]
    assert path == "/v1/chat/completions" and authorization == "Bearer test-key"
    assert body["model"] == "m" and body["temperature"] == 0.3 and body["tools"] == [BASH_TOOL]
    assert message["content"] is None and message["tool_calls"][0]["function"]["name"] == "bash"
    assert message["finish_reason"] == "tool_calls" and (chat.prompt_tokens, chat.completion_tokens) == (12, 5)


def test_no_tools_key_is_sent_when_there_are_no_tools(no_waiting):
    endpoint = Endpoint([(200, tool_reply("stop"))])
    try:
        OpenAICompatibleChat(base_url=endpoint.url, api_key="k", model="m").complete([], None)
    finally:
        endpoint.close()
    assert "tools" not in endpoint.requests[0][2]


def test_a_busy_endpoint_is_asked_again(no_waiting):
    endpoint = Endpoint([(429, {"error": "slow down"}), (503, {}), (200, tool_reply())])
    try:
        message = OpenAICompatibleChat(base_url=endpoint.url, api_key="k", model="m").complete([], [BASH_TOOL])
    finally:
        endpoint.close()
    assert len(endpoint.requests) == 3 and message["tool_calls"]


def test_a_refused_request_fails_at_once_without_showing_the_key(no_waiting):
    endpoint = Endpoint([(401, {"error": "bad key"})])
    try:
        with pytest.raises(ChatError) as failure:
            OpenAICompatibleChat(base_url=endpoint.url, api_key="secret-key-value", model="m").complete([], None)
    finally:
        endpoint.close()
    assert len(endpoint.requests) == 1 and "HTTP 401" in str(failure.value)
    assert "secret-key-value" not in str(failure.value)


def test_an_answer_without_a_message_is_an_error(no_waiting):
    endpoint = Endpoint([(200, {"choices": []})])
    try:
        with pytest.raises(ChatError):
            OpenAICompatibleChat(base_url=endpoint.url, api_key="k", model="m").complete([], None)
    finally:
        endpoint.close()


def test_a_conversation_too_long_for_the_context_is_its_own_error_and_is_not_retried(no_waiting):
    message = "This model's maximum context length is 131072 tokens. However, you requested 140000 tokens."
    endpoint = Endpoint([(400, {"error": {"message": message}}), (200, tool_reply())])
    try:
        chat = OpenAICompatibleChat(base_url=endpoint.url, api_key="k", model="m")
        with pytest.raises(ContextFull):
            chat.complete([{"role": "user", "content": "hi"}], [BASH_TOOL])
        assert len(endpoint.requests) == 1
    finally:
        endpoint.close()
