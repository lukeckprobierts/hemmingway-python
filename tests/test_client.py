import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hemmingway import (
    CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_WRITING_MODEL,
    WRITING_BASE_URL,
    HemmingwayAPIError,
    HemmingwayCloudClient,
    HemmingwayError,
    HemmingwayWritingClient,
    create_async_openai_client,
    create_openai_client,
)


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": "qwen4-35b"}, {"id": "hemmingway-1.5"}],
                    }
                ).encode("utf-8")
            )
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer hwc_live_py":
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "Unauthorized"}}).encode("utf-8"))
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in ("Hello ", "from ", body["model"]):
                chunk = {
                    "id": "chatcmpl-stream",
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": {"content": part}}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "id": "chatcmpl-1",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"reply:{body['model']}:{body['messages'][-1]['content']}",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
        )


class TestHemmingwayClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_defaults_and_missing_key(self):
        self.assertEqual(CLOUD_BASE_URL, "https://cloud.hemmingway.io/v1")
        self.assertEqual(WRITING_BASE_URL, "https://hemmingway.io/v1")
        self.assertEqual(DEFAULT_CLOUD_MODEL, "qwen4-35b")
        self.assertEqual(DEFAULT_WRITING_MODEL, "hemmingway-1.5")
        with self.assertRaises(HemmingwayError):
            HemmingwayCloudClient(api_key="")

    def test_chat_completions_and_complete(self):
        with HemmingwayCloudClient(api_key="hwc_live_py", base_url=self.base_url) as client:
            text = client.complete("ping", system="be brief")
            self.assertEqual(text, "reply:qwen4-35b:ping")
            models = client.models()
            self.assertEqual(models["data"][0]["id"], "qwen4-35b")

    def test_writing_client_default_model(self):
        client = HemmingwayWritingClient(api_key="hwc_live_py", base_url=self.base_url)
        text = client.complete("draft a note")
        self.assertEqual(text, "reply:hemmingway-1.5:draft a note")

    def test_streaming_sse(self):
        client = HemmingwayCloudClient(api_key="hwc_live_py", base_url=self.base_url)
        chunks = list(client.stream_chat_completions([{"role": "user", "content": "hi"}]))
        combined = "".join(c["choices"][0]["delta"]["content"] for c in chunks)
        self.assertEqual(combined, "Hello from qwen4-35b")

    def test_api_error(self):
        client = HemmingwayCloudClient(api_key="bad_key", base_url=self.base_url)
        with self.assertRaises(HemmingwayAPIError) as ctx:
            client.complete("fail")
        self.assertEqual(ctx.exception.status, 401)
        self.assertIn("Unauthorized", ctx.exception.message)

    def test_openai_sdk_helpers(self):
        fake_openai = types.ModuleType("openai")

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeAsyncOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_openai.OpenAI = FakeOpenAI
        fake_openai.AsyncOpenAI = FakeAsyncOpenAI

        prev = sys.modules.get("openai")
        sys.modules["openai"] = fake_openai
        try:
            sync_c = create_openai_client(api_key="hwc_live_py")
            async_c = create_async_openai_client(api_key="hwc_live_py", base_url=WRITING_BASE_URL)
            self.assertEqual(sync_c.kwargs["base_url"], CLOUD_BASE_URL)
            self.assertEqual(async_c.kwargs["base_url"], WRITING_BASE_URL)
        finally:
            if prev is None:
                sys.modules.pop("openai", None)
            else:
                sys.modules["openai"] = prev


if __name__ == "__main__":
    unittest.main()
