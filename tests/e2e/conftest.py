"""A live server with fake models, for the browser tests. Skipped without Playwright."""

import sys
import threading
import time
from collections.abc import Iterator

import pytest

pytest.importorskip("playwright")

from werkzeug.serving import make_server

from rag_pdf import RAGPipeline
from rag_pdf.retriever import Reranker
from rag_pdf.web import create_app
from rag_pdf.web.settings import WebSettings

from ..conftest import FakeLLM, HashEmbeddings, OverlapScorer, build_pdf

LONG_ANSWER = "The answer is 42 [1]. " + "It is reported in the annual figures. " * 12


class SlowStreamingLLM(FakeLLM):
    """Streams its reply a few characters at a time, like a real model."""

    def __init__(self):
        super().__init__(self._respond_slowly)

    @staticmethod
    def _respond_slowly(prompt: str) -> str:
        if "numbered passages" in prompt:
            return f'{{"found": true, "answer": "{LONG_ANSWER}"}}'
        return FakeLLM.default_response(prompt)

    def stream(self, prompt: str) -> Iterator[str]:
        reply = self.complete(prompt)
        for i in range(0, len(reply), 6):
            time.sleep(0.01)
            yield reply[i : i + 6]


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args, pytestconfig):
    # On Windows, drive the Edge that is already installed instead of downloading Chromium
    if sys.platform == "win32" and not pytestconfig.getoption("--browser-channel"):
        return {**browser_type_launch_args, "channel": "msedge"}
    return browser_type_launch_args


@pytest.fixture
def make_server_url(config, tmp_path):
    """Starts the app on a free port. Calling it again restarts it: same port, same folder."""
    data = tmp_path / "data"
    data.mkdir()
    build_pdf(data / "report.pdf", ["Headquarters are in Austin Texas", "Total revenues 94,827"])
    servers = []

    def _start() -> str:
        port = 0
        if servers:  # a restart: stop the running server and take over its port
            old = servers.pop()
            old.shutdown()
            old.server_close()
            port = old.server_port

        def factory() -> RAGPipeline:
            return RAGPipeline(
                config.model_copy(update={"expand_queries": False}),
                embeddings=HashEmbeddings(),
                reranker=Reranker("unused", model=OverlapScorer()),
                llm=SlowStreamingLLM(),
            )

        settings = WebSettings(_env_file=None, data_dir=data)
        app = create_app(config, settings, pipeline_factory=factory)
        server = make_server("127.0.0.1", port, app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()
