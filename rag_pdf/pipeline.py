"""RAGPipeline: ties loading, chunking, retrieval, reranking and generation together."""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import prompts
from .chunker import SectionChunker, strip_header
from .config import Config
from .errors import WebSearchError
from .index_store import INDEX_SETTINGS, CachedIndex, IndexStore, cache_key
from .llm import CompletionModel, QueryRewriter, StreamingModel, make_llm, parse_json_object
from .loader import PDFLoader
from .logging_utils import timed
from .questions import format_questions, request_topic
from .retriever import HybridRetriever, Reranker
from .streaming import AnswerFieldStream, normalize_spaces
from .websearch import DuckDuckGoSearcher, WebResult, WebSearcher

logger = logging.getLogger(__name__)


_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def _clean_spaces(text: str) -> str:
    return normalize_spaces(text).strip()


@dataclass
class Source:
    page: int  # 1-based, like a PDF viewer; 0 for a web result
    snippet: str
    ref: int = 0  # the [n] the answer uses for this passage; 0 when the model cited nothing
    text: str = ""  # the full passage, without its section header line
    url: str = ""  # web results only
    title: str = ""  # web results only


@dataclass
class Answer:
    question: str
    text: str  # may contain [n] citation markers that match Source.ref
    found: bool = True
    sources: list[Source] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    # "document"; "web" (from a web search); "general" (the LLM's own knowledge, when
    # neither the document nor the web answered); "chat" (a reply to small talk)
    origin: str = "document"


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Passage ids cited as [2] or [1, 3], in order of first use, ignoring invalid ids."""
    cited: list[int] = []
    for group in _CITATION_RE.findall(text):
        for part in re.split(r"[,;]", group):
            ref = int(part)
            if 1 <= ref <= n_passages and ref not in cited:
                cited.append(ref)
    return cited


def strip_citations(text: str) -> str:
    return re.sub(r"\s*" + _CITATION_RE.pattern, "", text)


WEB_NOT_FOUND = "I couldn't find that in the document or in a web search."
WEB_FAILED = prompts.NOT_FOUND + " A web search was tried but failed."
NO_QUESTIONS = "I couldn't find anything in the document to ask questions about that."
SMALL_TALK_DEFAULT = "Hi! Ask me anything about your PDF, or any other question."


class RAGPipeline:
    """End-to-end question answering over one PDF.

    The heavy components (embeddings, reranker, LLM) are built from ``config`` unless
    you pass your own, which is how the tests run without models or an API key.
    """

    def __init__(
        self,
        config: Config | None = None,
        api_key: str | None = None,
        *,
        embeddings: Embeddings | None = None,
        reranker: Reranker | None = None,
        llm: CompletionModel | None = None,
        web_searcher: WebSearcher | None = None,
    ):
        self.config = config or Config()
        self._loader = PDFLoader(self.config.table_mode, self.config.section_headers)
        self._api_key = api_key
        self._chunker = SectionChunker(self.config)
        if embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings  # loads torch

            embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model)
        self._embeddings = embeddings
        self._reranker = reranker or Reranker(
            self.config.reranker_model, fusion_c=self.config.rerank_fusion_c
        )
        self._llm = llm
        self._rewriter: QueryRewriter | None = None
        self._web_searcher = web_searcher
        self._retriever = HybridRetriever(self._embeddings, self.config)
        self.pdf_path: str | None = None
        self.n_pages = 0

    @property
    def llm(self) -> CompletionModel:
        """Created on first use, so retrieval-only work needs no API key."""
        if self._llm is None:
            self._llm = make_llm(self.config, self._api_key)
        return self._llm

    @property
    def web_searcher(self) -> WebSearcher:
        if self._web_searcher is None:
            self._web_searcher = DuckDuckGoSearcher(
                timeout=self.config.web_timeout, region=self.config.web_region
            )
        return self._web_searcher

    @property
    def rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter(self.llm)
        return self._rewriter

    # ---- indexing
    def index_pdf(self, path: str) -> bool:
        """Parse, chunk and embed the PDF, or load all of that from the index cache.

        Returns True when the index came from the cache.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"PDF not found: {path}")
        cfg = self.config
        store = IndexStore(cfg.cache_dir) if cfg.cache_index else None
        with timed() as t:
            key = cache_key(path, cfg) if store else ""
            cached = store.load(key) if store else None
            if cached is not None:
                self._retriever.build(cached.chunks, cached.vectors)
                self.n_pages = cached.n_pages
            else:
                self.index_documents(self._loader.load(path))
                if store is not None and self._retriever.vectors is not None:
                    index = CachedIndex(
                        self.n_pages, self._retriever.chunks, self._retriever.vectors
                    )
                    info = {
                        "pdf": Path(path).name,
                        **{k: str(getattr(cfg, k)) for k in INDEX_SETTINGS},
                    }
                    store.save(key, index, info)
        self.pdf_path = path
        logger.info(
            "indexed pdf",
            extra={
                "path": path,
                "pages": self.n_pages,
                "chunks": self.n_chunks,
                "from_cache": cached is not None,
                "latency_ms": t["ms"],
            },
        )
        return cached is not None

    def index_documents(self, pages: list[Document]) -> None:
        """Index page-level documents directly (``metadata["page"]`` must be set)."""
        chunks = self._chunker.chunk(pages)
        self._retriever.build(chunks)
        self.n_pages = len(pages)

    @property
    def n_chunks(self) -> int:
        return self._retriever.size

    # ---- retrieval
    def retrieve(
        self,
        query: str,
        final_k: int | None = None,
        expand: bool | None = None,
        keyword_query: str | None = None,
    ) -> list[Document]:
        """Top passages for ``query``. Pass ``keyword_query`` if you already have the
        rewrite (as ChatSession does) to skip the LLM call that would produce it."""
        cfg = self.config
        final_k = final_k or cfg.final_k
        expand = cfg.expand_queries if expand is None else expand

        with timed() as t:
            queries = [query]
            alt = keyword_query
            if alt is None and expand:
                alt = self.rewriter.keyword_query(query)
            if alt and alt.strip() and alt.strip() != query:
                queries.append(alt.strip())

            # candidates in first-stage order: reciprocal-rank fusion across the queries
            fused: dict[int, float] = {}
            by_id: dict[int, Document] = {}
            for q in queries:
                for rank, doc in enumerate(self._retriever.search(q)[: cfg.candidate_k]):
                    chunk_id = doc.metadata["chunk_id"]
                    by_id[chunk_id] = doc
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (cfg.rrf_c + rank + 1)
            candidates = [by_id[i] for i in sorted(fused, key=lambda i: -fused[i])]

            results = self._reranker.rank(
                queries,
                candidates,
                final_k,
                search_weight=cfg.search_rank_weight,
                window=cfg.rerank_window,
                window_top=cfg.rerank_window_top,
            )
        logger.info(
            "retrieved",
            extra={
                "queries": queries,
                "candidates": len(candidates),
                "pages": [d.metadata["page"] + 1 for d in results],
                "latency_ms": t["ms"],
            },
        )
        return results

    # ---- generation
    def generate(
        self,
        question: str,
        documents: list[Document],
        history: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> Answer:
        """Answer from ``documents``. With ``on_token``, the answer text is passed to it
        piece by piece as the model writes it (when the LLM supports streaming)."""
        if not documents:
            return Answer(question, prompts.NOT_FOUND, found=False)
        passages = prompts.format_passages(
            [(d.metadata["page"] + 1, d.page_content) for d in documents]
        )
        prompt = prompts.answer(history, passages, question)
        with timed() as t:
            reply = self._reply(prompt, on_token)

        found, text = self._parse_answer(reply)
        answer = Answer(question=question, text=text, found=found, documents=documents)
        if found:
            citations = parse_citations(text, len(documents))
            if not citations:
                logger.warning("answer has no valid citations; listing top passages instead")
            answer.sources = self._sources(documents, citations)
        logger.info(
            "generated",
            extra={
                "found": found,
                "cited": [s.ref for s in answer.sources],
                "latency_ms": t["ms"],
            },
        )
        return answer

    def _reply(self, prompt: str, on_token: Callable[[str], None] | None) -> str:
        if on_token is not None and isinstance(self.llm, StreamingModel):
            return self._stream_reply(self.llm, prompt, on_token)
        return self.llm.complete(prompt)

    # ---- beyond the document
    def web_answer(
        self,
        question: str,
        history: str = "",
        on_token: Callable[[str], None] | None = None,
        query: str | None = None,
    ) -> Answer:
        """Answer from a web search, for questions the document can't answer. ``query``
        is what to search for (default: the question). A failed or empty search gives
        a not-found answer rather than an error."""
        try:
            results = self.web_searcher.search(query or question, self.config.web_results)
        except WebSearchError:
            return Answer(question, WEB_FAILED, found=False)
        if not results:
            return Answer(question, prompts.NOT_FOUND, found=False)
        passages = prompts.format_results([(r.title, r.url, r.snippet) for r in results])
        with timed() as t:
            reply = self._reply(prompts.web_answer(history, passages, question), on_token)
        found, text = self._parse_answer(reply)
        if not found:
            return Answer(question, WEB_NOT_FOUND, found=False, origin="web")
        citations = parse_citations(text, len(results))
        cited = citations or list(range(1, min(3, len(results)) + 1))
        sources = [self._web_source(ref if citations else 0, results[ref - 1]) for ref in cited]
        logger.info(
            "web answer", extra={"results": len(results), "cited": citations, "latency_ms": t["ms"]}
        )
        return Answer(question, text, found=True, sources=sources, origin="web")

    def general_answer(
        self,
        question: str,
        history: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> Answer:
        """Answer from the LLM's own knowledge, for questions neither the document nor
        a web search could answer. Marked ``origin="general"``; it has no sources."""
        with timed() as t:
            reply = self._reply(prompts.general_answer(history, question), on_token)
        found, text = self._parse_answer(reply)
        logger.info("general answer", extra={"found": found, "latency_ms": t["ms"]})
        if not found:
            return Answer(question, prompts.NOT_FOUND, found=False, origin="general")
        return Answer(question, strip_citations(text), found=True, origin="general")

    def small_talk(
        self,
        message: str,
        history: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> Answer:
        """A chat reply to a greeting, thanks and the like: no retrieval, no sources."""
        reply = self._reply(prompts.small_talk(history, message), on_token)
        found, text = self._parse_answer(reply)
        return Answer(message, text if found else SMALL_TALK_DEFAULT, found=True, origin="chat")

    @staticmethod
    def _web_source(ref: int, result: WebResult) -> Source:
        snippet = result.snippet[:200]
        return Source(
            page=0,
            snippet=snippet,
            ref=ref,
            text=result.snippet,
            url=result.url,
            title=result.title,
        )

    def study_questions(self, request: str) -> Answer:
        """Write the questions ``request`` asks for ("make 10 MCQs on risk factors"),
        with answers cited like any other answer. Questions about a topic come from the
        passages found for it; otherwise from passages spread over the whole document."""
        topic = request_topic(request)
        if topic:
            documents = self.retrieve(topic, final_k=self.config.question_passages)
        else:
            documents = self._spread_passages(self.config.question_passages)
        if not documents:
            return Answer(request, NO_QUESTIONS, found=False)
        passages = prompts.format_passages(
            [(d.metadata["page"] + 1, d.page_content) for d in documents]
        )
        with timed() as t:
            reply = self.llm.complete(prompts.study_questions(request, passages))
        text = format_questions(parse_json_object(reply))
        logger.info(
            "study questions",
            extra={"topic": topic, "passages": len(documents), "latency_ms": t["ms"]},
        )
        if not text:
            return Answer(request, NO_QUESTIONS, found=False, documents=documents)
        sources = self._sources(documents, parse_citations(text, len(documents)))
        return Answer(request, text, found=True, sources=sources, documents=documents)

    def _spread_passages(self, n: int) -> list[Document]:
        """``n`` passages evenly spaced through the document, in reading order."""
        chunks = self._retriever.chunks
        if len(chunks) <= n:
            return list(chunks)
        step = len(chunks) / n
        return [chunks[int(i * step + step / 2)] for i in range(n)]

    @staticmethod
    def _stream_reply(llm: StreamingModel, prompt: str, on_token: Callable[[str], None]) -> str:
        """Collect the full reply while forwarding the answer text as it arrives."""
        parser = AnswerFieldStream()
        parts: list[str] = []
        for piece in llm.stream(prompt):
            parts.append(piece)
            text = parser.feed(piece)
            if text:
                on_token(text)
        return "".join(parts)

    def ask(
        self,
        question: str,
        history: str = "",
        *,
        final_k: int | None = None,
        expand: bool | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> Answer:
        documents = self.retrieve(question, final_k, expand)
        return self.generate(question, documents, history, on_token)

    @staticmethod
    def _parse_answer(reply: str) -> tuple[bool, str]:
        data = parse_json_object(reply)
        if data is not None and "found" in data:
            text = _clean_spaces(str(data.get("answer") or ""))
            found = data["found"] is True or str(data["found"]).lower() == "true"
            if found and text:
                return True, text
            return False, prompts.NOT_FOUND
        # Not the JSON we asked for: fall back to the raw text.
        logger.warning("answer was not valid JSON; using the raw reply")
        text = _clean_spaces(reply)
        found = bool(text) and prompts.NOT_FOUND.lower() not in text.lower()
        return found, text if found else prompts.NOT_FOUND

    @staticmethod
    def _sources(documents: list[Document], citations: list[int]) -> list[Source]:
        def source(ref: int, doc: Document) -> Source:
            text = strip_header(doc)
            snippet = text[:200].replace("\n", " ")
            return Source(page=doc.metadata["page"] + 1, snippet=snippet, ref=ref, text=text)

        if citations:
            return [source(ref, documents[ref - 1]) for ref in citations]

        # No usable citations: fall back to the top passages, one per page.
        seen: set[int] = set()
        sources: list[Source] = []
        for doc in documents:
            if doc.metadata["page"] not in seen:
                seen.add(doc.metadata["page"])
                sources.append(source(0, doc))
        return sources[:3]
