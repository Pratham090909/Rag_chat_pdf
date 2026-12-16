"""ChatSession: conversation memory on top of a RAGPipeline."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document

from .pipeline import Answer, RAGPipeline, strip_citations
from .questions import is_question_request


@dataclass
class Turn:
    question: str
    answer: str  # without [n] markers: they point at passages of an earlier turn


@dataclass
class Retrieved:
    history: str  # the earlier turns as the answer prompt sees them
    standalone: str  # the question rewritten to make sense without the history
    documents: list[Document]


class ChatSession:
    """Keeps recent turns so follow-ups like "and the year before?" work.

    LLM calls per question: one rewrite (standalone question and keyword query together)
    plus the answer. The first question needs no standalone rewrite.

    Two extras, on unless the config or the arguments turn them off:

    - web fallback: when the document has no answer, search the web and answer from
      the results (one more LLM call), marked ``origin="web"``;
    - study questions: a request such as "make 10 questions on risk factors" gets
      questions with cited answers instead of an answer.
    """

    def __init__(
        self,
        pipeline: RAGPipeline,
        *,
        web_fallback: bool | None = None,
        question_generation: bool | None = None,
    ):
        self._pipeline = pipeline
        config = pipeline.config
        self.web_fallback = config.web_fallback if web_fallback is None else web_fallback
        self.question_generation = (
            config.question_generation if question_generation is None else question_generation
        )
        self.turns: list[Turn] = []

    def reset(self) -> None:
        self.turns.clear()

    def _history_text(self) -> str:
        n = self._pipeline.config.max_history_turns
        recent = self.turns[-n:] if n else []
        return "".join(
            f"Previous question: {t.question}\nPrevious answer: {t.answer}\n\n" for t in recent
        )

    def retrieve(self, question: str, final_k: int | None = None) -> Retrieved:
        """Rewrite ``question`` using the earlier turns and retrieve passages for it."""
        history = self._history_text()
        rewrite = self._pipeline.rewriter.rewrite(
            question, history, expand=self._pipeline.config.expand_queries
        )
        documents = self._pipeline.retrieve(
            rewrite.standalone, final_k=final_k, expand=False, keyword_query=rewrite.keywords
        )
        return Retrieved(history, rewrite.standalone, documents)

    def ask(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> Answer:
        """Answer ``question`` in the context of earlier turns. ``on_token`` receives the
        answer text as it streams in (see RAGPipeline.generate). ``on_status`` hears
        "questions" before study questions are written and "web" before a web search;
        text streamed before "web" belonged to the document answer and is replaced."""
        if self.question_generation and is_question_request(question):
            if on_status:
                on_status("questions")
            answer = self._pipeline.study_questions(question)
        else:
            retrieved = self.retrieve(question)
            answer = self._pipeline.generate(
                question, retrieved.documents, retrieved.history, on_token
            )
            if not answer.found and self.web_fallback:
                if on_status:
                    on_status("web")
                answer = self._pipeline.web_answer(
                    question, retrieved.history, on_token, query=retrieved.standalone
                )
        self.turns.append(Turn(question, strip_citations(answer.text)))
        return answer
