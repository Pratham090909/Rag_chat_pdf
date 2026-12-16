"""Recognising requests for study questions ("make 10 questions on risk factors",
"quiz me with 5 MCQs") and turning the model's reply into readable text.

Detection is a regular expression rather than an LLM call: it costs nothing, and a
question about the document ("what questions did the auditor raise?") does not match
because it does not ask the app to make questions.
"""

import re
from typing import Any

MAX_QUESTIONS = 20

_REQUEST_RE = re.compile(
    r"\b(?:make|generate|create|give|write|prepare|frame|set|build|draft|produce|suggest)\b"
    r"(?:\W+[\w'-]+){0,6}?\W+(?:questions?|quiz(?:zes)?|mcqs?|flash\s?cards?)\b"
    r"|\bquiz\s+me\b"
    r"|^\s*(?:\d+\s+)?(?:mcqs?|quiz(?:zes)?|practice\s+questions?)\b",
    re.I,
)

# Words that describe the request rather than its topic. What is left over, if anything,
# is the topic to search for: "make 5 questions on risk factors" -> "risk factors".
_REQUEST_WORD_LIST = """
    make generate create give write prepare frame set build draft produce suggest quiz
    question questions quizzes mcq mcqs flash flashcard flashcards card cards practice
    study test exam revision review interview
    me us please can could would you some few several many more different random good
    important key main basic simple hard difficult easy tricky
    multiple choice short long answer answers type style format with without their its
    and or of a an the this that these those it on about from in inside for regarding
    related relating to covering cover based upon using given above whole entire full
    pdf document doc file report text content contents information info material
"""
_REQUEST_WORDS = frozenset(_REQUEST_WORD_LIST.split())


def is_question_request(text: str) -> bool:
    """True when the user asks the app to write questions, not to answer one."""
    return bool(_REQUEST_RE.search(text))


def request_topic(text: str) -> str | None:
    """The topic of a request, or None when it asks about the whole document."""
    words = re.findall(r"[\w'-]+", text.lower())
    topic = [w for w in words if w not in _REQUEST_WORDS and not w.isdigit()]
    return " ".join(topic) or None


def format_questions(data: dict[str, Any] | None) -> str:
    """The model's ``{"questions": [...]}`` as numbered questions with their answers.

    Returns "" when there are no usable questions.
    """
    items = data.get("questions") if data else None
    if not isinstance(items, list):
        return ""
    blocks: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = " ".join(str(item.get("question") or "").split())
        answer = " ".join(str(item.get("answer") or "").split())
        if not question:
            continue
        lines = [f"**{len(blocks) + 1}. {question}**"]
        options = item.get("options")
        if isinstance(options, list):
            texts = [" ".join(str(o).split()) for o in options if str(o).strip()]
            for letter, option in zip("ABCDEF", texts, strict=False):
                # the model may already label options "A." or "A)"
                option = re.sub(r"^[A-F][.)]\s*", "", option)
                lines.append(f"{letter}. {option}")
        if answer:
            lines.append(f"Answer: {answer}")
        blocks.append("\n".join(lines))
        if len(blocks) == MAX_QUESTIONS:
            break
    return "\n\n".join(blocks)
