"""Recognising small talk ("hi", "thanks!", "what can you do?"), which gets a chat reply
instead of a search of the document and the web.

Like study-question requests, detection is a regular expression: free, and strict. The
whole message must be small talk, so "hi, what were total revenues?" is still a question.
"""

import re

_SMALL_TALK_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi+|hello+|hey+|hiya|howdy|yo|sup|greetings|namaste|hola)"
    r"(?:\s+(?:there|again|all|everyone|bot|buddy|friend))?"
    r"|good\s+(?:morning|afternoon|evening|night|day)"
    r"|(?:thanks?|thank\s+you|thx|ty|cheers)(?:\s+(?:a\s+lot|so\s+much|very\s+much|again))?"
    r"|(?:ok(?:ay)?|cool|nice|great|awesome|got\s+it|perfect|alright)"
    r"(?:\s*,?\s*thanks?(?:\s+you)?)?"
    r"|(?:bye+|goodbye|see\s+you|see\s+ya|good\s*bye)"
    r"|how\s+are\s+you(?:\s+doing)?(?:\s+today)?"
    r"|who\s+are\s+you|what\s+are\s+you"
    r"|what\s+can\s+you\s+do|how\s+(?:can|do)\s+(?:you|i)\s+(?:help|use\s+(?:you|this))"
    r"|help"
    r")[\s!.?,:)]*$",
    re.I,
)


def is_small_talk(text: str) -> bool:
    """True when the whole message is a greeting, thanks or a question about the bot."""
    return bool(_SMALL_TALK_RE.match(text))
