from .config import Settings
from .errors import UserFacingError
from .services import chat

SYSTEM_PROMPT = """Rewrite the final user question as one standalone search query.
Use earlier turns to resolve references. Preserve intent and return only the query."""


def rewrite(messages: list[dict[str, str]], question: str, settings: Settings) -> str:
    try:
        return chat(settings, [
            {"role": "system", "content": SYSTEM_PROMPT},
            *messages[-6:],
            {"role": "user", "content": question},
        ], temperature=0)
    except UserFacingError:
        return question
