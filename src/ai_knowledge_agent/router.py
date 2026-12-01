from .config import Settings
from .memory import get_messages
from .services import chat

SYSTEM_PROMPT = """Classify the latest user question. Reply with exactly one label.
RETRIEVE: asks about the indexed PDFs or follows up on an answer based on those PDFs.
DIRECT: can be answered as a general question without the indexed PDFs."""


def route(question: str, settings: Settings) -> str:
    label = chat(settings, [
        {"role": "system", "content": SYSTEM_PROMPT},
        *get_messages()[-6:],
        {"role": "user", "content": question},
    ], temperature=0).upper().rstrip(".")
    if label in {"DIRECT", "RETRIEVE"}:
        return label
    return "RETRIEVE"
