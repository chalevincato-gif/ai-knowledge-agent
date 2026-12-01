from ..config import Settings
from ..memory import add_message, get_messages
from ..services import chat


def run(question: str, settings: Settings) -> str:
    answer = chat(settings, [*get_messages(), {"role": "user", "content": question}])
    add_message("user", question)
    add_message("assistant", answer)
    return answer
