import chromadb
from ollama import Client
from .config import Settings
from .errors import UserFacingError

def ollama_client(settings: Settings) -> Client:
    try:
        client = Client(host=settings.ollama_host)
        client.list()
    except Exception as exc:
        raise UserFacingError(f"Ollama is unavailable at {settings.ollama_host}. Start Ollama and ensure the configured models are installed.") from exc
    return client

def chroma_client(settings: Settings):
    try:
        client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        client.heartbeat()
    except Exception as exc:
        raise UserFacingError(f"ChromaDB is unavailable at {settings.chroma_host}:{settings.chroma_port}. Start ChromaDB or update CHROMA_HOST and CHROMA_PORT.") from exc
    return client

def collection(settings: Settings, *, create: bool = False):
    try:
        client = chroma_client(settings)
        return client.get_or_create_collection(settings.collection_name) if create else client.get_collection(settings.collection_name)
    except UserFacingError:
        raise
    except Exception as exc:
        action = "create or open" if create else "open"
        raise UserFacingError(f"Could not {action} collection '{settings.collection_name}'. Run ingest first if it has not been created.") from exc

def _ollama_error(exc: Exception, model: str, operation: str) -> UserFacingError:
    if getattr(exc, "status_code", None) == 404:
        return UserFacingError(f"Ollama model '{model}' was not found. Run: ollama pull {model}")
    return UserFacingError(f"Ollama {operation} failed for '{model}': {exc}")


def embed(client: Client, settings: Settings, text: str) -> list[float]:
    try:
        return client.embed(model=settings.embedding_model, input=text)["embeddings"][0]
    except Exception as exc:
        raise _ollama_error(exc, settings.embedding_model, "embedding") from exc


def chat(settings: Settings, messages: list[dict[str, str]], *, temperature=None) -> str:
    try:
        options = {"temperature": temperature} if temperature is not None else None
        answer = ollama_client(settings).chat(
            model=settings.chat_model, messages=messages, options=options,
        )["message"]["content"].strip()
        if not answer:
            raise UserFacingError("Ollama returned an empty response.")
        return answer
    except UserFacingError:
        raise
    except Exception as exc:
        raise _ollama_error(exc, settings.chat_model, "generation") from exc
