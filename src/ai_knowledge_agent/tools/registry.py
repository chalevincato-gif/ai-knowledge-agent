from .direct import run as direct_run
from .rag import run as rag_run
TOOLS = {"DIRECT": direct_run, "RETRIEVE": rag_run}
