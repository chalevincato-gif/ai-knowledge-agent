import argparse
import sys
from pathlib import Path
from pydantic import ValidationError
from .config import get_settings
from .errors import UserFacingError
from .ingest import index_data_dir, index_pdf
from .memory import clear
from .router import route
from .tools.registry import TOOLS

def ingest_command(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.pdf:
        print(f"Indexed {index_pdf(Path(args.pdf), settings)} chunks.")
    else:
        files, chunks = index_data_dir(settings); print(f"Processed {files} PDF(s), wrote {chunks} chunks. Entries for missing PDFs were retained.")
    return 0

def chat_command(args: argparse.Namespace) -> int:
    settings = get_settings()
    clear()
    print("Ask a question ('exit' to quit).")
    while True:
        try: question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt): print(); return 0
        if question.lower() in {"exit", "quit"}: return 0
        if not question: continue
        try:
            decision = route(question, settings) if args.mode == "auto" else args.mode.upper()
            answer = TOOLS[decision](question, settings)
        except UserFacingError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue
        print(f"Tool selected: {decision}\n\nAnswer\n{'-' * 60}\n{answer}")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-knowledge-agent", description="Local PDF RAG assistant.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Index PDFs from DATA_DIR or one PDF path.")
    ingest.add_argument("pdf", nargs="?", help="Optional PDF path. Defaults to all PDFs in DATA_DIR."); ingest.set_defaults(handler=ingest_command)
    chat = commands.add_parser("chat", help="Start an interactive chat session."); chat.set_defaults(handler=chat_command)
    chat.add_argument('--mode', choices=('auto', 'direct', 'retrieve'), default='auto')
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try: return args.handler(args)
    except ValidationError as exc: print(f"Configuration error: {exc}")
    except UserFacingError as exc: print(f"Error: {exc}")
    return 1
if __name__ == "__main__": raise SystemExit(main())
