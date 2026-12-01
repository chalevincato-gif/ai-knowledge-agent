from hashlib import sha256
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from .chunker import chunk_text
from .config import Settings
from .errors import UserFacingError
from .services import collection, embed, ollama_client


def extract_text(pdf_path: Path, contents: bytes | None = None) -> str:
    try:
        reader = PdfReader(BytesIO(contents) if contents is not None else pdf_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise UserFacingError(f"Could not read PDF '{pdf_path}': {exc}") from exc


def index_pdf(pdf_path: Path, settings: Settings) -> int:
    if pdf_path.suffix.lower() != ".pdf":
        raise UserFacingError(f"Requested file is not a PDF: '{pdf_path}'.")
    try:
        contents = pdf_path.read_bytes()
    except OSError as exc:
        raise UserFacingError(f"Could not open PDF '{pdf_path}': {exc}") from exc

    resolved = pdf_path.resolve()
    source = str(resolved.relative_to(settings.data_dir.resolve())) if resolved.is_relative_to(settings.data_dir.resolve()) else str(resolved)
    document_id = sha256(source.encode()).hexdigest()
    revision = sha256(contents + settings.embedding_model.encode()).hexdigest()

    try:
        target = collection(settings, create=True)
        previous = target.get(where={"document_id": document_id}, include=["metadatas"])
        if previous["ids"] and all(
            meta.get("revision") == revision and meta.get("chunk_count") == len(previous["ids"])
            for meta in previous["metadatas"]
        ):
            print(f"Unchanged '{pdf_path.name}'.")
            return 0

        document = extract_text(pdf_path, contents)
        chunks = chunk_text(document.strip())
        if not chunks:
            raise UserFacingError(f"'{pdf_path.name}' has no extractable text (OCR is required for scans).")

        ids = [f"{document_id}:{i}" for i in range(len(chunks))]
        client = ollama_client(settings)
        embeddings = [embed(client, settings, chunk) for chunk in chunks]
        target.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {"source": pdf_path.name, "chunk": i, "document_id": document_id,
                 "revision": revision, "chunk_count": len(chunks)}
                for i in range(len(chunks))
            ],
        )
        stale = sorted(set(previous["ids"]) - set(ids))
        if stale:
            target.delete(ids=stale)
    except UserFacingError:
        raise
    except Exception as exc:
        raise UserFacingError(f"Could not index '{pdf_path.name}': {exc}") from exc
    return len(chunks)


def index_data_dir(settings: Settings) -> tuple[int, int]:
    if not settings.data_dir.is_dir():
        raise UserFacingError(f"Data directory is unavailable: '{settings.data_dir}'. Create it or set DATA_DIR.")
    files = sorted(path for path in settings.data_dir.iterdir()
                   if path.is_file() and path.suffix.lower() == ".pdf")
    if not files:
        raise UserFacingError(f"No PDF files found in '{settings.data_dir}'. Existing index entries were retained.")
    chunks = 0
    failures = 0
    for path in files:
        try:
            chunks += index_pdf(path, settings)
        except UserFacingError as exc:
            print(f"Skipped '{path.name}': {exc}")
            failures += 1
    if failures:
        raise UserFacingError(
            f"Processed {len(files) - failures}/{len(files)} PDFs and wrote {chunks} chunks. "
            f"{failures} failed. Existing entries for missing PDFs were retained."
        )
    return len(files), chunks
