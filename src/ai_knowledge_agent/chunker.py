from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[str]:
    """
    Split text into fixed-size character chunks with overlap.
    """

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    sample = (
        "Artificial Intelligence is transforming industries. "
        * 100
    )

    chunks = chunk_text(
        sample,
        chunk_size=100,
        overlap=20
    )

    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {i}")
        print("-" * 40)
        print(repr(chunk))