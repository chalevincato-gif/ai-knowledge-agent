import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from ai_knowledge_agent import ingest, memory, router
from ai_knowledge_agent.chunker import chunk_text
from ai_knowledge_agent.config import Settings
from ai_knowledge_agent.errors import UserFacingError
from ai_knowledge_agent.services import embed
from ai_knowledge_agent.tools import direct, rag


def write_pdf(path, text=None):
    writer = PdfWriter()
    writer.add_blank_page(300, 300)
    page = writer.pages[0]
    if text:
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


class AgentTests(unittest.TestCase):
    def setUp(self):
        memory.clear()
        self.addCleanup(memory.clear)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.settings = Settings(_env_file=None, data_dir=self.directory.name)
        self.pdf = Path(self.directory.name) / "manual.pdf"

    def test_index_update_and_retrieve(self):
        target = chromadb.EphemeralClient().get_or_create_collection("agent-test")
        second = self.pdf.with_name("policy.PDF")
        write_pdf(self.pdf, "Blue " * 250)
        write_pdf(second, "Red policy")
        self.assertIn("Blue", ingest.extract_text(self.pdf))
        with patch.object(ingest, "collection", return_value=target), \
                patch.object(ingest, "ollama_client"), \
                patch.object(ingest, "embed", return_value=[1.0, 0.0]) as embedding:
            self.assertEqual(ingest.index_data_dir(self.settings), (2, 3))
            self.assertEqual(ingest.index_data_dir(self.settings), (2, 0))
            self.assertEqual(embedding.call_count, 3)
            write_pdf(self.pdf, "Green manual")
            self.assertEqual(ingest.index_data_dir(self.settings), (2, 1))
            self.assertEqual(target.count(), 2)
            second.unlink()
            self.assertEqual(ingest.index_data_dir(self.settings), (1, 0))
            self.assertEqual(target.count(), 2)
        with patch.object(rag, "collection", return_value=target), \
                patch.object(rag, "ollama_client"), \
                patch.object(rag, "embed", return_value=[1.0, 0.0]):
            results = rag.retrieve("manual", self.settings)
        self.assertIn("Green manual", results["documents"][0])
        self.assertEqual({m["source"] for m in results["metadatas"][0]}, {"manual.pdf", "policy.PDF"})

    def test_invalid_pdf_and_chunking(self):
        with patch.object(ingest, "collection") as collection:
            collection.return_value.get.return_value = {"ids": []}
            write_pdf(self.pdf)
            with self.assertRaisesRegex(UserFacingError, "no extractable text"):
                ingest.index_pdf(self.pdf, self.settings)
            self.pdf.write_bytes(b"broken")
            with self.assertRaisesRegex(UserFacingError, "Could not read PDF"):
                ingest.index_pdf(self.pdf, self.settings)
        self.assertEqual(chunk_text("abcdefg", 4, 1), ["abcd", "defg", "g"])
        with self.assertRaises(ValidationError):
            Settings(retrieval_top_k=0)

    def test_routing_and_direct_failure(self):
        with patch.object(router, "chat", side_effect=["DIRECT", "RETRIEVE", "unknown"]):
            self.assertEqual(router.route("Hello", self.settings), "DIRECT")
            self.assertEqual(router.route("Summarize the PDF", self.settings), "RETRIEVE")
            self.assertEqual(router.route("And the next one?", self.settings), "RETRIEVE")
        with patch.object(direct, "chat", side_effect=UserFacingError("offline")):
            with self.assertRaises(UserFacingError):
                direct.run("Hello", self.settings)
        self.assertEqual(memory.get_messages(), [])

    def test_follow_up_and_sources(self):
        results = {"documents": [["Green manual"]], "distances": [[0.1]],
                   "metadatas": [[{"source": "manual.pdf", "chunk": 0}]]}
        memory.add_message("user", "What does the manual cover?")
        with patch.object(rag, "rewrite", return_value="What color is the manual?"), \
                patch.object(rag, "retrieve", return_value=results) as retrieve, \
                patch.object(rag, "chat", return_value="Green [Source 1].") as generate:
            answer = rag.run("What color is it?", self.settings)
        retrieve.assert_called_once_with("What color is the manual?", self.settings)
        self.assertIn("What color is the manual?", generate.call_args.args[1][1]["content"])
        self.assertIn("manual.pdf, chunk 0\nGreen manual", answer)

    def test_empty_results_and_missing_model(self):
        empty = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        with patch.object(rag, "retrieve", return_value=empty), patch.object(rag, "chat") as generate:
            self.assertEqual(rag.run("Question", self.settings), rag.INSUFFICIENT)
        generate.assert_not_called()
        with patch("ai_knowledge_agent.services.Client") as client:
            error = RuntimeError("missing")
            error.status_code = 404
            client.return_value.embed.side_effect = error
            with self.assertRaisesRegex(UserFacingError, "ollama pull"):
                embed(client.return_value, self.settings, "query")
