"""Offline checks that study generators receive full-document coverage context."""

import json
from io import BytesIO
from types import SimpleNamespace
import unittest

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from services.flashcard_service import FLASHCARD_COUNT, generate_flashcards
from services.mcq_service import generate_mcqs
from services.pdf_processor import extract_pdf_pages
from services.rag_service import RAGService
from services.summarization_service import summarize_documents
from ui_theme import THEMES, THEME_CSS


SOURCE_MARKERS = ("BEGINNING_MARKER", "MIDDLE_MARKER", "ENDING_MARKER")
COVERAGE_TEXT = (
    f"{SOURCE_MARKERS[0]} "
    + "First section fact. " * 900
    + f"\n{SOURCE_MARKERS[1]} "
    + "Middle section fact. " * 900
    + f"\n{SOURCE_MARKERS[2]} Final section formula E=mc^2."
)


def make_text_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_reference = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_reference})
    })
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(content)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class DocumentCoverageTests(unittest.TestCase):
    def test_pdf_extraction_reads_text_and_rejects_invalid_input(self):
        pdf_bytes = make_text_pdf("PDF extraction marker")
        pages, error = extract_pdf_pages(pdf_bytes)
        self.assertIsNone(error)
        self.assertEqual(len(pages), 1)
        self.assertIn("PDF extraction marker", pages[0].text)

        pages, error = extract_pdf_pages(b"not a PDF")
        self.assertEqual(pages, [])
        self.assertIsNotNone(error)

    def test_summary_sends_all_long_document_chunks(self):
        prompts = []

        def fake_response(prompt):
            prompts.append(prompt)
            if "Create a clear, structured summary" in prompt:
                return "## Overview\nSummary"
            return f"Notes from chunk {len(prompts)}"

        result = summarize_documents(
            [{"filename": "coverage.pdf", "text": COVERAGE_TEXT}],
            "Detailed",
            fake_response,
        )

        self.assertIn("## Overview", result)
        source_prompts = "\n".join(prompts)
        self.assertTrue(
            all(marker in source_prompts for marker in SOURCE_MARKERS),
            "Summary generation did not receive all source markers.",
        )

    def test_mcq_prompt_covers_source_and_requests_distribution(self):
        prompts = []
        questions = [
            {
                "question": f"Question {index + 1}?",
                "options": ["First", "Second", "Third", "Fourth"],
                "correct_answer": "A",
                "explanation": "Supported by the PDF.",
            }
            for index in range(5)
        ]

        result = generate_mcqs(
            [{"filename": "coverage.pdf", "text": COVERAGE_TEXT}],
            5,
            "Medium",
            lambda prompt: prompts.append(prompt) or json.dumps({"questions": questions}),
        )

        self.assertEqual(len(result), 5)
        normalized_prompt = " ".join(prompts[0].split())
        self.assertTrue(
            all(marker in prompts[0] for marker in SOURCE_MARKERS),
            "MCQ generation did not receive all source markers.",
        )
        self.assertIn("beginning, middle, and ending sections", normalized_prompt)

    def test_flashcard_prompt_covers_source_and_requests_distribution(self):
        prompts = []
        cards = [
            {"front": f"Question {index + 1}", "back": f"Answer {index + 1}"}
            for index in range(FLASHCARD_COUNT)
        ]

        result = generate_flashcards(
            [{"filename": "coverage.pdf", "text": COVERAGE_TEXT}],
            lambda prompt: prompts.append(prompt) or json.dumps({"cards": cards}),
        )

        self.assertEqual(len(result), FLASHCARD_COUNT)
        normalized_prompt = " ".join(prompts[0].split())
        self.assertTrue(
            all(marker in prompts[0] for marker in SOURCE_MARKERS),
            "Flashcard generation did not receive all source markers.",
        )
        self.assertIn("beginning, middle, and ending sections", normalized_prompt)

    def test_rag_uses_retrieved_text_and_returns_its_source(self):
        class FakeEmbeddings:
            def embed_question(self, question):
                self.assert_question = question
                return [1.0, 0.0]

        class FakeStore:
            def search(self, embedding, limit):
                self.query = (embedding, limit)
                return [{
                    "text": "The document states that the answer is 42.",
                    "metadata": {"filename": "coverage.pdf", "page_number": 7},
                }]

        embeddings = FakeEmbeddings()
        store = FakeStore()
        prompts = []
        service = RAGService(
            embeddings,
            store,
            lambda prompt: prompts.append(prompt) or "42",
        )
        answer, sources = service.answer_question("What is the answer?")

        self.assertEqual(answer, "42")
        self.assertEqual(embeddings.assert_question, "What is the answer?")
        self.assertEqual(store.query, ([1.0, 0.0], 5))
        self.assertIn("The document states that the answer is 42.", prompts[0])
        self.assertEqual(sources, [{"filename": "coverage.pdf", "page_number": 7}])

    def test_theme_css_contains_dark_and_light_palettes(self):
        dark_css = THEME_CSS.substitute(THEMES["dark"])
        light_css = THEME_CSS.substitute(THEMES["light"])

        self.assertIn("--sm-background: #0B1020", dark_css)
        self.assertIn("--sm-background: #F4F6FB", light_css)
        self.assertIn("background: var(--sm-main-surface) !important", light_css)


if __name__ == "__main__":
    unittest.main()
