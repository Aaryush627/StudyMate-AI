"""Generate document and question embeddings with the Gemini API."""

from google.genai import types

from services.pdf_processor import PDFChunk


class EmbeddingError(RuntimeError):
    """Raised when Gemini cannot create an embedding."""


class GeminiEmbeddingService:
    def __init__(
        self,
        client,
        model_name: str = "gemini-embedding-2",
        output_dimensions: int = 768,
    ):
        self.client = client
        self.model_name = model_name
        self.output_dimensions = output_dimensions

    def embed_documents(self, chunks: list[PDFChunk]) -> list[list[float]]:
        """Embed chunks in small batches, keeping one vector per chunk."""
        vectors = []
        batch_size = 8

        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                contents = [
                    types.Content(
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"title: {chunk.metadata['filename']} | "
                                    f"text: {chunk.text}"
                                )
                            )
                        ]
                    )
                    for chunk in batch
                ]
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.output_dimensions
                    ),
                )
                batch_vectors = [
                    embedding.values or []
                    for embedding in (response.embeddings or [])
                ]

                if len(batch_vectors) != len(batch) or any(
                    not vector for vector in batch_vectors
                ):
                    raise EmbeddingError(
                        "Gemini returned an incomplete document embedding response."
                    )

                vectors.extend(batch_vectors)
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError(
                "Gemini could not create document embeddings. Check the API key, "
                "embedding model, network connection, and quota."
            ) from error

        return vectors

    def embed_question(self, question: str) -> list[float]:
        """Embed a question using Gemini's documented question-answering prefix."""
        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=f"task: question answering | query: {question}",
                config=types.EmbedContentConfig(
                    output_dimensionality=self.output_dimensions
                ),
            )
            embeddings = response.embeddings or []
            if not embeddings or not embeddings[0].values:
                raise EmbeddingError("Gemini returned an empty question embedding.")
            return embeddings[0].values
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError(
                "Gemini could not embed the question. Check the API key, "
                "embedding model, network connection, and quota."
            ) from error