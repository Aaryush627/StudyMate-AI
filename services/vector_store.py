"""Persistent Chroma storage for PDF chunks and their embeddings."""

import chromadb


class ChromaVectorStore:
    def __init__(self, persist_directory: str):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="studymate_pdf_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def has_document(self, document_id: str) -> bool:
        result = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        return bool(result["ids"])

    def add_document(self, chunks, embeddings) -> None:
        if not chunks:
            return

        self.collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def search(self, question_embedding: list[float], limit: int = 5) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []

        result = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=min(limit, count),
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        return [
            {
                "text": text,
                "metadata": metadata,
                "distance": distances[index] if index < len(distances) else None,
            }
            for index, (text, metadata) in enumerate(zip(documents, metadatas))
        ]

    def list_documents(self) -> list[dict]:
        result = self.collection.get(include=["metadatas"])
        documents_by_id = {}

        for metadata in result.get("metadatas", []) or []:
            document_id = metadata.get("document_id")
            if document_id:
                documents_by_id[document_id] = {
                    "document_id": document_id,
                    "filename": metadata.get("filename", "Unknown PDF"),
                }

        return sorted(
            documents_by_id.values(),
            key=lambda document: (document["filename"].lower(), document["document_id"]),
        )

    def remove_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})