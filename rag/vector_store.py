"""Local persistent Chroma store + species-aware retriever (hashing embeddings, no model download)."""
from __future__ import annotations

from dataclasses import dataclass, field

from config import Settings, load_settings
from rag.ingest import Chunk, load_corpus


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict
    score: float  # cosine similarity, 0..1 (higher = closer)


@dataclass
class IndexReport:
    files: int = 0
    chunks: int = 0
    warnings: list[str] = field(default_factory=list)


class VectorStore:
    """Chroma wrapper using the built-in hashing embedder from ``rag.embeddings``."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            from rag.embeddings import HashingEmbeddingFunction

            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(self.settings.chroma_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = client.get_or_create_collection(
                self.settings.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=HashingEmbeddingFunction(),
            )
        return self._collection

    def count(self) -> int:
        return self.collection.count()

    def index(self, chunks: list[Chunk], reset: bool = False) -> None:
        if reset and self.collection.count():
            self.collection.delete(ids=self.collection.get(include=[])["ids"])
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata for c in batch],
            )

    def rebuild(self) -> IndexReport:
        """Re-read ``data/papers`` and rebuild the index from scratch."""
        s = self.settings
        chunks, warnings, n_files = load_corpus(s.papers_dir, s.chunk_words, s.chunk_overlap)
        self.index(chunks, reset=True)
        return IndexReport(n_files, len(chunks), warnings)

    def ensure_indexed(self) -> IndexReport:
        """Index on first run; otherwise reuse the persisted index."""
        if self.count() == 0:
            return self.rebuild()
        return IndexReport(files=0, chunks=self.count())

    def search(self, query: str, species: str | None = None, top_k: int | None = None) -> list[RetrievedChunk]:
        """Top-k chunks for ``query``, keeping only chunks tagged for ``species`` or "all"."""
        top_k = top_k or self.settings.top_k
        total = self.count()
        if total == 0:
            return []
        res = self.collection.query(
            query_texts=[query],
            n_results=min(total, top_k * 4),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[RetrievedChunk] = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            tagged = str(meta.get("species", "all")).split(",")
            if species and "all" not in tagged and species not in tagged:
                continue
            hits.append(RetrievedChunk(doc, meta, max(0.0, 1.0 - float(dist))))
        return hits[:top_k]
