import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from embedding_model import load_embedding_model


class DocumentRetriever:
    def __init__(self, top_k=5):
        self.top_k = top_k
        self.candidate_k = min(20, max(10, top_k * 4))

        print("Chargement de l'index FAISS...")
        self.index = faiss.read_index(
            "embeddings/faiss_index.bin"
        )

        print("Chargement des métadonnées...")
        with open(
            "embeddings/metadata.json",
            "r",
            encoding="utf-8"
        ) as file:
            self.documents = json.load(file)

        print("Préparation de l'index BM25...")

        tokenized_documents = [
            self._tokenize(doc.get("content", ""))
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        print("Chargement du modèle d'embeddings...")
        self.model = load_embedding_model()

        print("Chargement du modèle Cross-Encoder...")
        self.reranker = CrossEncoder(
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        )

        print("Moteur de recherche hybride FAISS + BM25 prêt.")

    @staticmethod
    def _tokenize(text):
        return re.findall(
            r"\b[\wÀ-ÿ]+\b",
            text.lower(),
            flags=re.UNICODE
        )

    def search(self, question):
        if not question or not question.strip():
            return []

        if not self.documents:
            return []

        query_tokens = self._tokenize(question)

        if not query_tokens:
            return []

        candidate_count = min(
            self.candidate_k,
            len(self.documents),
            self.index.ntotal
        )

        # ======================================
        # 1. RECHERCHE SEMANTIQUE AVEC FAISS
        # ======================================

        question_vector = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        question_vector = np.ascontiguousarray(
            question_vector.astype("float32")
        )

        faiss_scores, faiss_indices = self.index.search(
            question_vector,
            candidate_count
        )

        # ======================================
        # 2. RECHERCHE PAR MOTS-CLES AVEC BM25
        # ======================================

        bm25_scores = self.bm25.get_scores(query_tokens)

        bm25_count = min(
            candidate_count,
            len(bm25_scores)
        )

        bm25_indices = np.argsort(
            bm25_scores
        )[::-1]

        bm25_indices = [
            int(idx) for idx in bm25_indices
            if bm25_scores[idx] > 0
        ][:bm25_count]

        # ======================================
        # 3. FUSION DES RESULTATS AVEC RRF
        # ======================================

        rrf_scores = {}
        faiss_score_map = {}
        bm25_score_map = {}

        rrf_constant = 60

        for rank, (score, idx) in enumerate(
            zip(faiss_scores[0], faiss_indices[0]),
            start=1
        ):
            idx = int(idx)

            if idx < 0:
                continue

            rrf_scores[idx] = rrf_scores.get(idx, 0) + (
                1 / (rrf_constant + rank)
            )

            faiss_score_map[idx] = float(score)

        for rank, idx in enumerate(
            bm25_indices,
            start=1
        ):
            idx = int(idx)

            rrf_scores[idx] = rrf_scores.get(idx, 0) + (
                1 / (rrf_constant + rank)
            )

            bm25_score_map[idx] = float(bm25_scores[idx])

        # ======================================
        # 4. RECLASSEMENT AVEC CROSS-ENCODER
        # ======================================

        ranked_indices = sorted(
            rrf_scores,
            key=lambda idx: rrf_scores[idx],
            reverse=True
        )

        candidates = []

        for idx in ranked_indices:
            document = self.documents[idx].copy()
            document["faiss_score"] = faiss_score_map.get(idx)
            document["bm25_score"] = bm25_score_map.get(idx)
            document["hybrid_score"] = float(rrf_scores[idx])
            candidates.append(document)

        pairs = [
            (question, document.get("content", ""))
            for document in candidates
        ]

        rerank_scores = self.reranker.predict(pairs)

        for document, rerank_score in zip(candidates, rerank_scores):
            document["rerank_score"] = float(rerank_score)
            document["score"] = float(rerank_score)

        results = sorted(
            candidates,
            key=lambda document: document["rerank_score"],
            reverse=True
        )[:self.top_k]

        return results


if __name__ == "__main__":
    retriever = DocumentRetriever()

    question = input("\nPose ta question fiscale : ")

    results = retriever.search(question)

    print("\nPassages documentaires trouvés :\n")

    for result in results:
        print("=" * 60)
        print("Document :", result["filename"])
        print("Page :", result["page"])
        print("Catégorie :", result["category"])
        print("Score hybride :", round(result["score"], 5))
        print("Score FAISS :", result["faiss_score"])
        print("Score BM25 :", result["bm25_score"])
        print("Contenu :")
        print(result["content"])
        print()
