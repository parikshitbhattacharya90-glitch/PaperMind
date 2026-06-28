from __future__ import annotations

from src.config.parameters import RETRIEVAL_TOP_K
from src.utils.llm import create_llm, invoke_llm


class QnA:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.llm = create_llm()

    def answer(self, question: str, k: int = RETRIEVAL_TOP_K) -> str:
        docs = self.vector_store.similarity_search(question, k=k)
        if not docs:
            return "Not found in document"

        context = "\n\n---\n\n".join(doc.page_content for doc in docs)
        prompt = (
            "Answer only the exact question asked, using only the context below. "
            "Keep the answer human-friendly, brief, and direct. Use one short paragraph for a "
            "simple answer. Use concise bullet points only when the question asks for multiple "
            "items or the direct answer naturally contains multiple separate points. Do not include "
            "related workflows, explanations, or extra details unless the question asks for them. "
            "If the answer is not explicitly supported by the context, reply exactly: "
            "\"Not found in document\".\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
        answer = invoke_llm(self.llm, prompt)
        return answer or "Not found in document"
