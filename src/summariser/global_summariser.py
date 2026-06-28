from __future__ import annotations

import time
from typing import Iterable, List

from langchain_core.documents import Document

from src.config.parameters import SUMMARY_MAX_CHUNKS, SUMMARY_RETRIES
from src.utils.llm import create_llm, invoke_llm
from src.utils.logger import get_logger


logger = get_logger(__name__)


def _limited_chunks(chunks: List[Document]) -> Iterable[Document]:
    return chunks[:SUMMARY_MAX_CHUNKS]


class GlobalSummariser:
    def __init__(self):
        self.llm = create_llm()

    def _summarise_chunk(self, chunk: Document) -> str | None:
        prompt = (
            "Summarize this document chunk in clear, human-friendly bullet points. "
            "Keep the points concise, preserve important names, dates, numbers, and outcomes, "
            "and only use information present in the chunk.\n\n"
            f"Chunk:\n{chunk.page_content}"
        )
        for attempt in range(SUMMARY_RETRIES + 1):
            try:
                return invoke_llm(self.llm, prompt)
            except Exception as exc:
                logger.warning("Chunk summary attempt %s failed: %s", attempt + 1, exc)
                time.sleep(0.75 * (attempt + 1))
        return None

    def summarize(self, chunks: List[Document]) -> str:
        if not chunks:
            return "No document content was found to summarize."

        partial_summaries = []
        for chunk in _limited_chunks(chunks):
            summary = self._summarise_chunk(chunk)
            if summary:
                partial_summaries.append(summary)

        if not partial_summaries:
            return "Summary unavailable. The LLM failed for all chunks."

        combine_prompt = (
            "Create a polished final summary from these chunk summaries. "
            "Use Markdown. Start with a brief overview paragraph when useful, then use concise "
            "bullet points under meaningful headings if the document contains multiple themes. "
            "Keep it readable for a normal user, avoid generic filler, and do not add facts not "
            "present in the summaries.\n\n"
            + "\n\n".join(partial_summaries)
        )
        return invoke_llm(self.llm, combine_prompt)
