from app.domain.repositories.rag.rag_repository import RagRepository


DEFAULT_RAG_KB: dict[str, list[str]] = {
    "launch": [
        "Product launches work better when audience, channel, and CTA are defined before content production.",
        "A simple launch plan uses teaser, reveal, and follow-up phases with clear KPIs.",
    ],
    "campaign": [
        "Campaign messaging should map one core value proposition per audience segment.",
        "Track campaign outcomes with leading (CTR) and lagging (conversion/revenue) indicators.",
    ],
    "ads": [
        "Ad creative testing should isolate one variable at a time to attribute performance changes.",
    ],
}


class LocalRagRepository(RagRepository):
    def __init__(self, knowledge_base: dict[str, list[str]] | None = None) -> None:
        self._knowledge_base = knowledge_base or DEFAULT_RAG_KB

    async def add_content(self, content: str, content_type: str = "text") -> int:
        key = "custom"
        self._knowledge_base.setdefault(key, [])
        normalized = " ".join(content.split())
        if normalized:
            self._knowledge_base[key].append(normalized)
            return 1
        return 0

    async def retrieve_context(self, query: str) -> list[str]:
        lowered_query = query.lower()
        snippets: list[str] = []
        for keyword, values in self._knowledge_base.items():
            if keyword in lowered_query:
                snippets.extend(values)
        return snippets
