"""Unit tests for structured date-range, model, and tag filters in search_engine.py."""
from search_engine import ParsedQuery, SearchEngine


SAMPLE_CHATS = [
    {
        "id": "c1",
        "title": "Python Tips",
        "model": "llama3:8b",
        "tags": ["python", "coding"],
        "created_at": "2026-01-10T09:00:00",
        "messages": [{"role": "user", "content": "Explain list comprehensions"}],
    },
    {
        "id": "c2",
        "title": "SQL Notes",
        "model": "mistral:7b",
        "tags": ["sql", "db"],
        "created_at": "2026-03-15T14:30:00",
        "messages": [{"role": "assistant", "content": "Use indexes on foreign keys"}],
    },
    {
        "id": "c3",
        "title": "Async Python",
        "model": "llama3:8b",
        "tags": ["python", "async"],
        "created_at": "2026-06-20T18:00:00",
        "messages": [{"role": "user", "content": "How does asyncio gather work?"}],
    },
]


def test_parse_structured_filters():
    pq = ParsedQuery.parse("async after:2026-02-01 before:2026-07-01 model:llama3:8b tag:python")
    assert pq.after_filter == "2026-02-01"
    assert pq.before_filter == "2026-07-01"
    assert pq.model_filter == "llama3:8b"
    assert pq.tag_filters == ["python"]
    assert pq.terms == ["async"]


def test_search_by_date_model_and_tag():
    engine = SearchEngine(SAMPLE_CHATS)

    assert engine.matching_chat_ids("after:2026-03-01") == {"c2", "c3"}
    assert engine.matching_chat_ids("before:2026-03-15") == {"c1", "c2"}
    assert engine.matching_chat_ids("after:2026-02-01 before:2026-05-01") == {"c2"}
    assert engine.matching_chat_ids("model:llama3") == {"c1", "c3"}
    assert engine.matching_chat_ids("model:mistral:7b tag:sql") == {"c2"}
    assert engine.matching_chat_ids("after:2026-02-01 model:llama3 tag:python") == {"c3"}
    assert engine.matching_chat_ids("python after:2026-02-01") == {"c3"}
    assert engine.matching_chat_ids("after:2027-01-01") == set()
