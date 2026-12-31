"""Unit tests for response_formatter.py."""
import json

from response_formatter import (
    checklist_to_markdown,
    extract_checklist,
    extract_code_blocks,
    extract_tables,
    table_to_csv,
    table_to_json,
)

SAMPLE_REPLY = """Here is the plan:

| Task | Owner |
| --- | --- |
| Build API | Alice |
| Write tests | Bob |

- [x] Set up repo
- [ ] Push PR

```python
print("hi")
```

```bash
echo ok
```
"""


def test_extract_tables_csv_and_json():
    tables = extract_tables(SAMPLE_REPLY)
    assert len(tables) == 1
    assert tables[0] == [
        {"Task": "Build API", "Owner": "Alice"},
        {"Task": "Write tests", "Owner": "Bob"},
    ]
    csv_out = table_to_csv(tables[0])
    assert csv_out.splitlines() == ["Task,Owner", "Build API,Alice", "Write tests,Bob"]
    assert json.loads(table_to_json(tables[0])) == tables[0]
    assert table_to_csv([]) == ""


def test_extract_checklist():
    items = extract_checklist(SAMPLE_REPLY)
    assert items == [
        {"done": True, "text": "Set up repo"},
        {"done": False, "text": "Push PR"},
    ]
    assert checklist_to_markdown(items) == "- [x] Set up repo\n- [ ] Push PR"


def test_extract_code_blocks():
    all_blocks = extract_code_blocks(SAMPLE_REPLY)
    assert len(all_blocks) == 2
    py_blocks = extract_code_blocks(SAMPLE_REPLY, language="python")
    assert py_blocks == [{"language": "python", "code": 'print("hi")'}]
