"""Unit tests for batch_processor.py and /batch CLI command."""
import json
import os
import pytest

from assistant import handle_batch_command
from batch_processor import expand_files, export_batch_results, render_template, run_batch


def test_expand_files_deduplicates_globs(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha", encoding="utf-8")
    b.write_text("beta", encoding="utf-8")
    found = expand_files([str(tmp_path / "*.txt"), str(a)])
    assert [os.path.basename(p) for p in found] == ["a.txt", "b.txt"]


def test_render_template_truncates_safely():
    prompt = render_template("Review {{filename}}:\n{{content}}", "app.py", "x" * 500, max_chars=50)
    assert "app.py" in prompt
    assert "...[truncated]" in prompt


def test_run_batch_isolates_errors_and_exports_md_and_json(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("print(1)", encoding="utf-8")
    missing = tmp_path / "missing.py"

    results = run_batch([str(good), str(missing)], "Summarize", lambda p: f"OK:{len(p)}")
    assert results[0]["status"] == "ok" and results[0]["output"].startswith("OK:")
    assert results[1]["status"] == "error" and results[1]["error"]

    md_path = str(tmp_path / "out.md")
    export_batch_results(results, md_path, template="Summarize")
    md = open(md_path, encoding="utf-8").read()
    assert "## good.py (ok)" in md and "## missing.py (error)" in md

    json_path = str(tmp_path / "out.json")
    export_batch_results(results, json_path, template="Summarize")
    data = json.loads(open(json_path, encoding="utf-8").read())
    assert data["count"] == 2 and data["results"][0]["name"] == "good.py"

    with pytest.raises(ValueError, match="Unsupported output format"):
        export_batch_results(results, str(tmp_path / "out.xml"))


def test_cli_handle_batch_command(tmp_path):
    f1 = tmp_path / "one.md"
    f1.write_text("hello world", encoding="utf-8")
    out = tmp_path / "batch.json"

    msg = handle_batch_command(
        f'--files "{f1}" --template "Summary of {{{{filename}}}}" --out "{out}"',
        ask_fn=lambda p: "DONE",
    )
    assert "1/1 file(s) processed" in msg
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["results"][0]["output"] == "DONE"
