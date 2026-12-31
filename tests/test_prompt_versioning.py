"""Unit tests for prompt_library.py versioning, rollback, variable validation, and diff preview."""
import pytest

from prompt_library import PromptLibraryManager, diff_versions, validate_variables


def test_version_history_persistence_and_rollback(tmp_path):
    fp = str(tmp_path / "prompts.json")
    mgr = PromptLibraryManager(filepath=fp)
    tpl = mgr.create_template("Greeter", "Hello {{name}}!\n")
    assert tpl.versions == []

    v2 = mgr.update_template(tpl.id, template_text="Hi {{name}}, role={{role}}!\n")
    assert len(v2.versions) == 1
    assert v2.versions[0]["template_text"] == "Hello {{name}}!\n"

    # Diff shows real change
    diff = diff_versions(v2.versions[0]["template_text"], v2.template_text)
    assert "-Hello {{name}}!" in diff
    assert "+Hi {{name}}, role={{role}}!" in diff

    # Persisted across reload
    reloaded = PromptLibraryManager(filepath=fp)
    assert len(reloaded.get_template(tpl.id).versions) == 1

    # Rollback restores exact previous template
    restored = reloaded.rollback_version(tpl.id)
    assert restored.template_text == "Hello {{name}}!\n"
    assert restored.versions == []

    with pytest.raises(ValueError, match="no saved prior versions"):
        reloaded.rollback_version(tpl.id)


def test_strict_variable_validation(tmp_path):
    mgr = PromptLibraryManager(filepath=str(tmp_path / "prompts.json"))
    tpl = mgr.create_template("Review", "Review {{lang}} code:\n{{code}}\nTone: {{tone=concise}}")

    assert validate_variables(tpl.template_text, {"lang": "Python"}) == ["code"]
    assert validate_variables(tpl.template_text, {"lang": "Python", "code": "x=1"}) == []

    with pytest.raises(ValueError, match="Missing required template variable.*code"):
        mgr.render(tpl.id, {"lang": "Python"}, strict=True)

    rendered = mgr.render(tpl.id, {"lang": "Python", "code": "x=1"}, strict=True)
    assert "Review Python code:" in rendered and "x=1" in rendered
