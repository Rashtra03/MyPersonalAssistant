"""Unit tests for theme_manager.py (no Qt dependency required)."""

import json
from pathlib import Path

import pytest

import jugnu_core
from theme_manager import (
    COLOR_KEYS,
    DEFAULT_DARK_COLORS,
    DEFAULT_FONT_SIZE,
    DEFAULT_LIGHT_COLORS,
    FONT_SIZE_MAX,
    FONT_SIZE_MIN,
    ThemeManager,
    ThemePalette,
    get_builtin_themes,
    is_valid_hex_color,
    normalize_hex_color,
    validate_theme_data,
)


def _sample_palette(name="Ocean", base="dark", **overrides):
    colors = dict(DEFAULT_DARK_COLORS if base == "dark" else DEFAULT_LIGHT_COLORS)
    colors.update(overrides.pop("colors", {}))
    return ThemePalette(name=name, base=base, colors=colors, **overrides)


# ---------- Color helpers ----------

@pytest.mark.parametrize("color", ["#000000", "#FFFFFF", "#8b6cf0", " #12AbCd "])
def test_is_valid_hex_color_accepts_valid(color):
    assert is_valid_hex_color(color) is True


@pytest.mark.parametrize("color", ["", "#FFF", "8B6CF0", "#12345G", "red", "#1234567", None, 123])
def test_is_valid_hex_color_rejects_invalid(color):
    assert is_valid_hex_color(color) is False


def test_normalize_hex_color():
    assert normalize_hex_color(" #8b6cf0 ") == "#8B6CF0"
    with pytest.raises(ValueError):
        normalize_hex_color("not-a-color")


# ---------- Built-in defaults match jugnu_core ----------

def test_builtin_palettes_match_jugnu_core():
    assert DEFAULT_DARK_COLORS == jugnu_core.DARK
    assert DEFAULT_LIGHT_COLORS == jugnu_core.LIGHT

    builtins = get_builtin_themes()
    assert set(builtins.keys()) == {"dark", "light"}
    assert builtins["dark"].validate() == []
    assert builtins["light"].validate() == []


# ---------- Validation ----------

def test_validate_theme_data_valid():
    data = _sample_palette().to_dict()
    assert validate_theme_data(data) == []


def test_validate_theme_data_non_dict():
    assert validate_theme_data("bad") == ["Theme data must be a JSON object."]


def test_validate_theme_data_catches_errors():
    bad_colors = dict(DEFAULT_DARK_COLORS)
    bad_colors["accent"] = "#XYZ"
    del bad_colors["bg"]

    errors = validate_theme_data({
        "name": "   ",
        "base": "solarized",
        "font_size": FONT_SIZE_MAX + 5,
        "font_family": 42,
        "colors": bad_colors,
    })

    assert any("name" in e for e in errors)
    assert any("base" in e for e in errors)
    assert any("font_size" in e for e in errors)
    assert any("font_family" in e for e in errors)
    assert any("'bg'" in e for e in errors)
    assert any("'accent'" in e for e in errors)


def test_validate_theme_data_rejects_bool_font_size():
    data = _sample_palette().to_dict()
    data["font_size"] = True
    errors = validate_theme_data(data)
    assert any("font_size" in e for e in errors)


def test_validate_theme_data_rejects_too_small_font_size():
    data = _sample_palette().to_dict()
    data["font_size"] = FONT_SIZE_MIN - 1
    errors = validate_theme_data(data)
    assert any("font_size" in e for e in errors)


# ---------- ThemePalette & QSS generation ----------

def test_palette_round_trip_and_copy():
    original = _sample_palette(
        name="Midnight Cyan",
        font_size=12,
        font_family="Segoe UI",
        colors={"accent": "#00bcd4", "accent2": "#ff4081"},
    )
    rebuilt = ThemePalette.from_dict(original.to_dict())
    assert rebuilt == original
    assert rebuilt.colors["accent"] == "#00BCD4"

    cloned = original.copy(name="Midnight Cyan 2")
    assert cloned.name == "Midnight Cyan 2"
    cloned.colors["accent"] = "#112233"
    assert original.colors["accent"] == "#00BCD4"


def test_palette_from_dict_invalid_raises():
    with pytest.raises(ValueError):
        ThemePalette.from_dict({"name": ""})


def test_generate_qss_contains_palette_and_typography():
    palette = _sample_palette(
        name="Emerald",
        font_size=11,
        font_family="Inter",
        colors={"accent": "#10B981", "accent2": "#059669", "bg": "#0B1F17"},
    )
    qss = palette.generate_qss()

    assert "Emerald" in qss
    assert "#10B981" in qss
    assert "#059669" in qss
    assert "#0B1F17" in qss
    assert 'font-family: "Inter";' in qss
    assert "font-size: 11pt;" in qss
    assert "QPushButton" in qss
    assert "#sidebar" in qss
    assert "#header" in qss
    assert '#bubble[role="user"]' in qss
    assert '#bubble[role="assistant"]' in qss
    assert "QDialog#commandPalette" in qss


def test_generate_qss_omits_font_family_when_empty():
    qss = _sample_palette(font_family="").generate_qss()
    assert "font-family:" not in qss
    assert f"font-size: {DEFAULT_FONT_SIZE}pt;" in qss


def test_generate_qss_invalid_palette_raises():
    palette = _sample_palette()
    palette.colors["accent"] = "invalid"
    with pytest.raises(ValueError):
        palette.generate_qss()


# ---------- ThemeManager persistence & lifecycle ----------

def test_manager_defaults_when_file_missing(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    assert mgr.list_themes() == ["dark", "light"]
    assert mgr.list_custom_themes() == []
    assert mgr.get_active_theme().name == "dark"
    assert mgr.is_builtin("dark") is True
    assert mgr.is_builtin("light") is True


def test_manager_save_reload_and_activate(tmp_path: Path):
    themes_file = tmp_path / "themes.json"
    mgr = ThemeManager(themes_file)
    custom = _sample_palette(
        name="Sunset",
        font_size=13,
        colors={"accent": "#F97316", "accent2": "#EF4444"},
    )

    mgr.save_theme(custom, set_active=True)
    assert themes_file.exists()
    assert "Sunset" in mgr.list_themes()
    assert mgr.get_active_theme().name == "Sunset"

    reloaded = ThemeManager(themes_file)
    assert reloaded.list_custom_themes() == ["Sunset"]
    active = reloaded.get_active_theme()
    assert active.name == "Sunset"
    assert active.font_size == 13
    assert active.colors["accent"] == "#F97316"


def test_manager_protects_builtin_themes(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    with pytest.raises(ValueError):
        mgr.save_theme(_sample_palette(name="dark"))
    with pytest.raises(ValueError):
        mgr.delete_theme("light")


def test_manager_delete_active_falls_back_to_dark(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    mgr.save_theme(_sample_palette(name="Temp"), set_active=True)
    assert mgr.active_theme == "Temp"

    assert mgr.delete_theme("Temp") is True
    assert mgr.delete_theme("Temp") is False
    assert mgr.active_theme == "dark"
    assert "Temp" not in mgr.list_themes()


def test_manager_reset_theme_and_reset_all(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    mgr.save_theme(_sample_palette(name="A"), set_active=True)
    mgr.save_theme(_sample_palette(name="B"))

    reset_light = mgr.reset_theme("light")
    assert reset_light.name == "light"
    assert mgr.active_theme == "light"

    with pytest.raises(ValueError):
        mgr.reset_theme("unknown")

    mgr.reset_all()
    assert mgr.active_theme == "dark"
    assert mgr.list_custom_themes() == []


def test_manager_export_qss(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    mgr.save_theme(_sample_palette(name="Mint", colors={"accent": "#2DD4BF"}))

    out = mgr.export_qss("Mint", tmp_path / "exports" / "mint.qss")
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "#2DD4BF" in content


def test_manager_handles_corrupted_json_gracefully(tmp_path: Path):
    themes_file = tmp_path / "themes.json"
    themes_file.write_text("{not valid json", encoding="utf-8")

    mgr = ThemeManager(themes_file)
    assert mgr.list_themes() == ["dark", "light"]
    assert mgr.active_theme == "dark"


def test_manager_skips_invalid_entries_on_load(tmp_path: Path):
    themes_file = tmp_path / "themes.json"
    valid = _sample_palette(name="Good").to_dict()
    invalid = {"name": "Bad", "colors": {"accent": "oops"}}
    themes_file.write_text(
        json.dumps({"active_theme": "Bad", "themes": {"Good": valid, "Bad": invalid}}),
        encoding="utf-8",
    )

    mgr = ThemeManager(themes_file)
    assert mgr.list_custom_themes() == ["Good"]
    assert mgr.active_theme == "dark"
    assert all(k in mgr.get_theme("Good").colors for k in COLOR_KEYS)


def test_manager_unknown_theme_raises_key_error(tmp_path: Path):
    mgr = ThemeManager(tmp_path / "themes.json")
    with pytest.raises(KeyError):
        mgr.get_theme("does-not-exist")
    with pytest.raises(KeyError):
        mgr.set_active_theme("does-not-exist")
