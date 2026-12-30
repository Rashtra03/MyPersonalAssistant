"""Custom QSS Theme & Accent Palette Manager for JUGNU.

Pure Python (no Qt dependency) so themes can be loaded, validated, persisted,
and compiled into Qt Style Sheets from both the desktop app and headless tests.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

DEFAULT_THEMES_FILE = "themes.json"

FONT_SIZE_MIN = 7
FONT_SIZE_MAX = 20
DEFAULT_FONT_SIZE = 10

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

COLOR_KEYS: Tuple[str, ...] = (
    "bg",
    "sidebar",
    "panel",
    "text",
    "muted",
    "accent",
    "accent2",
    "user",
    "assistant",
    "entry",
    "border",
    "danger",
    "code",
    "inline_code",
)

# Exact defaults matching jugnu_core.DARK / dark.qss and jugnu_core.LIGHT / light.qss.
DEFAULT_DARK_COLORS: Dict[str, str] = {
    "bg": "#191728",
    "sidebar": "#211D35",
    "panel": "#28223D",
    "text": "#F4EEFF",
    "muted": "#B7A9D8",
    "accent": "#8B6CF0",
    "accent2": "#D946A6",
    "user": "#34365A",
    "assistant": "#2A2440",
    "entry": "#2A2440",
    "border": "#463A66",
    "danger": "#4B2A40",
    "code": "#17142A",
    "inline_code": "#3A3157",
}

DEFAULT_LIGHT_COLORS: Dict[str, str] = {
    "bg": "#F7F4FF",
    "sidebar": "#EEE8FF",
    "panel": "#FFFFFF",
    "text": "#27213B",
    "muted": "#756B91",
    "accent": "#8B5CF6",
    "accent2": "#EC4899",
    "user": "#E3DCFF",
    "assistant": "#F0EAFB",
    "entry": "#FFFFFF",
    "border": "#D9CFF5",
    "danger": "#FCE7F3",
    "code": "#FFFFFF",
    "inline_code": "#E2D9F7",
}

COLOR_LABELS: Dict[str, str] = {
    "bg": "Background",
    "sidebar": "Sidebar",
    "panel": "Panel / Surface",
    "text": "Primary Text",
    "muted": "Muted Text",
    "accent": "Primary Accent",
    "accent2": "Secondary Accent",
    "user": "User Bubble",
    "assistant": "Assistant Bubble",
    "entry": "Input Field",
    "border": "Border",
    "danger": "Danger Background",
    "code": "Code Block",
    "inline_code": "Inline Code",
}

SUCCESS_COLOR = "#10B981"
STATUS_TEXT_COLOR = "#D1FAE5"


def is_valid_hex_color(value: object) -> bool:
    """Return True if value is a strict #RRGGBB hex color string."""
    return isinstance(value, str) and bool(HEX_COLOR_RE.match(value.strip()))


def normalize_hex_color(value: str) -> str:
    """Normalize a valid #RRGGBB hex color string to uppercase."""
    if not is_valid_hex_color(value):
        raise ValueError(f"Invalid hex color {value!r}; expected format #RRGGBB")
    return value.strip().upper()


def validate_theme_data(data: object) -> List[str]:
    """Validate a raw theme dictionary and return a list of error messages."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["Theme data must be a JSON object."]

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("Theme 'name' must be a non-empty string.")

    base = data.get("base", "dark")
    if base not in ("dark", "light"):
        errors.append(f"Theme 'base' must be 'dark' or 'light', got {base!r}.")

    colors = data.get("colors")
    if not isinstance(colors, dict):
        errors.append("Theme 'colors' must be an object mapping token names to #RRGGBB hex colors.")
    else:
        for key in COLOR_KEYS:
            if key not in colors:
                errors.append(f"Missing required color token: {key!r}.")
            elif not is_valid_hex_color(colors[key]):
                errors.append(
                    f"Invalid color for {key!r}: {colors[key]!r} (expected #RRGGBB)."
                )

    font_size = data.get("font_size", DEFAULT_FONT_SIZE)
    if isinstance(font_size, bool) or not isinstance(font_size, int):
        errors.append(f"'font_size' must be an integer, got {font_size!r}.")
    elif not (FONT_SIZE_MIN <= font_size <= FONT_SIZE_MAX):
        errors.append(
            f"'font_size' must be between {FONT_SIZE_MIN} and {FONT_SIZE_MAX}, got {font_size}."
        )

    font_family = data.get("font_family", "")
    if not isinstance(font_family, str):
        errors.append(f"'font_family' must be a string, got {type(font_family).__name__}.")

    return errors


@dataclass
class ThemePalette:
    """A complete JUGNU theme palette and typography configuration."""

    name: str
    colors: Dict[str, str]
    font_size: int = DEFAULT_FONT_SIZE
    font_family: str = ""
    base: str = "dark"

    def __post_init__(self) -> None:
        self.name = self.name.strip() if isinstance(self.name, str) else ""
        defaults = DEFAULT_LIGHT_COLORS if self.base == "light" else DEFAULT_DARK_COLORS
        merged = dict(defaults)
        if isinstance(self.colors, dict):
            for k, v in self.colors.items():
                if k in COLOR_KEYS:
                    merged[k] = v.strip().upper() if is_valid_hex_color(v) else v
        self.colors = merged

    def validate(self) -> List[str]:
        """Validate this palette and return a list of error messages."""
        return validate_theme_data(self.to_dict())

    def to_dict(self) -> Dict[str, object]:
        """Serialize this palette to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "base": self.base,
            "font_size": self.font_size,
            "font_family": self.font_family,
            "colors": dict(self.colors),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ThemePalette":
        """Create and validate a ThemePalette from a dictionary."""
        errors = validate_theme_data(data)
        if errors:
            raise ValueError("Invalid theme palette: " + "; ".join(errors))
        raw_colors = data["colors"]
        assert isinstance(raw_colors, dict)
        return cls(
            name=str(data["name"]).strip(),
            base=str(data.get("base", "dark")),
            font_size=int(data.get("font_size", DEFAULT_FONT_SIZE)),
            font_family=str(data.get("font_family", "")).strip(),
            colors={k: normalize_hex_color(raw_colors[k]) for k in COLOR_KEYS},
        )

    def copy(self, name: Optional[str] = None) -> "ThemePalette":
        """Return a deep copy of this palette, optionally with a new name."""
        return ThemePalette(
            name=self.name if name is None else name,
            colors=dict(self.colors),
            font_size=self.font_size,
            font_family=self.font_family,
            base=self.base,
        )

    def generate_qss(self) -> str:
        """Render a complete Qt Style Sheet matching JUGNU's dark.qss / light.qss rules."""
        errors = self.validate()
        if errors:
            raise ValueError("Cannot generate QSS for invalid theme: " + "; ".join(errors))

        c = self.colors
        font_family_rule = (
            f'    font-family: "{self.font_family}";\n' if self.font_family else ""
        )
        base_pt = self.font_size
        small_pt = max(FONT_SIZE_MIN, base_pt - 1)
        tiny_pt = max(FONT_SIZE_MIN, base_pt - 2)
        chip_pt = max(FONT_SIZE_MIN, base_pt - 1.5)
        input_px = max(10, base_pt + 2)
        palette_px = max(11, base_pt + 3)

        return f"""/* JUGNU custom theme: {self.name} (base: {self.base}) */

QMainWindow, QDialog, #content, #messages {{
    background: {c["bg"]};
}}
QWidget {{
    color: {c["text"]};
{font_family_rule}    font-size: {base_pt}pt;
}}
QToolTip {{
    background: {c["panel"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
}}

/* ---------- Buttons ---------- */
QPushButton {{
    background: {c["accent"]};
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {c["accent2"]};
}}
QPushButton:pressed {{
    background: {c["accent"]};
}}
QPushButton:disabled {{
    background: {c["border"]};
    color: {c["muted"]};
}}
QPushButton:focus {{
    outline: none;
}}
QPushButton[variant="danger"] {{
    background: {c["danger"]};
    color: {c["accent2"]};
}}
QPushButton[variant="danger"]:hover {{
    color: {c["text"]};
}}
QPushButton[variant="stop"] {{
    background: {c["accent2"]};
    padding: 4px 12px;
}}
QPushButton[variant="stop"]:hover {{
    background: {c["danger"]};
    color: {c["accent2"]};
}}
/* Document attachment */
QPushButton#attachBtn {{
    background: {c["sidebar"]};
    color: {c["text"]};
    font-size: {base_pt + 4}pt;
    padding: 0;
}}
QPushButton#attachBtn:hover {{
    background: {c["border"]};
    color: {c["accent"]};
}}
QFrame#attachmentChip {{
    background: {c["sidebar"]};
    border-radius: 6px;
    border: 1px solid {c["border"]};
}}
QFrame#attachmentChip QLabel {{
    color: {c["text"]};
    font-size: {chip_pt:g}pt;
    font-weight: 500;
}}
QFrame#attachmentChip QPushButton {{
    background: transparent;
    color: {c["muted"]};
    font-size: {tiny_pt}pt;
    font-weight: bold;
    border-radius: 9px;
    padding: 0;
}}
QFrame#attachmentChip QPushButton:hover {{
    background: {c["danger"]};
    color: {c["accent2"]};
}}
/* Model switcher */
QPushButton#modelBtn {{
    background: transparent;
    color: {c["accent"]};
    border: 1px solid {c["border"]};
    border-radius: 6px;
    padding: 4px 10px;
    font-size: {chip_pt:g}pt;
    font-weight: 600;
}}
QPushButton#modelBtn:hover {{
    background: {c["sidebar"]};
}}
/* Small text buttons inside a chat bubble (Copy, Read aloud). */
QPushButton[variant="ghost"] {{
    background: transparent;
    color: {c["muted"]};
    border-radius: 6px;
    padding: 1px 6px;
    font-size: {tiny_pt}pt;
}}
QPushButton[variant="ghost"]:hover {{
    background: {c["border"]};
    color: {c["accent"]};
}}
QPushButton[variant="ghost"]:disabled {{
    background: transparent;
    color: {c["border"]};
}}
QPushButton[variant="ghost"][state="copied"] {{
    color: {SUCCESS_COLOR};
}}

/* ---------- Sidebar ---------- */
#sidebar {{
    background: {c["sidebar"]};
}}
#brand {{
    color: {c["accent"]};
    font-size: {base_pt + 12}pt;
    font-weight: 700;
}}
#tagline, #historyLabel {{
    color: {c["muted"]};
    font-size: {small_pt}pt;
}}
#historyLabel {{
    font-weight: 600;
}}
#historyList {{
    background: transparent;
    border: none;
    outline: none;
    font-size: {small_pt}pt;
}}
#historyList::item {{
    border-radius: 6px;
    padding: 6px 8px;
}}
#historyList::item:hover {{
    background: {c["border"]};
}}
#historyList::item:selected {{
    background: {c["accent"]};
    color: white;
}}

/* ---------- Header ---------- */
#header {{
    background: {c["accent"]};
}}
#headerTitle {{
    color: white;
    font-size: {base_pt + 5}pt;
    font-weight: 700;
}}
#status {{
    color: {STATUS_TEXT_COLOR};
    font-size: {small_pt}pt;
    font-weight: 600;
}}

/* ---------- Chat ---------- */
#chatScroll {{
    background: {c["bg"]};
    border: none;
}}
#bubble[role="user"] {{
    background: {c["user"]};
    border-radius: 12px;
}}
#bubble[role="assistant"] {{
    background: {c["assistant"]};
    border-radius: 12px;
}}
#bubbleName {{
    color: {c["accent"]};
    font-size: {small_pt}pt;
    font-weight: 600;
}}
#bubbleTime {{
    color: {c["muted"]};
    font-size: {tiny_pt}pt;
}}
#bubbleText {{
    background: transparent;
    border: none;
    selection-background-color: {c["accent"]};
    selection-color: white;
}}
#welcomeTitle {{
    font-size: {base_pt + 13}pt;
    font-weight: 700;
}}
#welcomeTagline {{
    color: {c["muted"]};
    font-size: {base_pt + 2}pt;
}}
#welcomePrompt, #welcomeEmoji {{
    color: {c["accent"]};
    font-size: {base_pt + 2}pt;
}}
#welcomeEmoji {{
    font-size: 64pt;
}}

/* ---------- Input and dialogs ---------- */
QPlainTextEdit, QLineEdit {{
    background: {c["entry"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    border-radius: 10px;
    padding: 8px;
    selection-background-color: {c["accent"]};
    selection-color: white;
}}
QPlainTextEdit:focus, QLineEdit:focus {{
    border: 1px solid {c["accent"]};
}}
QLineEdit#searchEntry {{
    padding: 6px 10px;
    font-size: {input_px}px;
    border-radius: 8px;
    margin-bottom: 2px;
}}
QLabel[variant="field"] {{
    font-weight: 600;
}}
QComboBox {{
    background: {c["panel"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    border-radius: 8px;
    padding: 6px 10px;
}}
QComboBox:hover {{
    border: 1px solid {c["accent"]};
}}
QComboBox QAbstractItemView {{
    background: {c["panel"]};
    color: {c["text"]};
    selection-background-color: {c["accent"]};
    selection-color: white;
    border: 1px solid {c["border"]};
}}
QSlider::groove:horizontal {{
    background: {c["border"]};
    height: 6px;
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {c["accent"]};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {c["accent"]};
    width: 16px;
    margin: -5px 0;
    border-radius: 8px;
}}
QSlider::handle:horizontal:hover {{
    background: {c["accent2"]};
}}
QMenu {{
    background: {c["panel"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 18px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {c["accent"]};
    color: white;
}}
QMenu::item:disabled {{
    color: {c["muted"]};
}}

/* ---------- Scroll bars ---------- */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c["border"]};
    border-radius: 3px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c["muted"]};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0;
}}

/* ---------- Command Palette & Shortcuts Dialog ---------- */
QDialog#commandPalette, QDialog#shortcutsHelp {{
    background: {c["bg"]};
    border: 1px solid {c["border"]};
    border-radius: 12px;
}}
QLineEdit#paletteSearch {{
    font-size: {palette_px}px;
    padding: 10px 14px;
    border: 1px solid {c["accent"]};
    border-radius: 8px;
    background: {c["entry"]};
    color: {c["text"]};
}}
QListWidget#paletteList {{
    background: {c["panel"]};
    border: 1px solid {c["border"]};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget#paletteList::item {{
    padding: 8px 12px;
    border-radius: 6px;
    color: {c["text"]};
    margin-bottom: 2px;
}}
QListWidget#paletteList::item:selected {{
    background: {c["accent"]};
    color: white;
}}
QListWidget#paletteList::item:hover:!selected {{
    background: {c["assistant"]};
}}
QLabel#paletteFooter {{
    color: {c["muted"]};
    font-size: {max(9, base_pt + 1)}px;
}}
"""


def get_builtin_themes() -> Dict[str, ThemePalette]:
    """Return fresh copies of the built-in dark and light theme palettes."""
    return {
        "dark": ThemePalette(
            name="dark",
            base="dark",
            font_size=DEFAULT_FONT_SIZE,
            colors=dict(DEFAULT_DARK_COLORS),
        ),
        "light": ThemePalette(
            name="light",
            base="light",
            font_size=DEFAULT_FONT_SIZE,
            colors=dict(DEFAULT_LIGHT_COLORS),
        ),
    }


class ThemeManager:
    """Loads, validates, persists, and generates QSS for custom JUGNU themes."""

    def __init__(self, themes_file: Union[str, Path] = DEFAULT_THEMES_FILE) -> None:
        self.themes_file = Path(themes_file)
        self._builtins: Dict[str, ThemePalette] = get_builtin_themes()
        self._custom: Dict[str, ThemePalette] = {}
        self.active_theme: str = "dark"
        self.load()

    def is_builtin(self, name: str) -> bool:
        return name in self._builtins

    def list_themes(self) -> List[str]:
        """Return all available theme names (built-in themes first, then sorted custom)."""
        return list(self._builtins.keys()) + sorted(self._custom.keys())

    def list_custom_themes(self) -> List[str]:
        """Return sorted names of user-defined custom themes."""
        return sorted(self._custom.keys())

    def get_theme(self, name: str) -> ThemePalette:
        """Return a copy of the named theme palette."""
        if name in self._builtins:
            return self._builtins[name].copy()
        if name in self._custom:
            return self._custom[name].copy()
        raise KeyError(f"Unknown theme: {name!r}")

    def get_active_theme(self) -> ThemePalette:
        """Return a copy of the currently active theme palette."""
        if self.active_theme in self._builtins or self.active_theme in self._custom:
            return self.get_theme(self.active_theme)
        self.active_theme = "dark"
        return self.get_theme("dark")

    def set_active_theme(self, name: str) -> ThemePalette:
        """Activate an existing theme and persist the selection."""
        palette = self.get_theme(name)
        self.active_theme = name
        self.save()
        return palette

    def save_theme(self, palette: ThemePalette, set_active: bool = False) -> ThemePalette:
        """Validate and persist a custom theme palette."""
        errors = palette.validate()
        if errors:
            raise ValueError("Invalid theme palette: " + "; ".join(errors))
        if self.is_builtin(palette.name):
            raise ValueError(
                f"Cannot overwrite built-in theme {palette.name!r}; choose a different name."
            )
        stored = ThemePalette.from_dict(palette.to_dict())
        self._custom[stored.name] = stored
        if set_active:
            self.active_theme = stored.name
        self.save()
        return stored.copy()

    def delete_theme(self, name: str) -> bool:
        """Delete a custom theme. Raises ValueError for built-in themes."""
        if self.is_builtin(name):
            raise ValueError(f"Cannot delete built-in theme {name!r}.")
        if name not in self._custom:
            return False
        del self._custom[name]
        if self.active_theme == name:
            self.active_theme = "dark"
        self.save()
        return True

    def reset_theme(self, base: str = "dark") -> ThemePalette:
        """Reset the active theme to the specified built-in default ('dark' or 'light')."""
        if base not in self._builtins:
            raise ValueError(f"Default theme must be 'dark' or 'light', got {base!r}.")
        self.active_theme = base
        self.save()
        return self._builtins[base].copy()

    def reset_all(self) -> None:
        """Remove all custom themes and reset active theme to 'dark'."""
        self._custom.clear()
        self.active_theme = "dark"
        self.save()

    def generate_qss(self, name: Optional[str] = None) -> str:
        """Generate Qt Style Sheet text for the named theme (or the active theme)."""
        palette = self.get_active_theme() if name is None else self.get_theme(name)
        return palette.generate_qss()

    def export_qss(self, name: str, output_path: Union[str, Path]) -> Path:
        """Write a theme's generated QSS to disk."""
        qss = self.generate_qss(name)
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(qss, encoding="utf-8")
        return target

    def load(self) -> None:
        """Load custom themes and active selection from themes_file if it exists."""
        self._custom = {}
        self.active_theme = "dark"
        if not self.themes_file.exists():
            return
        try:
            raw = json.loads(self.themes_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, dict):
            return

        raw_themes = raw.get("themes", {})
        if isinstance(raw_themes, dict):
            for name, entry in raw_themes.items():
                if not isinstance(entry, dict):
                    continue
                candidate = dict(entry)
                candidate.setdefault("name", name)
                if self.is_builtin(str(candidate.get("name", ""))):
                    continue
                try:
                    palette = ThemePalette.from_dict(candidate)
                except ValueError:
                    continue
                self._custom[palette.name] = palette

        active = raw.get("active_theme", "dark")
        if isinstance(active, str) and (active in self._builtins or active in self._custom):
            self.active_theme = active

    def save(self) -> None:
        """Atomically persist custom themes and active selection to themes_file."""
        payload = {
            "active_theme": self.active_theme,
            "themes": {name: palette.to_dict() for name, palette in sorted(self._custom.items())},
        }
        self.themes_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.themes_file.parent),
            prefix=".themes_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp_path, self.themes_file)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
