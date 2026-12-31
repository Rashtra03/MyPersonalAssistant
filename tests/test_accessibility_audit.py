"""WCAG AA contrast and keyboard-focus audit for dark.qss and light.qss."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    if h.lower() == "white":
        h = "FFFFFF"
    elif h.lower() == "black":
        h = "000000"
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = sorted([_luminance(fg), _luminance(bg)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _rule_colors(qss: str, selector: str) -> dict:
    m = re.search(rf"{re.escape(selector)}\s*\{{([^}}]+)\}}", qss)
    assert m, f"Missing selector {selector}"
    body = m.group(1)
    out = {}
    for prop in ("color", "background"):
        pm = re.search(rf"(?<![-\w]){prop}\s*:\s*(#[0-9A-Fa-f]{{6}}|white|black)\b", body)
        if pm:
            out[prop] = pm.group(1)
    return out


def test_dark_theme_wcag_aa_and_focus_ring():
    qss = open(os.path.join(ROOT, "dark.qss"), encoding="utf-8").read()
    assert "QPushButton:focus" in qss
    assert "outline: none" not in qss.split("QPushButton:focus", 1)[1].split("}", 1)[0]

    btn = _rule_colors(qss, "QPushButton")
    assert contrast_ratio(btn["color"], btn["background"]) >= 4.5
    danger = _rule_colors(qss, 'QPushButton[variant="danger"]')
    assert contrast_ratio(danger["color"], danger["background"]) >= 4.5
    inp = _rule_colors(qss, "QPlainTextEdit, QLineEdit")
    assert contrast_ratio(inp["color"], inp["background"]) >= 4.5
    body = _rule_colors(qss, "QWidget")
    main_bg = _rule_colors(qss, "QMainWindow, QDialog, #content, #messages")
    assert contrast_ratio(body["color"], main_bg["background"]) >= 4.5


def test_light_theme_wcag_aa_and_focus_ring():
    qss = open(os.path.join(ROOT, "light.qss"), encoding="utf-8").read()
    assert "QPushButton:focus" in qss
    assert "outline: none" not in qss.split("QPushButton:focus", 1)[1].split("}", 1)[0]

    btn = _rule_colors(qss, "QPushButton")
    assert contrast_ratio(btn["color"], btn["background"]) >= 4.5
    danger = _rule_colors(qss, 'QPushButton[variant="danger"]')
    assert contrast_ratio(danger["color"], danger["background"]) >= 4.5
    inp = _rule_colors(qss, "QPlainTextEdit, QLineEdit")
    assert contrast_ratio(inp["color"], inp["background"]) >= 4.5
    body = _rule_colors(qss, "QWidget")
    main_bg = _rule_colors(qss, "QMainWindow, QDialog, #content, #messages")
    assert contrast_ratio(body["color"], main_bg["background"]) >= 4.5


def test_keyboard_shortcuts_documented_in_readme():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for key in ("Ctrl+K", "Ctrl+Enter", "Escape", "F1", "Ctrl+N", "Ctrl+F"):
        assert key in readme
