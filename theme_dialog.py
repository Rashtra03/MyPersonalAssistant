"""Lightweight PySide6 Custom Theme & QSS Accent Palette Editor with Live Preview."""

from __future__ import annotations

from typing import Callable, Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from theme_manager import (
    COLOR_KEYS,
    COLOR_LABELS,
    FONT_SIZE_MAX,
    FONT_SIZE_MIN,
    ThemeManager,
    ThemePalette,
    is_valid_hex_color,
)


class ThemeEditorDialog(QDialog):
    """Dialog for customizing QSS accent palettes, font sizes, and custom themes."""

    theme_applied = Signal(object)

    def __init__(
        self,
        manager: Optional[ThemeManager] = None,
        parent: Optional[QWidget] = None,
        on_preview: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.manager = manager if manager is not None else ThemeManager()
        self._on_preview = on_preview
        self._original_palette = self.manager.get_active_theme()
        self._original_qss = self._original_palette.generate_qss()
        self._working_palette = self._original_palette.copy()
        self._color_edits: Dict[str, QLineEdit] = {}
        self._color_swatches: Dict[str, QPushButton] = {}
        self._updating_ui = False

        self.setWindowTitle("Theme & Accent Palette Editor")
        self.resize(680, 620)
        self.setMinimumSize(560, 480)

        self._build_ui()
        self._refresh_theme_selector(select_name=self._original_palette.name)
        self._load_palette_into_controls(self._working_palette)
        self._update_preview()

    # ---------- UI construction ----------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Top row: preset selector + theme name + base mode
        top_group = QGroupBox("Theme")
        top_form = QFormLayout(top_group)

        selector_row = QHBoxLayout()
        self.theme_combo = QComboBox()
        self.theme_combo.currentTextChanged.connect(self._on_theme_selected)
        selector_row.addWidget(self.theme_combo, stretch=1)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setProperty("variant", "danger")
        self.delete_btn.clicked.connect(self._on_delete_theme)
        selector_row.addWidget(self.delete_btn)
        top_form.addRow("Preset:", selector_row)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Midnight Cyan")
        self.name_edit.textChanged.connect(self._on_metadata_changed)
        top_form.addRow("Name:", self.name_edit)

        typo_row = QHBoxLayout()
        self.base_combo = QComboBox()
        self.base_combo.addItems(["dark", "light"])
        self.base_combo.currentTextChanged.connect(self._on_metadata_changed)
        typo_row.addWidget(QLabel("Base:"))
        typo_row.addWidget(self.base_combo)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(FONT_SIZE_MIN, FONT_SIZE_MAX)
        self.font_size_spin.setSuffix(" pt")
        self.font_size_spin.valueChanged.connect(self._on_metadata_changed)
        typo_row.addWidget(QLabel("Font Size:"))
        typo_row.addWidget(self.font_size_spin)

        self.font_family_edit = QLineEdit()
        self.font_family_edit.setPlaceholderText("System default")
        self.font_family_edit.textChanged.connect(self._on_metadata_changed)
        typo_row.addWidget(QLabel("Font:"))
        typo_row.addWidget(self.font_family_edit, stretch=1)
        top_form.addRow("Style:", typo_row)

        root.addWidget(top_group)

        # Middle split: color palette editor (left) + live preview (right)
        body = QHBoxLayout()

        palette_group = QGroupBox("Color Palette")
        palette_outer = QVBoxLayout(palette_group)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        palette_widget = QWidget()
        palette_form = QFormLayout(palette_widget)
        palette_form.setSpacing(6)

        for key in COLOR_KEYS:
            row = QHBoxLayout()
            edit = QLineEdit()
            edit.setMaxLength(7)
            edit.setPlaceholderText("#RRGGBB")
            edit.textChanged.connect(lambda text, k=key: self._on_color_text_changed(k, text))

            swatch = QPushButton()
            swatch.setFixedSize(34, 24)
            swatch.setToolTip(f"Pick color for {COLOR_LABELS.get(key, key)}")
            swatch.clicked.connect(lambda _checked=False, k=key: self._pick_color(k))

            row.addWidget(edit, stretch=1)
            row.addWidget(swatch)
            palette_form.addRow(f"{COLOR_LABELS.get(key, key)}:", row)

            self._color_edits[key] = edit
            self._color_swatches[key] = swatch

        scroll.setWidget(palette_widget)
        palette_outer.addWidget(scroll)
        body.addWidget(palette_group, stretch=3)

        # Live preview card
        preview_group = QGroupBox("Live Preview")
        preview_outer = QVBoxLayout(preview_group)
        self.preview_frame = QFrame()
        self.preview_frame.setObjectName("themePreviewRoot")
        self._build_preview_card(self.preview_frame)
        preview_outer.addWidget(self.preview_frame)
        body.addWidget(preview_group, stretch=2)

        root.addLayout(body, stretch=1)

        # Status / validation label
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        # Action buttons
        btn_row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset to Default")
        self.reset_btn.clicked.connect(self._on_reset_to_default)
        btn_row.addWidget(self.reset_btn)

        btn_row.addStretch(1)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.apply_btn = QPushButton("Save & Apply")
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self._on_save_and_apply)
        btn_row.addWidget(self.apply_btn)

        root.addLayout(btn_row)

    def _build_preview_card(self, container: QFrame) -> None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.preview_header = QFrame()
        self.preview_header.setObjectName("header")
        hdr_layout = QHBoxLayout(self.preview_header)
        hdr_layout.setContentsMargins(10, 6, 10, 6)
        title = QLabel("JUGNU")
        title.setObjectName("headerTitle")
        status = QLabel("Ready")
        status.setObjectName("status")
        hdr_layout.addWidget(title)
        hdr_layout.addStretch(1)
        hdr_layout.addWidget(status)
        layout.addWidget(self.preview_header)

        user_bubble = QFrame()
        user_bubble.setObjectName("bubble")
        user_bubble.setProperty("role", "user")
        u_lay = QVBoxLayout(user_bubble)
        u_lay.setContentsMargins(10, 6, 10, 6)
        u_name = QLabel("You")
        u_name.setObjectName("bubbleName")
        u_text = QLabel("Preview my custom accent!")
        u_text.setWordWrap(True)
        u_lay.addWidget(u_name)
        u_lay.addWidget(u_text)
        layout.addWidget(user_bubble)

        assistant_bubble = QFrame()
        assistant_bubble.setObjectName("bubble")
        assistant_bubble.setProperty("role", "assistant")
        a_lay = QVBoxLayout(assistant_bubble)
        a_lay.setContentsMargins(10, 6, 10, 6)
        a_name = QLabel("JUGNU")
        a_name.setObjectName("bubbleName")
        a_text = QLabel("Live preview updates as you edit colors and font size.")
        a_text.setWordWrap(True)
        a_lay.addWidget(a_name)
        a_lay.addWidget(a_text)
        layout.addWidget(assistant_bubble)

        self.preview_input = QLineEdit()
        self.preview_input.setPlaceholderText("Sample message input...")
        self.preview_input.setReadOnly(True)
        layout.addWidget(self.preview_input)

        self.preview_button = QPushButton("Sample Action")
        self.preview_button.setEnabled(True)
        layout.addWidget(self.preview_button)

        layout.addStretch(1)

    # ---------- State synchronization ----------

    def _refresh_theme_selector(self, select_name: Optional[str] = None) -> None:
        self._updating_ui = True
        try:
            self.theme_combo.clear()
            for name in self.manager.list_themes():
                self.theme_combo.addItem(name)
            if select_name:
                idx = self.theme_combo.findText(select_name)
                if idx >= 0:
                    self.theme_combo.setCurrentIndex(idx)
            self._update_delete_button()
        finally:
            self._updating_ui = False

    def _update_delete_button(self) -> None:
        selected = self.theme_combo.currentText()
        self.delete_btn.setEnabled(bool(selected) and not self.manager.is_builtin(selected))

    def _load_palette_into_controls(self, palette: ThemePalette) -> None:
        self._updating_ui = True
        try:
            self._working_palette = palette.copy()
            self.name_edit.setText(palette.name)
            base_idx = self.base_combo.findText(palette.base)
            if base_idx >= 0:
                self.base_combo.setCurrentIndex(base_idx)
            self.font_size_spin.setValue(palette.font_size)
            self.font_family_edit.setText(palette.font_family)
            for key in COLOR_KEYS:
                hex_val = palette.colors.get(key, "")
                self._color_edits[key].setText(hex_val)
                self._paint_swatch(key, hex_val)
        finally:
            self._updating_ui = False

    def _paint_swatch(self, key: str, hex_val: str) -> None:
        swatch = self._color_swatches[key]
        if is_valid_hex_color(hex_val):
            swatch.setStyleSheet(
                f"background: {hex_val}; border: 1px solid #888888; border-radius: 4px;"
            )
        else:
            swatch.setStyleSheet(
                "background: transparent; border: 1px dashed #CC3333; border-radius: 4px;"
            )

    def current_palette(self) -> ThemePalette:
        """Build a ThemePalette from the dialog's current control values."""
        return ThemePalette(
            name=self.name_edit.text().strip(),
            base=self.base_combo.currentText() or "dark",
            font_size=self.font_size_spin.value(),
            font_family=self.font_family_edit.text().strip(),
            colors={key: self._color_edits[key].text().strip() for key in COLOR_KEYS},
        )

    def _update_preview(self) -> None:
        palette = self.current_palette()
        errors = palette.validate()
        if errors:
            self.status_label.setText(errors[0])
            self.status_label.setStyleSheet("color: #EC4899;")
            return

        self.status_label.setText("")
        qss = palette.generate_qss()
        self.preview_frame.setStyleSheet(
            qss + f"\nQFrame#themePreviewRoot {{ background: {palette.colors['bg']}; "
            f"border: 1px solid {palette.colors['border']}; border-radius: 8px; }}"
        )
        if self._on_preview is not None:
            self._on_preview(qss)

    # ---------- Slots ----------

    def _on_theme_selected(self, name: str) -> None:
        if self._updating_ui or not name:
            return
        try:
            palette = self.manager.get_theme(name)
        except KeyError:
            return
        self._load_palette_into_controls(palette)
        self._update_delete_button()
        self._update_preview()

    def _on_metadata_changed(self) -> None:
        if self._updating_ui:
            return
        self._update_preview()

    def _on_color_text_changed(self, key: str, text: str) -> None:
        if self._updating_ui:
            return
        self._paint_swatch(key, text.strip())
        self._update_preview()

    def _pick_color(self, key: str) -> None:
        current = self._color_edits[key].text().strip()
        initial = QColor(current) if is_valid_hex_color(current) else QColor("#8B6CF0")
        chosen = QColorDialog.getColor(initial, self, f"Select {COLOR_LABELS.get(key, key)}")
        if chosen.isValid():
            self._color_edits[key].setText(chosen.name().upper())

    def _on_reset_to_default(self) -> None:
        base = self.base_combo.currentText() or "dark"
        default_palette = self.manager.get_theme(base)
        self._load_palette_into_controls(default_palette)
        self._update_preview()

    def _on_delete_theme(self) -> None:
        name = self.theme_combo.currentText()
        if not name or self.manager.is_builtin(name):
            return
        try:
            deleted = self.manager.delete_theme(name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot Delete Theme", str(exc))
            return
        if deleted:
            active = self.manager.get_active_theme()
            self._refresh_theme_selector(select_name=active.name)
            self._load_palette_into_controls(active)
            self._update_preview()

    def _on_save_and_apply(self) -> None:
        palette = self.current_palette()
        errors = palette.validate()
        if errors:
            QMessageBox.warning(self, "Invalid Theme", "\n".join(errors))
            return

        try:
            if self.manager.is_builtin(palette.name):
                builtin = self.manager.get_theme(palette.name)
                if palette.to_dict() != builtin.to_dict():
                    QMessageBox.warning(
                        self,
                        "Choose a Custom Name",
                        f"'{palette.name}' is a built-in theme. Enter a new name to save your customizations.",
                    )
                    return
                saved = self.manager.set_active_theme(palette.name)
            else:
                saved = self.manager.save_theme(palette, set_active=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot Save Theme", str(exc))
            return

        qss = saved.generate_qss()
        app = QApplication.instance()
        if self._on_preview is not None:
            self._on_preview(qss)
        elif app is not None:
            app.setStyleSheet(qss)

        self.theme_applied.emit(saved)
        self.accept()

    def reject(self) -> None:
        if self._on_preview is not None:
            self._on_preview(self._original_qss)
        super().reject()
