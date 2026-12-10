"""Desktop GUI dialog for JUGNU Reusable Prompt Template Library."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, Dict, List, Optional

from prompt_library import (
    PromptLibraryManager,
    PromptTemplate,
    VALID_CATEGORIES,
    extract_variables,
    render_template,
)


class PromptLibraryDialog(tk.Toplevel):
    """Modal window to browse, filter, fill variables, preview, and manage prompt templates."""

    def __init__(self, parent, manager: PromptLibraryManager, colors: dict,
                 t_fn: Callable[..., str], on_insert: Callable[[str], None],
                 button_cls=tk.Button):
        super().__init__(parent)
        self.manager = manager
        self.colors = colors
        self.t = t_fn
        self.on_insert = on_insert
        self.Button = button_cls

        self._filtered: List[PromptTemplate] = []
        self._selected_id: Optional[str] = None
        self._creating_new = False
        self.var_entries: Dict[str, tk.Entry] = {}

        self.title("📋 " + self.t("prompts_dialog_title"))
        self.geometry("920x640")
        self.minsize(780, 520)
        self.transient(parent)
        self.grab_set()
        self.configure(bg=colors["panel"])

        self._build_ui()
        self.refresh_list()

    def _build_ui(self):
        c = self.colors

        # Header
        hdr = tk.Frame(self, bg=c["panel"])
        hdr.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(hdr, text="📋  " + self.t("prompts_dialog_title"),
                 font=("Segoe UI", 13, "bold"), bg=c["panel"], fg=c["text"]).pack(anchor="w")
        tk.Label(hdr, text=self.t("prompts_dialog_subtitle"),
                 font=("Segoe UI", 9), bg=c["panel"], fg=c["muted"]).pack(anchor="w")

        # Main split layout
        body = tk.Frame(self, bg=c["panel"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        # Left pane: search, category filter, template listbox
        left = tk.Frame(body, width=270, bg=c["sidebar"], padx=8, pady=8)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text=self.t("prompts_search_label"), bg=c["sidebar"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self.refresh_list(keep_selection=True))
        self.search_entry = tk.Entry(left, textvariable=self.search_var, bg=c["entry"], fg=c["text"],
                                     insertbackground=c["text"], relief="flat")
        self.search_entry.pack(fill="x", pady=(2, 6))

        cat_row = tk.Frame(left, bg=c["sidebar"])
        cat_row.pack(fill="x", pady=(0, 6))
        tk.Label(cat_row, text=self.t("prompts_cat_label"), bg=c["sidebar"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold")).pack(side="left")
        all_label = self.t("prompts_cat_all")
        self.cat_var = tk.StringVar(value=all_label)
        cat_menu = tk.OptionMenu(cat_row, self.cat_var, all_label, *VALID_CATEGORIES,
                                 command=lambda _v: self.refresh_list())
        cat_menu.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        cat_menu.pack(side="right", fill="x", expand=True, padx=(6, 0))

        self.listbox = tk.Listbox(left, bg=c["entry"], fg=c["text"], selectbackground=c["accent"],
                                  selectforeground="white", relief="flat", borderwidth=0,
                                  activestyle="none", font=("Segoe UI", 9))
        self.listbox.pack(fill="both", expand=True, pady=(0, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        left_btns = tk.Frame(left, bg=c["sidebar"])
        left_btns.pack(fill="x")
        self.btn_new = self.Button(left_btns, text=self.t("prompts_new_btn"), command=self.do_new,
                                   bg=c["accent"], fg="white", relief="flat", padx=8, pady=4, cursor="hand2")
        self.btn_new.pack(side="left", padx=(0, 4))
        self.btn_import = self.Button(left_btns, text=self.t("prompts_import_btn"), command=self.do_import,
                                      bg=c["panel"], fg=c["text"], relief="flat", padx=6, pady=4, cursor="hand2")
        self.btn_import.pack(side="left", padx=(0, 4))
        self.btn_export = self.Button(left_btns, text=self.t("prompts_export_btn"), command=self.do_export,
                                      bg=c["panel"], fg=c["text"], relief="flat", padx=6, pady=4, cursor="hand2")
        self.btn_export.pack(side="left")

        # Right pane: metadata/editor + dynamic variable inputs + live preview
        right = tk.Frame(body, bg=c["panel"])
        right.pack(side="left", fill="both", expand=True)

        meta_row = tk.Frame(right, bg=c["panel"])
        meta_row.pack(fill="x", pady=(0, 4))
        tk.Label(meta_row, text=self.t("prompts_name_label"), bg=c["panel"], fg=c["text"],
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.name_entry = tk.Entry(meta_row, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.name_entry.pack(side="left", fill="x", expand=True, padx=(4, 8))

        self.edit_cat_var = tk.StringVar(value=VALID_CATEGORIES[0])
        self.edit_cat_menu = tk.OptionMenu(meta_row, self.edit_cat_var, *VALID_CATEGORIES)
        self.edit_cat_menu.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        self.edit_cat_menu.pack(side="left", padx=(0, 6))

        self.badge_lbl = tk.Label(meta_row, text="", font=("Segoe UI", 8, "bold"),
                                  bg=c["sidebar"], fg=c["accent"], padx=6, pady=2)
        self.badge_lbl.pack(side="right")

        desc_row = tk.Frame(right, bg=c["panel"])
        desc_row.pack(fill="x", pady=(0, 4))
        tk.Label(desc_row, text=self.t("prompts_desc_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8)).pack(side="left")
        self.desc_entry = tk.Entry(desc_row, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.desc_entry.pack(side="left", fill="x", expand=True, padx=(4, 0))

        tk.Label(right, text=self.t("prompts_body_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.body_text = tk.Text(right, height=5, wrap="word", font=("Consolas", 9),
                                 bg=c["entry"], fg=c["text"], insertbackground=c["text"],
                                 relief="flat", highlightthickness=1, highlightbackground=c["border"])
        self.body_text.pack(fill="x", pady=(2, 6))
        self.body_text.bind("<KeyRelease>", lambda _e: self._rebuild_var_form(preserve=True))

        # Dynamic Variable Form
        self.vars_frame = tk.LabelFrame(right, text=" " + self.t("prompts_vars_section") + " ",
                                        font=("Segoe UI", 9, "bold"), bg=c["panel"], fg=c["text"],
                                        padx=8, pady=6)
        self.vars_frame.pack(fill="x", pady=(0, 6))

        # Live Preview
        tk.Label(right, text=self.t("prompts_preview_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.preview_text = tk.Text(right, height=5, wrap="word", font=("Segoe UI", 9),
                                    bg=c["sidebar"], fg=c["text"], relief="flat",
                                    highlightthickness=1, highlightbackground=c["border"], state="disabled")
        self.preview_text.pack(fill="both", expand=True, pady=(2, 8))

        # Action bar
        actions = tk.Frame(right, bg=c["panel"])
        actions.pack(fill="x")
        self.btn_insert = self.Button(actions, text=self.t("prompts_insert_btn"), command=self.do_insert,
                                      bg=c["accent"], fg="white", activebackground=c["accent2"],
                                      font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=5, cursor="hand2")
        self.btn_insert.pack(side="left", padx=(0, 6))

        self.btn_save = self.Button(actions, text=self.t("prompts_save_btn"), command=self.do_save,
                                    bg=c["sidebar"], fg=c["text"], relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_save.pack(side="left", padx=(0, 6))

        self.btn_delete = self.Button(actions, text=self.t("prompts_delete_btn"), command=self.do_delete,
                                      bg=c["danger"], fg=c["accent2"], relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_delete.pack(side="left")

        self.Button(actions, text=self.t("prompts_close_btn"), command=self.destroy,
                    bg=c["border"], fg=c["text"], relief="flat", padx=12, pady=5, cursor="hand2").pack(side="right")

    def refresh_list(self, select_id: Optional[str] = None, keep_selection: bool = False):
        target_id = select_id or (self._selected_id if keep_selection else None)
        self._filtered = self.manager.list_templates(category=self.cat_var.get(), query=self.search_var.get())
        self.listbox.delete(0, "end")
        sel_idx = 0
        for idx, tpl in enumerate(self._filtered):
            tag = "★" if tpl.is_builtin else "✎"
            self.listbox.insert("end", f"{tag} {tpl.name} [{tpl.category}]")
            if target_id and tpl.id == target_id:
                sel_idx = idx
        if self._filtered:
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(sel_idx)
            self.listbox.activate(sel_idx)
            self._load_template(self._filtered[sel_idx])

    def select_template_by_id(self, template_id: str):
        for idx, tpl in enumerate(self._filtered):
            if tpl.id == template_id:
                self.listbox.selection_clear(0, "end")
                self.listbox.selection_set(idx)
                self._load_template(tpl)
                return

    def _on_select(self, _event=None):
        sel = self.listbox.curselection()
        if sel and 0 <= sel[0] < len(self._filtered):
            self._load_template(self._filtered[sel[0]])

    def _load_template(self, tpl: PromptTemplate):
        self._creating_new = False
        self._selected_id = tpl.id
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, tpl.name)
        self.edit_cat_var.set(tpl.category if tpl.category in VALID_CATEGORIES else VALID_CATEGORIES[0])
        self.desc_entry.delete(0, "end")
        self.desc_entry.insert(0, tpl.description)
        self.body_text.delete("1.0", "end")
        self.body_text.insert("1.0", tpl.template_text)

        self.badge_lbl.configure(
            text=self.t("prompts_builtin_badge" if tpl.is_builtin else "prompts_custom_badge")
        )
        self.btn_delete.configure(state="disabled" if tpl.is_builtin else "normal")
        self._rebuild_var_form(preserve=False)

    def _rebuild_var_form(self, preserve: bool = False):
        c = self.colors
        prev_vals = {k: e.get() for k, e in self.var_entries.items()} if preserve else {}
        for child in self.vars_frame.winfo_children():
            child.destroy()
        self.var_entries.clear()

        template_text = self.body_text.get("1.0", "end-1c")
        variables = extract_variables(template_text)
        if not variables:
            tk.Label(self.vars_frame, text=self.t("prompts_no_vars"), bg=c["panel"], fg=c["muted"],
                     font=("Segoe UI", 8)).pack(anchor="w")
        else:
            for row_idx, var in enumerate(variables):
                name = str(var["name"])
                default = var["default"]
                req = bool(var["required"])
                label_txt = f"{name} ({self.t('prompts_required_mark')}):" if req else f"{name}:"
                row = tk.Frame(self.vars_frame, bg=c["panel"])
                row.pack(fill="x", pady=2)
                tk.Label(row, text=label_txt, width=22, anchor="w", bg=c["panel"], fg=c["text"],
                         font=("Segoe UI", 8, "bold" if req else "normal")).pack(side="left")
                entry = tk.Entry(row, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
                entry.pack(side="left", fill="x", expand=True)
                initial = prev_vals.get(name, default or "")
                if initial:
                    entry.insert(0, initial)
                entry.bind("<KeyRelease>", lambda _e: self._update_preview())
                self.var_entries[name] = entry
        self._update_preview()

    def _collect_var_values(self) -> Dict[str, str]:
        return {name: entry.get() for name, entry in self.var_entries.items()}

    def _update_preview(self):
        template_text = self.body_text.get("1.0", "end-1c")
        values = self._collect_var_values()
        try:
            rendered = render_template(template_text, values)
        except ValueError:
            # Show partial live preview substituting available values while keeping missing {{vars}}
            rendered = template_text
            for var in extract_variables(template_text):
                name = str(var["name"])
                val = values.get(name) or var["default"]
                if val:
                    rendered = rendered.replace("{{" + name + "}}", str(val))
                    if var["default"] is not None:
                        rendered = rendered.replace("{{" + name + ":" + str(var["default"]) + "}}", str(val))
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", rendered)
        self.preview_text.configure(state="disabled")

    def do_insert(self):
        template_text = self.body_text.get("1.0", "end-1c")
        try:
            rendered = render_template(template_text, self._collect_var_values())
        except ValueError as exc:
            messagebox.showerror(self.t("prompts_dialog_title"),
                                 self.t("prompts_validation_error", error=str(exc)), parent=self)
            return
        self.on_insert(rendered)
        self.destroy()

    def do_new(self):
        self._creating_new = True
        self._selected_id = None
        self.listbox.selection_clear(0, "end")
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, "My Custom Prompt")
        self.desc_entry.delete(0, "end")
        self.body_text.delete("1.0", "end")
        self.body_text.insert("1.0", "Explain {{topic}} cleanly for a {{audience:beginner}}.")
        self.badge_lbl.configure(text=self.t("prompts_custom_badge"))
        self.btn_delete.configure(state="disabled")
        self._rebuild_var_form(preserve=False)

    def do_save(self):
        name = self.name_entry.get().strip()
        cat = self.edit_cat_var.get()
        desc = self.desc_entry.get().strip()
        body = self.body_text.get("1.0", "end-1c")
        try:
            if self._creating_new or not self._selected_id or self._selected_id in self.manager._builtin:
                tpl = self.manager.create_template(name=name, template_text=body,
                                                   category=cat, description=desc)
            else:
                tpl = self.manager.update_template(self._selected_id, name=name,
                                                   template_text=body, category=cat, description=desc)
            self._creating_new = False
            self.refresh_list(select_id=tpl.id)
        except Exception as exc:
            messagebox.showerror(self.t("prompts_dialog_title"),
                                 self.t("prompts_validation_error", error=str(exc)), parent=self)

    def do_delete(self):
        if not self._selected_id or self._selected_id in self.manager._builtin:
            return
        name = self.name_entry.get().strip()
        if not messagebox.askyesno(self.t("prompts_dialog_title"),
                                   self.t("prompts_delete_confirm", name=name), parent=self):
            return
        self.manager.delete_template(self._selected_id)
        self._selected_id = None
        self.refresh_list()

    def do_import(self):
        path = filedialog.askopenfilename(
            parent=self,
            title=self.t("prompts_import_btn"),
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            count, errors = self.manager.import_from_file(path)
            if errors:
                messagebox.showwarning(self.t("prompts_dialog_title"), "\n".join(errors[:5]), parent=self)
            if count > 0:
                messagebox.showinfo(self.t("prompts_dialog_title"),
                                    self.t("prompts_import_success", count=count), parent=self)
                self.refresh_list()
        except Exception as exc:
            messagebox.showerror(self.t("prompts_dialog_title"), str(exc), parent=self)

    def do_export(self):
        path = filedialog.asksaveasfilename(
            parent=self,
            title=self.t("prompts_export_btn"),
            initialfile="prompts_library_export.json",
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            count = self.manager.export_to_file(path, include_builtin=True)
            messagebox.showinfo(self.t("prompts_dialog_title"),
                                self.t("prompts_export_success", count=count, path=path), parent=self)
        except Exception as exc:
            messagebox.showerror(self.t("prompts_dialog_title"), str(exc), parent=self)
