"""Desktop GUI dialog for JUGNU Smart Code & Answer Snippet Shelf."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional

from snippet_shelf import Snippet, SnippetShelfManager


class SnippetShelfDialog(tk.Toplevel):
    """Modal window to browse, filter, tag, pin, copy, insert, and export snippets."""

    def __init__(self, parent, manager: SnippetShelfManager, colors: dict,
                 t_fn: Callable[..., str], on_insert: Callable[[str], None],
                 button_cls=tk.Button):
        super().__init__(parent)
        self.manager = manager
        self.colors = colors
        self.t = t_fn
        self.on_insert = on_insert
        self.Button = button_cls

        self._filtered: List[Snippet] = []
        self._selected_id: Optional[str] = None
        self._creating_new = False

        self.title("📌 " + self.t("snippet_dialog_title"))
        self.geometry("940x640")
        self.minsize(780, 520)
        self.transient(parent)
        self.grab_set()
        self.configure(bg=colors["panel"])

        self._build_ui()
        self.refresh_list()

    def _build_ui(self):
        c = self.colors

        hdr = tk.Frame(self, bg=c["panel"])
        hdr.pack(fill="x", padx=16, pady=(10, 6))
        tk.Label(hdr, text="📌  " + self.t("snippet_dialog_title"),
                 font=("Segoe UI", 13, "bold"), bg=c["panel"], fg=c["text"]).pack(anchor="w")
        tk.Label(hdr, text=self.t("snippet_dialog_subtitle"),
                 font=("Segoe UI", 9), bg=c["panel"], fg=c["muted"]).pack(anchor="w")

        body = tk.Frame(self, bg=c["panel"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        # Left pane: filters & snippet list
        left = tk.Frame(body, width=300, bg=c["sidebar"], padx=8, pady=8)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text=self.t("snippet_search_label"), bg=c["sidebar"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *_: self.refresh_list(keep_selection=True))
        self.search_entry = tk.Entry(left, textvariable=self.search_var, bg=c["entry"], fg=c["text"],
                                     insertbackground=c["text"], relief="flat")
        self.search_entry.pack(fill="x", pady=(2, 6))

        frow = tk.Frame(left, bg=c["sidebar"])
        frow.pack(fill="x", pady=(0, 4))
        all_lbl = self.t("snippet_all_filter")
        tk.Label(frow, text=self.t("snippet_lang_label"), bg=c["sidebar"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        self.lang_var = tk.StringVar(value=all_lbl)
        self.lang_menu = tk.OptionMenu(frow, self.lang_var, all_lbl, command=lambda _v: self.refresh_list())
        self.lang_menu.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        self.lang_menu.pack(side="left", fill="x", expand=True, padx=(4, 6))

        tk.Label(frow, text=self.t("snippet_tag_label"), bg=c["sidebar"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        self.tag_var = tk.StringVar(value=all_lbl)
        self.tag_menu = tk.OptionMenu(frow, self.tag_var, all_lbl, command=lambda _v: self.refresh_list())
        self.tag_menu.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        self.tag_menu.pack(side="left", fill="x", expand=True, padx=(4, 0))

        self.pinned_only_var = tk.BooleanVar(value=False)
        tk.Checkbutton(left, text=self.t("snippet_pinned_only"), variable=self.pinned_only_var,
                       command=self.refresh_list, bg=c["sidebar"], fg=c["text"],
                       activebackground=c["sidebar"], selectcolor=c["panel"],
                       font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(0, 4))

        self.listbox = tk.Listbox(left, bg=c["entry"], fg=c["text"], selectbackground=c["accent"],
                                  selectforeground="white", relief="flat", borderwidth=0,
                                  activestyle="none", font=("Segoe UI", 9))
        self.listbox.pack(fill="both", expand=True, pady=(0, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        lbtns = tk.Frame(left, bg=c["sidebar"])
        lbtns.pack(fill="x")
        self.btn_new = self.Button(lbtns, text=self.t("snippet_new_btn"), command=self.do_new,
                                   bg=c["accent"], fg="white", relief="flat", padx=8, pady=4, cursor="hand2")
        self.btn_new.pack(side="left", padx=(0, 4))
        self.btn_export = self.Button(lbtns, text=self.t("snippet_export_btn"), command=self.do_export,
                                      bg=c["panel"], fg=c["text"], relief="flat", padx=8, pady=4, cursor="hand2")
        self.btn_export.pack(side="right")

        # Right pane: editor / preview
        right = tk.Frame(body, bg=c["panel"])
        right.pack(side="left", fill="both", expand=True)

        r1 = tk.Frame(right, bg=c["panel"])
        r1.pack(fill="x", pady=(0, 4))
        tk.Label(r1, text=self.t("snippet_title_label"), bg=c["panel"], fg=c["text"],
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.title_entry = tk.Entry(r1, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.title_entry.pack(side="left", fill="x", expand=True, padx=(4, 8))

        tk.Label(r1, text=self.t("snippet_lang_label"), bg=c["panel"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        self.lang_entry = tk.Entry(r1, width=12, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.lang_entry.pack(side="left", padx=(4, 0))

        r2 = tk.Frame(right, bg=c["panel"])
        r2.pack(fill="x", pady=(0, 6))
        tk.Label(r2, text=self.t("snippet_tags_label"), bg=c["panel"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        self.tags_entry = tk.Entry(r2, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.tags_entry.pack(side="left", fill="x", expand=True, padx=(4, 0))

        self.content_text = tk.Text(right, wrap="word", font=("Consolas", 10),
                                    bg=c["entry"], fg=c["text"], insertbackground=c["text"],
                                    relief="flat", highlightthickness=1, highlightbackground=c["border"])
        self.content_text.pack(fill="both", expand=True, pady=(0, 8))

        actions = tk.Frame(right, bg=c["panel"])
        actions.pack(fill="x")
        self.btn_insert = self.Button(actions, text=self.t("snippet_insert_btn"), command=self.do_insert,
                                      bg=c["accent"], fg="white", activebackground=c["accent2"],
                                      font=("Segoe UI", 9, "bold"), relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_insert.pack(side="left", padx=(0, 4))
        self.btn_copy = self.Button(actions, text=self.t("snippet_copy_btn"), command=self.do_copy,
                                    bg=c["sidebar"], fg=c["text"], relief="flat", padx=8, pady=5, cursor="hand2")
        self.btn_copy.pack(side="left", padx=(0, 4))
        self.btn_pin = self.Button(actions, text=self.t("snippet_pin_btn"), command=self.do_toggle_pin,
                                   bg=c["sidebar"], fg=c["text"], relief="flat", padx=8, pady=5, cursor="hand2")
        self.btn_pin.pack(side="left", padx=(0, 4))
        self.btn_save = self.Button(actions, text=self.t("snippet_save_btn"), command=self.do_save,
                                    bg=c["sidebar"], fg=c["text"], relief="flat", padx=8, pady=5, cursor="hand2")
        self.btn_save.pack(side="left", padx=(0, 4))
        self.btn_delete = self.Button(actions, text=self.t("snippet_delete_btn"), command=self.do_delete,
                                      bg=c["danger"], fg=c["accent2"], relief="flat", padx=8, pady=5, cursor="hand2")
        self.btn_delete.pack(side="left")

        self.Button(actions, text=self.t("persona_close_btn"), command=self.destroy,
                    bg=c["border"], fg=c["text"], relief="flat", padx=10, pady=5, cursor="hand2").pack(side="right")

    def _rebuild_filter_menus(self):
        all_lbl = self.t("snippet_all_filter")
        for var, menu_widget, values in (
            (self.lang_var, self.lang_menu, self.manager.all_languages()),
            (self.tag_var, self.tag_menu, self.manager.all_tags()),
        ):
            menu = menu_widget["menu"]
            menu.delete(0, "end")
            for opt in [all_lbl] + values:
                menu.add_command(label=opt, command=lambda v=opt, target=var: (target.set(v), self.refresh_list()))

    def refresh_list(self, select_id: Optional[str] = None, keep_selection: bool = False):
        self._rebuild_filter_menus()
        target_id = select_id or (self._selected_id if keep_selection else None)
        self._filtered = self.manager.list_snippets(
            query=self.search_var.get(),
            language=self.lang_var.get(),
            tag=self.tag_var.get(),
            pinned_only=self.pinned_only_var.get(),
        )
        self.listbox.delete(0, "end")
        sel_idx = 0
        for idx, s in enumerate(self._filtered):
            pin_mark = "📌 " if s.pinned else "   "
            tags_txt = " " + " ".join(f"#{t}" for t in s.tags[:2]) if s.tags else ""
            self.listbox.insert("end", f"{pin_mark}{s.title} [{s.language}]{tags_txt}")
            if target_id and s.id == target_id:
                sel_idx = idx
        if self._filtered:
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(sel_idx)
            self._load_snippet(self._filtered[sel_idx])
        else:
            self._selected_id = None
            self.btn_delete.configure(state="disabled")

    def _on_select(self, _event=None):
        sel = self.listbox.curselection()
        if sel and 0 <= sel[0] < len(self._filtered):
            self._load_snippet(self._filtered[sel[0]])

    def _load_snippet(self, snip: Snippet):
        self._creating_new = False
        self._selected_id = snip.id
        self.title_entry.delete(0, "end")
        self.title_entry.insert(0, snip.title)
        self.lang_entry.delete(0, "end")
        self.lang_entry.insert(0, snip.language)
        self.tags_entry.delete(0, "end")
        self.tags_entry.insert(0, ", ".join(snip.tags))
        self.content_text.delete("1.0", "end")
        self.content_text.insert("1.0", snip.content)
        self.btn_delete.configure(state="normal")

    def do_new(self):
        self._creating_new = True
        self._selected_id = None
        self.listbox.selection_clear(0, "end")
        self.title_entry.delete(0, "end")
        self.lang_entry.delete(0, "end")
        self.tags_entry.delete(0, "end")
        self.content_text.delete("1.0", "end")
        self.btn_delete.configure(state="disabled")

    def do_save(self):
        title = self.title_entry.get().strip()
        lang = self.lang_entry.get().strip()
        tags = self.tags_entry.get().strip()
        content = self.content_text.get("1.0", "end-1c")
        try:
            if self._creating_new or not self._selected_id:
                snip = self.manager.add_snippet(content=content, title=title, language=lang, tags=tags, pinned=False)
            else:
                snip = self.manager.update_snippet(self._selected_id, title=title, content=content, language=lang, tags=tags)
            self._creating_new = False
            self.refresh_list(select_id=snip.id)
        except Exception as exc:
            messagebox.showerror(self.t("snippet_dialog_title"), str(exc), parent=self)

    def do_toggle_pin(self):
        if not self._selected_id:
            return
        snip = self.manager.toggle_pin(self._selected_id)
        self.refresh_list(select_id=snip.id)

    def do_copy(self):
        content = self.content_text.get("1.0", "end-1c")
        if not content:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(content)
            self.update()
        except tk.TclError:
            pass

    def do_insert(self):
        content = self.content_text.get("1.0", "end-1c").strip()
        if content:
            self.on_insert(content)
            self.destroy()

    def do_delete(self):
        if not self._selected_id:
            return
        title = self.title_entry.get().strip()
        if not messagebox.askyesno(self.t("snippet_dialog_title"),
                                   self.t("snippet_delete_confirm", title=title), parent=self):
            return
        self.manager.delete_snippet(self._selected_id)
        self._selected_id = None
        self.refresh_list()

    def do_export(self):
        path = filedialog.asksaveasfilename(
            parent=self,
            title=self.t("snippet_export_btn"),
            initialfile="snippets.md",
            defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("Plain Text", "*.txt")],
        )
        if not path:
            return
        fmt = "txt" if path.lower().endswith(".txt") else "md"
        ids = [s.id for s in self._filtered] if self._filtered else None
        count = self.manager.export_snippets(path, fmt=fmt, snippet_ids=ids)
        messagebox.showinfo(self.t("snippet_dialog_title"),
                            self.t("snippet_export_success", count=count, path=path), parent=self)
