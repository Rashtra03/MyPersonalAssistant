"""Desktop GUI dialog for Multi-Step Prompt Chaining & Local AI Pipeline Builder."""
from __future__ import annotations

import queue
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional

from core import list_local_models
from workflow_runner import (
    WorkflowDefinition,
    WorkflowManager,
    WorkflowRunner,
    WorkflowStep,
)
from workflow_dag import DAGRunResult, export_run_log


class WorkflowPipelineDialog(tk.Toplevel):
    """Modal window to build, run, monitor, and manage multi-step AI prompt pipelines."""

    def __init__(self, parent, manager: WorkflowManager, persona_manager,
                 base_system_prompt: str, colors: dict, t_fn: Callable[..., str],
                 on_insert: Callable[[str], None], button_cls=tk.Button):
        super().__init__(parent)
        self.manager = manager
        self.persona_manager = persona_manager
        self.base_system_prompt = base_system_prompt
        self.colors = colors
        self.t = t_fn
        self.on_insert = on_insert
        self.Button = button_cls

        self._workflows: List[WorkflowDefinition] = []
        self._selected_wf_id: Optional[str] = None
        self._creating_new = False
        self._editing_steps: List[WorkflowStep] = []
        self._selected_step_idx: int = 0
        self.runner: Optional[WorkflowRunner] = None
        self._step_outputs: List[str] = []
        self._step_statuses: List[str] = []
        self._ui_queue: queue.Queue = queue.Queue()

        self.title("⛓️ " + self.t("workflow_title"))
        self.geometry("1020x700")
        self.minsize(860, 560)
        self.transient(parent)
        self.grab_set()
        self.configure(bg=colors["panel"])
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self.refresh_workflow_list()
        self.poll_ui_queue()

    def _build_ui(self):
        c = self.colors

        hdr = tk.Frame(self, bg=c["panel"])
        hdr.pack(fill="x", padx=16, pady=(10, 6))
        tk.Label(hdr, text="⛓️  " + self.t("workflow_title"),
                 font=("Segoe UI", 13, "bold"), bg=c["panel"], fg=c["text"]).pack(anchor="w")
        tk.Label(hdr, text=self.t("workflow_subtitle"),
                 font=("Segoe UI", 9), bg=c["panel"], fg=c["muted"]).pack(anchor="w")

        body = tk.Frame(self, bg=c["panel"])
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        # Left pane: workflow library
        left = tk.Frame(body, width=230, bg=c["sidebar"], padx=8, pady=8)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        self.wf_listbox = tk.Listbox(left, bg=c["entry"], fg=c["text"], selectbackground=c["accent"],
                                     selectforeground="white", relief="flat", borderwidth=0,
                                     activestyle="none", font=("Segoe UI", 9))
        self.wf_listbox.pack(fill="both", expand=True, pady=(0, 8))
        self.wf_listbox.bind("<<ListboxSelect>>", self._on_wf_select)

        lbtns = tk.Frame(left, bg=c["sidebar"])
        lbtns.pack(fill="x", pady=(0, 4))
        self.btn_new = self.Button(lbtns, text=self.t("workflow_new_btn"), command=self.do_new,
                                   bg=c["accent"], fg="white", relief="flat", padx=6, pady=4, cursor="hand2")
        self.btn_new.pack(side="left", padx=(0, 4))
        self.btn_save = self.Button(lbtns, text=self.t("workflow_save_btn"), command=self.do_save,
                                    bg=c["panel"], fg=c["text"], relief="flat", padx=6, pady=4, cursor="hand2")
        self.btn_save.pack(side="left", padx=(0, 4))
        self.btn_delete = self.Button(lbtns, text=self.t("workflow_delete_btn"), command=self.do_delete,
                                      bg=c["danger"], fg=c["accent2"], relief="flat", padx=6, pady=4, cursor="hand2")
        self.btn_delete.pack(side="left")

        io_btns = tk.Frame(left, bg=c["sidebar"])
        io_btns.pack(fill="x")
        self.btn_import = self.Button(io_btns, text=self.t("workflow_import_btn"), command=self.do_import,
                                      bg=c["panel"], fg=c["text"], relief="flat", padx=8, pady=4, cursor="hand2")
        self.btn_import.pack(side="left", padx=(0, 4))
        self.btn_export = self.Button(io_btns, text=self.t("workflow_export_btn"), command=self.do_export,
                                      bg=c["panel"], fg=c["text"], relief="flat", padx=8, pady=4, cursor="hand2")
        self.btn_export.pack(side="left")

        # Right pane: Workflow builder + runner
        right = tk.Frame(body, bg=c["panel"])
        right.pack(side="left", fill="both", expand=True)

        # Metadata bar
        meta = tk.Frame(right, bg=c["panel"])
        meta.pack(fill="x", pady=(0, 4))
        tk.Label(meta, text="Name:", bg=c["panel"], fg=c["text"], font=("Segoe UI", 9, "bold")).pack(side="left")
        self.name_entry = tk.Entry(meta, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.name_entry.pack(side="left", fill="x", expand=True, padx=(4, 8))
        tk.Label(meta, text="Desc:", bg=c["panel"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        self.desc_entry = tk.Entry(meta, width=32, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.desc_entry.pack(side="left", padx=(4, 0))

        # Split middle: steps list + step editor
        mid = tk.Frame(right, bg=c["panel"])
        mid.pack(fill="x", pady=(0, 6))

        steps_col = tk.Frame(mid, width=250, bg=c["panel"])
        steps_col.pack(side="left", fill="y", padx=(0, 8))
        steps_col.pack_propagate(False)
        tk.Label(steps_col, text=self.t("workflow_steps_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.steps_listbox = tk.Listbox(steps_col, height=7, bg=c["entry"], fg=c["text"],
                                        selectbackground=c["accent"], selectforeground="white",
                                        relief="flat", borderwidth=0, activestyle="none", font=("Segoe UI", 9))
        self.steps_listbox.pack(fill="both", expand=True, pady=(2, 4))
        self.steps_listbox.bind("<<ListboxSelect>>", self._on_step_select)

        sbtns = tk.Frame(steps_col, bg=c["panel"])
        sbtns.pack(fill="x")
        self.btn_add_step = self.Button(sbtns, text=self.t("workflow_add_step_btn"), command=self.do_add_step,
                                        bg=c["sidebar"], fg=c["text"], relief="flat", padx=6, pady=3, cursor="hand2")
        self.btn_add_step.pack(side="left", padx=(0, 4))
        self.btn_rem_step = self.Button(sbtns, text=self.t("workflow_rem_step_btn"), command=self.do_remove_step,
                                        bg=c["danger"], fg=c["accent2"], relief="flat", padx=6, pady=3, cursor="hand2")
        self.btn_rem_step.pack(side="left")

        # Step editor
        ed_col = tk.Frame(mid, bg=c["panel"])
        ed_col.pack(side="left", fill="both", expand=True)

        sr1 = tk.Frame(ed_col, bg=c["panel"])
        sr1.pack(fill="x", pady=(0, 4))
        tk.Label(sr1, text="Step Name:", bg=c["panel"], fg=c["text"], font=("Segoe UI", 8, "bold")).pack(side="left")
        self.step_name_entry = tk.Entry(sr1, bg=c["entry"], fg=c["text"], insertbackground=c["text"], relief="flat")
        self.step_name_entry.pack(side="left", fill="x", expand=True, padx=(4, 8))
        self.step_name_entry.bind("<FocusOut>", lambda _e: self._sync_current_step())

        tk.Label(sr1, text="Model:", bg=c["panel"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        model_opts = ["(Default)"] + list_local_models()
        self.step_model_var = tk.StringVar(value="(Default)")
        om_m = tk.OptionMenu(sr1, self.step_model_var, *model_opts, command=lambda _v: self._sync_current_step())
        om_m.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        om_m.pack(side="left", padx=(4, 6))

        tk.Label(sr1, text="Persona:", bg=c["panel"], fg=c["muted"], font=("Segoe UI", 8)).pack(side="left")
        persona_opts = ["(Default)"] + [p.id for p in self.persona_manager.list_personas()] if self.persona_manager else ["(Default)"]
        self.step_persona_var = tk.StringVar(value="(Default)")
        om_p = tk.OptionMenu(sr1, self.step_persona_var, *persona_opts, command=lambda _v: self._sync_current_step())
        om_p.configure(bg=c["entry"], fg=c["text"], relief="flat", highlightthickness=0)
        om_p.pack(side="left", padx=(4, 0))

        self.step_prompt_text = tk.Text(ed_col, height=5, wrap="word", font=("Consolas", 9),
                                        bg=c["entry"], fg=c["text"], insertbackground=c["text"],
                                        relief="flat", highlightthickness=1, highlightbackground=c["border"])
        self.step_prompt_text.pack(fill="both", expand=True)
        self.step_prompt_text.bind("<FocusOut>", lambda _e: self._sync_current_step())

        # Initial input & live output pane
        tk.Label(right, text=self.t("workflow_input_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.input_text = tk.Text(right, height=3, wrap="word", font=("Segoe UI", 9),
                                  bg=c["entry"], fg=c["text"], insertbackground=c["text"],
                                  relief="flat", highlightthickness=1, highlightbackground=c["border"])
        self.input_text.pack(fill="x", pady=(2, 6))

        tk.Label(right, text=self.t("workflow_output_label"), bg=c["panel"], fg=c["muted"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x")
        self.output_text = tk.Text(right, height=7, wrap="word", font=("Segoe UI", 9),
                                   bg=c["sidebar"], fg=c["text"], relief="flat",
                                   highlightthickness=1, highlightbackground=c["border"], state="disabled")
        self.output_text.pack(fill="both", expand=True, pady=(2, 8))

        # Controls bar
        ctrl = tk.Frame(right, bg=c["panel"])
        ctrl.pack(fill="x")
        self.btn_run = self.Button(ctrl, text=self.t("workflow_run_btn"), command=self.do_run,
                                   bg=c["accent"], fg="white", activebackground=c["accent2"],
                                   font=("Segoe UI", 9, "bold"), relief="flat", padx=12, pady=5, cursor="hand2")
        self.btn_run.pack(side="left", padx=(0, 6))

        self.btn_cancel = self.Button(ctrl, text=self.t("workflow_cancel_btn"), command=self.do_cancel,
                                      state="disabled", bg=c["danger"], fg=c["accent2"],
                                      relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_cancel.pack(side="left", padx=(0, 6))

        self.btn_insert = self.Button(ctrl, text=self.t("workflow_insert_btn"), command=self.do_insert,
                                      state="disabled", bg=c["sidebar"], fg=c["text"],
                                      relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_insert.pack(side="left")
        self.btn_resume = self.Button(ctrl, text="Retry / Resume", command=self.do_resume,
                                      bg=c["accent2"], fg="white", relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_resume.pack(side="left", padx=(6, 0))
        self.btn_export_log = self.Button(ctrl, text="Export Log", command=self.do_export_log,
                                          bg=c["panel"], fg=c["text"], relief="flat", padx=10, pady=5, cursor="hand2")
        self.btn_export_log.pack(side="left", padx=(6, 0))
        self.timeline_lbl = tk.Label(right, text="", bg=c["panel"], fg=c["muted"],
                                     font=("Segoe UI", 8), anchor="w")
        self.timeline_lbl.pack(fill="x", pady=(2, 0))

        self.Button(ctrl, text=self.t("persona_close_btn"), command=self._on_close,
                    bg=c["border"], fg=c["text"], relief="flat", padx=12, pady=5, cursor="hand2").pack(side="right")

    def refresh_workflow_list(self, select_id: Optional[str] = None):
        self._workflows = self.manager.list_workflows()
        self.wf_listbox.delete(0, "end")
        sel_idx = 0
        for idx, wf in enumerate(self._workflows):
            tag = "★" if wf.is_builtin else "✎"
            self.wf_listbox.insert("end", f"{tag} {wf.name} ({len(wf.steps)})")
            if select_id and wf.id == select_id:
                sel_idx = idx
        if self._workflows:
            self.wf_listbox.selection_clear(0, "end")
            self.wf_listbox.selection_set(sel_idx)
            self._load_workflow(self._workflows[sel_idx])

    def _on_wf_select(self, _event=None):
        sel = self.wf_listbox.curselection()
        if sel and 0 <= sel[0] < len(self._workflows):
            self._load_workflow(self._workflows[sel[0]])

    def _load_workflow(self, wf: WorkflowDefinition):
        self._creating_new = False
        self._selected_wf_id = wf.id
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, wf.name)
        self.desc_entry.delete(0, "end")
        self.desc_entry.insert(0, wf.description)
        self.btn_delete.configure(state="disabled" if wf.is_builtin else "normal")

        self._editing_steps = [WorkflowStep(s.name, s.prompt_template, s.model, s.persona_id) for s in wf.steps]
        self._step_outputs = [""] * len(self._editing_steps)
        self._step_statuses = ["pending"] * len(self._editing_steps)
        self._selected_step_idx = 0
        self._refresh_steps_list()
        if self._editing_steps:
            self._load_step(0)

    def _refresh_steps_list(self):
        self.steps_listbox.delete(0, "end")
        self._update_timeline()
        for idx, step in enumerate(self._editing_steps):
            st = self._step_statuses[idx] if idx < len(self._step_statuses) else "pending"
            badge = self.t(f"workflow_status_{st}")
            self.steps_listbox.insert("end", f"{idx + 1}. {step.name} [{badge}]")
        if 0 <= self._selected_step_idx < len(self._editing_steps):
            self.steps_listbox.selection_clear(0, "end")
            self.steps_listbox.selection_set(self._selected_step_idx)

    def _on_step_select(self, _event=None):
        sel = self.steps_listbox.curselection()
        if sel and 0 <= sel[0] < len(self._editing_steps):
            self._sync_current_step()
            self._selected_step_idx = sel[0]
            self._load_step(sel[0])

    def _load_step(self, idx: int):
        step = self._editing_steps[idx]
        self.step_name_entry.delete(0, "end")
        self.step_name_entry.insert(0, step.name)
        self.step_model_var.set(step.model or "(Default)")
        self.step_persona_var.set(step.persona_id or "(Default)")
        self.step_prompt_text.delete("1.0", "end")
        self.step_prompt_text.insert("1.0", step.prompt_template)

        # Show stored output for this step if run
        out = self._step_outputs[idx] if idx < len(self._step_outputs) else ""
        self._set_output_text(out)

    def _sync_current_step(self):
        if 0 <= self._selected_step_idx < len(self._editing_steps):
            m = self.step_model_var.get()
            p = self.step_persona_var.get()
            self._editing_steps[self._selected_step_idx] = WorkflowStep(
                name=self.step_name_entry.get().strip() or f"Step {self._selected_step_idx + 1}",
                prompt_template=self.step_prompt_text.get("1.0", "end-1c"),
                model=None if m == "(Default)" else m,
                persona_id=None if p == "(Default)" else p,
            )
            self._refresh_steps_list()

    def _set_output_text(self, text: str):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        if text:
            self.output_text.insert("1.0", text)
        self.output_text.configure(state="disabled")

    def _append_output_text(self, delta: str):
        self.output_text.configure(state="normal")
        self.output_text.insert("end", delta)
        self.output_text.see("end")
        self.output_text.configure(state="disabled")

    def do_new(self):
        self._creating_new = True
        self._selected_wf_id = None
        self.wf_listbox.selection_clear(0, "end")
        self.name_entry.delete(0, "end")
        self.name_entry.insert(0, "Custom Pipeline")
        self.desc_entry.delete(0, "end")
        self._editing_steps = [
            WorkflowStep("Analyze Input", "Analyze:\n{{input}}"),
            WorkflowStep("Refine Output", "Summarize key points from:\n{{prev_output}}"),
        ]
        self._step_outputs = ["", ""]
        self._step_statuses = ["pending", "pending"]
        self._selected_step_idx = 0
        self.btn_delete.configure(state="disabled")
        self._refresh_steps_list()
        self._load_step(0)

    def do_add_step(self):
        self._sync_current_step()
        num = len(self._editing_steps) + 1
        self._editing_steps.append(WorkflowStep(f"Step {num}", "Process:\n{{prev_output}}"))
        self._step_outputs.append("")
        self._step_statuses.append("pending")
        self._selected_step_idx = num - 1
        self._refresh_steps_list()
        self._load_step(self._selected_step_idx)

    def do_remove_step(self):
        if len(self._editing_steps) <= 1:
            return
        idx = self._selected_step_idx
        self._editing_steps.pop(idx)
        self._step_outputs.pop(idx)
        self._step_statuses.pop(idx)
        self._selected_step_idx = max(0, idx - 1)
        self._refresh_steps_list()
        self._load_step(self._selected_step_idx)

    def do_save(self):
        self._sync_current_step()
        name = self.name_entry.get().strip()
        desc = self.desc_entry.get().strip()
        try:
            if self._creating_new or not self._selected_wf_id or self._selected_wf_id in self.manager._builtin:
                wf = self.manager.create_workflow(name=name, steps=self._editing_steps, description=desc)
            else:
                wf = self.manager.update_workflow(self._selected_wf_id, name=name, steps=self._editing_steps, description=desc)
            self._creating_new = False
            self.refresh_workflow_list(select_id=wf.id)
        except Exception as exc:
            messagebox.showerror(self.t("workflow_title"),
                                 self.t("workflow_validation_error", error=str(exc)), parent=self)

    def do_delete(self):
        if not self._selected_wf_id or self._selected_wf_id in self.manager._builtin:
            return
        name = self.name_entry.get().strip()
        if not messagebox.askyesno(self.t("workflow_title"),
                                   self.t("workflow_delete_confirm", name=name), parent=self):
            return
        self.manager.delete_workflow(self._selected_wf_id)
        self._selected_wf_id = None
        self.refresh_workflow_list()

    def do_import(self):
        path = filedialog.askopenfilename(
            parent=self, title=self.t("workflow_import_btn"),
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            count, errors = self.manager.import_from_file(path)
            if errors:
                messagebox.showwarning(self.t("workflow_title"), "\n".join(errors[:5]), parent=self)
            if count > 0:
                messagebox.showinfo(self.t("workflow_title"),
                                    self.t("workflow_import_success", count=count), parent=self)
                self.refresh_workflow_list()
        except Exception as exc:
            messagebox.showerror(self.t("workflow_title"), str(exc), parent=self)

    def do_export(self):
        path = filedialog.asksaveasfilename(
            parent=self, title=self.t("workflow_export_btn"),
            initialfile="workflows_export.json", defaultextension=".json",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            count = self.manager.export_to_file(path, include_builtin=True)
            messagebox.showinfo(self.t("workflow_title"),
                                self.t("workflow_export_success", count=count, path=path), parent=self)
        except Exception as exc:
            messagebox.showerror(self.t("workflow_title"), str(exc), parent=self)

    def do_run(self):
        self._sync_current_step()
        initial = self.input_text.get("1.0", "end-1c").strip()
        if not initial:
            return
        wf = WorkflowDefinition(
            id=self._selected_wf_id or "preview",
            name=self.name_entry.get().strip() or "Pipeline",
            description=self.desc_entry.get().strip(),
            steps=self._editing_steps,
        )
        self._step_statuses = ["pending"] * len(wf.steps)
        self._step_outputs = [""] * len(wf.steps)
        self._set_output_text("")
        self.btn_run.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.btn_insert.configure(state="disabled")
        self._refresh_steps_list()

        def safe_ui(fn):
            self._ui_queue.put(fn)

        def on_started(idx: int, _step: WorkflowStep):
            def act():
                self._step_statuses[idx] = "running"
                self._selected_step_idx = idx
                self._set_output_text("")
                self._refresh_steps_list()
            safe_ui(act)

        def on_chunk(idx: int, delta: str):
            def act():
                self._step_outputs[idx] += delta
                if self._selected_step_idx == idx:
                    self._append_output_text(delta)
            safe_ui(act)

        def on_completed(idx: int, _step: WorkflowStep, output: str):
            def act():
                self._step_statuses[idx] = "done"
                self._step_outputs[idx] = output
                self._refresh_steps_list()
            safe_ui(act)

        def on_done(outputs: List[str]):
            def act():
                self._step_outputs = outputs
                self.btn_run.configure(state="normal")
                self.btn_cancel.configure(state="disabled")
                if outputs and outputs[-1]:
                    self.btn_insert.configure(state="normal")
            safe_ui(act)

        def on_error(idx: int, err: str):
            def act():
                self._step_statuses[idx] = "error"
                self._step_outputs[idx] = f"Error: {err}"
                self._set_output_text(self._step_outputs[idx])
                self._refresh_steps_list()
                self.btn_run.configure(state="normal")
                self.btn_cancel.configure(state="disabled")
            safe_ui(act)

        def on_cancelled(idx: int):
            def act():
                self._step_statuses[idx] = "cancelled"
                self._refresh_steps_list()
                self.btn_run.configure(state="normal")
                self.btn_cancel.configure(state="disabled")
            safe_ui(act)

        try:
            self.runner = WorkflowRunner(
                workflow=wf,
                initial_input=initial,
                base_system_prompt=self.base_system_prompt,
                persona_manager=self.persona_manager,
                use_streaming=True,
                on_step_started=on_started,
                on_chunk=on_chunk,
                on_step_completed=on_completed,
                on_pipeline_completed=on_done,
                on_error=on_error,
                on_cancelled=on_cancelled,
            )
            self.runner.start()
        except Exception as exc:
            self.btn_run.configure(state="normal")
            self.btn_cancel.configure(state="disabled")
            messagebox.showerror(self.t("workflow_title"),
                                 self.t("workflow_validation_error", error=str(exc)), parent=self)

    def do_cancel(self):
        if self.runner:
            self.runner.cancel()

    def _update_timeline(self):
        if hasattr(self, "timeline_lbl") and self._editing_steps:
            parts = [f"{i + 1}:{self._step_statuses[i] if i < len(self._step_statuses) else 'pending'}"
                     for i in range(len(self._editing_steps))]
            self.timeline_lbl.configure(text="Timeline:  " + "  →  ".join(parts))

    def do_resume(self):
        """Re-run workflow from the current step list (retry after failure/pause)."""
        if self.runner and self.runner.is_running:
            return
        self.do_run()

    def do_export_log(self):
        """Export current step statuses and outputs as a JSON run log."""
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON Log", "*.json")], parent=self)
        if not path:
            return
        names = [s.name or f"step_{i + 1}" for i, s in enumerate(self._editing_steps)]
        res = DAGRunResult(
            statuses={names[i]: self._step_statuses[i] for i in range(len(names))},
            outputs={names[i]: self._step_outputs[i] for i in range(len(names))},
            attempts={names[i]: 1 for i in range(len(names))},
            log=[{"step": names[i], "status": self._step_statuses[i]} for i in range(len(names))],
            completed=bool(names) and all(st == "done" for st in self._step_statuses),
        )
        export_run_log(path, res)
        messagebox.showinfo(self.t("workflow_title"), f"Exported run log to {path}", parent=self)

    def do_insert(self):
        if self._step_outputs and self._step_outputs[-1]:
            self.on_insert(self._step_outputs[-1])
            self._on_close()

    def poll_ui_queue(self):
        """Drain worker-thread UI updates safely on the main Tkinter thread."""
        if not self.winfo_exists():
            return
        while not self._ui_queue.empty():
            try:
                fn = self._ui_queue.get_nowait()
                fn()
            except queue.Empty:
                break
            except Exception:
                pass
        try:
            self.after(30, self.poll_ui_queue)
        except Exception:
            pass

    def _on_close(self):
        if self.runner and self.runner.is_running:
            self.runner.cancel()
        self.destroy()
