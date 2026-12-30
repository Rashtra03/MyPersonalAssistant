"""Tests for Visual Cron & Reminder Timeline with Snooze/Pause Controls (#148)."""
import py_compile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scheduler import BackgroundScheduler, ScheduledTask, TaskStore
from strings import STRINGS


def test_pause_and_resume_job_lifecycle_and_persistence(tmp_path: Path):
    tfile = str(tmp_path / "tasks.json")
    store = TaskStore(tfile)
    task = store.add("Morning Brief", "*/10 * * * *", "Summarize agenda")
    # Force due in past to verify pause blocks execution
    store.update(task.id, next_run=(datetime.now() - timedelta(minutes=2)).isoformat())
    assert len(store.get_due_tasks()) == 1

    paused = store.pause_job(task.id)
    assert paused is not None
    assert paused.paused is True
    assert paused.last_status == "paused"
    assert paused.next_run is None
    assert store.get_due_tasks() == []

    # Survives disk reload
    reloaded = TaskStore(tfile)
    assert reloaded.get(task.id).paused is True
    assert reloaded.pause_job("missing") is None

    # Resume via BackgroundScheduler delegation
    sched = BackgroundScheduler(reloaded)
    resumed = sched.resume_job(task.id)
    assert resumed is not None
    assert resumed.paused is False
    assert resumed.last_status == "idle"
    assert resumed.next_run is not None
    assert sched.resume_job("missing") is None


def test_snooze_job_defers_due_check_and_clears_after_run(tmp_path: Path):
    tfile = str(tmp_path / "snooze_tasks.json")
    store = TaskStore(tfile)
    base = datetime(2026, 12, 27, 9, 0, 0)
    task = store.add("Standup Reminder", "0 9 * * *", "Start standup")
    store.update(task.id, next_run=base.isoformat())

    snoozed = store.snooze_job(task.id, minutes=15, from_dt=base)
    assert snoozed is not None
    assert snoozed.last_status == "snoozed"
    expected_dt = base + timedelta(minutes=15)
    assert snoozed.snoozed_until == expected_dt.isoformat()
    assert snoozed.next_run == expected_dt.isoformat()

    # Not due at +10m, due at +15m
    assert snoozed.is_due(base + timedelta(minutes=10)) is False
    assert snoozed.is_due(expected_dt) is True

    with pytest.raises(ValueError, match="at least 1 minute"):
        store.snooze_job(task.id, minutes=0)

    # Background execution clears snoozed_until
    sched = BackgroundScheduler(store, executor_fn=lambda _t: ("Done!", False))
    sched._execute_single_task(snoozed, manual=False)
    refreshed = store.get(task.id)
    assert refreshed.snoozed_until is None
    assert refreshed.last_status == "success"


def test_get_upcoming_runs_ordering_states_and_paused_filter(tmp_path: Path):
    tfile = str(tmp_path / "timeline_tasks.json")
    store = TaskStore(tfile)
    base = datetime(2026, 12, 27, 10, 0, 0)

    t1 = store.add("Hourly Check", "0 * * * *", "Ping")
    t2 = store.add("Frequent Poll", "*/15 * * * *", "Poll")
    t3 = store.add("Paused Digest", "0 12 * * *", "Digest")
    store.pause_job(t3.id)

    sched = BackgroundScheduler(store)
    sched.snooze_job(t1.id, minutes=10, from_dt=base)

    active_runs = sched.get_upcoming_runs(limit=6, per_task=2, after_dt=base, include_paused=False)
    assert active_runs
    assert all(r["task_id"] != t3.id for r in active_runs)
    # Snoozed run for t1 at 10:10 should appear before t2's 10:15 run!
    assert active_runs[0]["task_id"] == t1.id
    assert active_runs[0]["state"] == "snoozed"
    run_times = [r["run_at"] for r in active_runs if r["run_at"]]
    assert run_times == sorted(run_times)

    with_paused = sched.get_upcoming_runs(limit=10, per_task=1, after_dt=base, include_paused=True)
    paused_rows = [r for r in with_paused if r["task_id"] == t3.id]
    assert len(paused_rows) == 1
    assert paused_rows[0]["state"] == "paused"
    assert paused_rows[0]["run_at"] is None


def test_strings_have_symmetric_scheduler_timeline_keys():
    required = {
        "auto_timeline_title",
        "auto_job_pause",
        "auto_job_resume",
        "auto_job_snooze",
    }
    assert required <= set(STRINGS["en"].keys())
    assert required <= set(STRINGS["hinglish"].keys())


def test_automation_dialog_syntax_valid():
    py_compile.compile(
        str(Path(__file__).resolve().parent.parent / "automation_dialog.py"),
        doraise=True,
    )


def test_automation_dialog_timeline_ui_controls(tmp_path: Path):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from automation_dialog import AutomationDialog

    store = TaskStore(str(tmp_path / "ui_tasks.json"))
    t1 = store.add("Timeline Job", "*/15 * * * *", "Check notes")
    sched = BackgroundScheduler(store)

    dlg = AutomationDialog(window=object(), store=store, scheduler=sched)
    assert dlg.timeline_table.rowCount() >= 1

    dlg.on_pause_resume_job(t1.id)
    assert store.get(t1.id).paused is True
    assert any(
        dlg.timeline_table.item(r, 2).text().lower() == "paused"
        for r in range(dlg.timeline_table.rowCount())
    )

    dlg.on_snooze_job(t1.id, minutes=15)
    assert store.get(t1.id).last_status == "snoozed"
    dlg.close()
