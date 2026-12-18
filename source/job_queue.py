"""Coordinate the session queue with the existing editor and batch workers."""
from copy import deepcopy
from pathlib import Path
import threading
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from source.jobs import Job, summary, validate_jobs
from source.job_window import JobWindow
from source.presets import load_preset, queue_data, save_preset
from source.psf_session import PSFSession


class JobQueue:
    def __init__(self, app, parent):
        self.app = app
        self.items = []
        self.view = self.selected = self.loading_state = None
        self.next_number = 1
        self.continue_on_error = tk.BooleanVar(value=False)
        self.baseline = None
        self.run = []
        self.current = self.session = self.progress = None
        self.stop = threading.Event()
        self.status = tk.StringVar()
        self.bar = ttk.Frame(parent, padding=(0, 0, 0, 5))
        self.bar.grid(row=0, column=0, sticky="ew")
        self.button = ttk.Button(self.bar, text="Job Queue…", command=self.open)
        self.button.pack(side="left")
        self.caption = ttk.Label(self.bar, width=1, anchor="w")
        self.caption.pack(side="left", fill="x", expand=True, padx=8)

    @property
    def active(self):
        return bool(self.run)

    @property
    def idle(self):
        a = self.app
        return not (a.batch_locked or a.scanning or self.loading_state or self.active)

    def open(self):
        if not self.view:
            self.view = JobWindow(self)
            self.refresh()
        self.view.window.deiconify()
        self.view.window.lift()

    def update_controls(self):
        if self.view:
            self.view.update_controls()

    def refresh(self):
        count = len(self.items)
        self.button.configure(text=f"Job Queue ({count})…" if count else "Job Queue…")
        if self.view:
            self.view.rebuild()

    def editor_state(self, selection=True):
        a = self.app
        return dict(
            fields={group: {k: var.get() for k, (var, _, _) in fields.items()}
                    for group, fields in a.fields.items()},
            auto={k: v.get() for k, v in a.auto_spacing_vars.items()},
            reference=a.settings_scene,
            selected=tuple(s.key for s in a.input_scenes if s.key not in a.unchecked_inputs) if selection else (),
            source=a.source.get(), imported=a.imported_files,
            export=a.export_enabled.get(), folder=a.export_folder.get(),
            preferences=a.preferences, definitions=a.definitions, assignments=a.assignments,
            signature=[c['name'] for c in a.active_channels], regularization=a.default_regularization)

    def label(self, job):
        return job.name.strip() or f"Job {self.items.index(job)+1}"

    def run_label(self):
        prefix = f"Job {self.index+1}/{len(self.run)}"
        name = self.current.name.strip()
        return prefix if not name or name == f"Job {self.index+1}" else f"{prefix} - {name}"

    def overwrite_output(self, job, value):
        if not self.idle:
            return
        job.settings["OVERWRITE"] = value
        job.editor["fields"]["Deconvolution"]["OVERWRITE"] = value
        self.app.fields["Deconvolution"]["OVERWRITE"][0].set(value)

    def save_file(self, kind, data, parent):
        if not self.idle:
            return
        path = filedialog.asksaveasfilename(
            parent=parent, title=f"Save {kind}", defaultextension=".json",
            initialfile=f"DeconFlow {kind}.json", filetypes=[("JSON files", "*.json")])
        if path:
            try:
                save_preset(path, kind, data)
                return True
            except (OSError, ValueError) as error:
                messagebox.showerror(f"Cannot save {kind}", str(error), parent=parent)

    def read_file(self, kind, parent):
        if not self.idle:
            return
        path = filedialog.askopenfilename(parent=parent, title=f"Load {kind}",
                                          filetypes=[("JSON files", "*.json")])
        if path:
            try:
                return load_preset(path, kind, self.app.fields)
            except (OSError, ValueError) as error:
                messagebox.showerror(f"Cannot load {kind}", str(error), parent=parent)

    def save_settings_file(self):
        state = self.editor_state()
        if self.save_file("settings", state, self.app.window):
            self.baseline = deepcopy(state)

    def load_settings_file(self):
        state = self.read_file("settings", self.app.window)
        if state is not None:
            self.restore(state, "settings", self.app.window)

    def save_queue(self):
        data = queue_data(self.items, self.continue_on_error.get())
        if self.save_file("job queue", data, self.view.window):
            self.status.set("Job queue saved.")

    def load_queue(self):
        result = self.read_file("job queue", self.view.window)
        if result is None:
            return
        if self.items and not messagebox.askyesno("Replace job queue?",
                "Replace the current job list with the saved queue?", parent=self.view.window):
            return
        self.items, proceed = result
        self.continue_on_error.set(proceed)
        self.selected = None
        self.next_number = len(self.items) + 1
        self.status.set("")
        self.refresh()

    def save(self, overwrite=False):
        if not self.idle:
            return
        parent = self.view.window
        try:
            request = self.app.prepare_request("batch", snapshot=True)
        except (ValueError, OSError, tk.TclError) as error:
            messagebox.showerror("Cannot save job", str(error), parent=parent)
            return
        if overwrite:
            target = self.selected
            if not target or not messagebox.askyesno(
                    "Overwrite job?", f'Replace “{self.label(target)}” with the current settings?', parent=parent):
                return
            name = target.name
        else:
            while any(j.name == f"Job {self.next_number}" for j in self.items):
                self.next_number += 1
            name = f"Job {self.next_number}"
            self.next_number += 1
        job = Job(name, deepcopy(self.editor_state()), deepcopy(request))
        if overwrite:
            self.items[self.items.index(target)] = job
        else:
            self.items.append(job)
        self.selected = job
        self.baseline = job.editor
        self.status.set("")
        self.refresh()

    def delete(self):
        job = self.selected
        if not self.idle or not job or not messagebox.askyesno(
                "Delete job?", f'Remove “{self.label(job)}” from the queue? Files on disk will be kept.',
                parent=self.view.window):
            return
        self.items.remove(job)
        self.selected = None
        self.status.set("")
        self.refresh()

    def move(self, delta):
        if not self.idle or not self.selected:
            return
        index = self.items.index(self.selected)
        if 0 <= index + delta < len(self.items):
            self.items.insert(index + delta, self.items.pop(index))
            self.refresh()

    def load(self):
        job = self.selected
        if not job or not self.idle:
            return
        self.restore(job.editor, self.label(job), self.view.window)

    def restore(self, editor, name, parent):
        if self.baseline is not None and self.editor_state() != self.baseline:
            if not messagebox.askyesno("Discard unsaved edits?",
                    f'Load “{name}” and discard the current edits?', parent=parent):
                return
        a = self.app
        a.cancel()
        a.preview.clear()
        a.psf_view.invalidate()
        self.loading_state = editor
        state = deepcopy(editor)
        # Suppress traces until discovery has restored the exact selection.
        a.loading = True
        for group, values in state["fields"].items():
            for key, value in values.items():
                a.fields[group][key][0].set(value)
        for key, value in state["auto"].items():
            a.auto_spacing_vars[key].set(value)
        a.source.set(state["source"])
        a.imported_files = state["imported"]
        a.refresh_external()
        a.export_enabled.set(state["export"])
        a.export_folder.set(state["folder"])
        a.default_regularization = state["regularization"]
        a.preferences.clear()
        a.preferences.update(state["preferences"])
        a.definitions = state["definitions"]
        a.assignments = state["assignments"]
        a.signature = state["signature"]
        a.preset_channels = list(a.signature)
        a.scene_settings.clear()
        a.settings_scene = None
        a.show_source()
        a.refresh_input()
        a.set_batch_locked(True)
        # Loading suppresses the editor's normal trace-driven activity updates.
        for button in (a.run_button, a.run_single_button, a.psf_view.view_button, a.psf_view.sync_button):
            button.configure(state="disabled")
        self.status.set(f"Loading {name}…")
        self.update_controls()

    def restore_selection(self):
        a = self.app
        selected = set(self.loading_state["selected"])
        a.unchecked_inputs = {s.key for s in a.input_scenes} - selected

    def restore_reference(self):
        a = self.app
        label = a.preview.scene_labels.get(self.loading_state["reference"])
        if label:
            a.preview.filename.set(label)
        a.set_batch_locked(False)
        a.loading = False

    def scanned(self):
        if self.loading_state:
            missing = len(set(self.loading_state["selected"]) - set(self.app.preview.scene_labels))
            self.loading_state = None
            self.baseline = deepcopy(self.editor_state())
            self.status.set(f"{missing} saved Z-stacks are unavailable." if missing else "")
            self.update_controls()
        elif self.baseline is None:
            self.baseline = deepcopy(self.editor_state())

    def start(self):
        a = self.app
        if not self.idle or a.process or a.view_loading:
            return
        self.run = [job for job in self.items if job.checked]
        if not self.run:
            return
        self.stop.clear()
        self.reference = a.preview.filename.get()
        a.cancel_psf_sync()
        a.pending = None
        a.preview.cancel_deconvolution()
        a.set_batch_locked(True)
        self.show_status("Checking inputs and destinations…")
        a.update_activity()

        def validate():
            try:
                problems, replacements, conflict = validate_jobs(self.run, self.stop)
            except Exception as error:
                problems, replacements, conflict = {self.run[0]: str(error)}, [], True
            a.events.put(("queue_checked", problems, replacements, conflict))

        threading.Thread(target=validate, daemon=True).start()

    def checked(self, problems, replacements, conflict):
        if self.stop.is_set():
            self.unlock("Queue cancelled")
            return
        for job in self.run:
            if job.status == "Check settings":
                job.status, job.error = "Queued", ""
        if problems and (conflict or not self.continue_on_error.get() or len(problems) == len(self.run)):
            for job, error in problems.items():
                job.status, job.error = "Check settings", error
            self.selected = next(iter(problems))
            self.unlock("Resolve queue problems before running.")
            self.open()
            messagebox.showerror("Cannot start queue", "\n\n".join(
                f"{self.label(job)}\n{error}" for job, error in problems.items()), parent=self.view.window)
            return
        if replacements:
            self.open()
            if not messagebox.askyesno("Replace exported PSFs?",
                    "Replace these files during this run?\n\n" + "\n".join(map(str, replacements)),
                    parent=self.view.window):
                self.unlock("Queue cancelled")
                return
        self.replacements = set(replacements)
        for job in self.run:
            job.reset()
            if job in problems:
                job.status, job.error = "Failed", problems[job]
                self.app.log(f"{self.label(job)} - {job.error}\n")
        self.refresh()
        self.begin(next(i for i,j in enumerate(self.run) if j not in problems))

    def begin(self, index):
        self.index = index
        self.current = job = self.run[index]
        self.app.log(f"\n{self.run_label()}\n")
        try:
            self.session = PSFSession()
            self.progress = Path(self.session.directory.name) / "progress.jsonl"
            self.progress.touch()
            request = deepcopy(job.request)
            request.update(started=perf_counter(), session=self.session)
            request["settings"]["PROGRESS_FILE"] = str(self.progress)
            self.app.preview.preferences = deepcopy(job.editor["preferences"])
            self.app.resolve(request)
        except Exception as error:
            self.finish_job(str(error))

    def show_status(self, text):
        self.status.set(text)
        self.caption.configure(text=text)

    def stage(self, stage):
        job = self.current
        job.status = stage
        count = f" {job.current}/{job.total}" if job.current else ""
        channel = f", {job.channel}" if job.channel else ""
        filename = f", {job.filename}" if job.filename else ""
        self.status.set(f"{self.run_label()}, {stage}{count}{channel}{filename}")
        self.caption.configure(text=f"{stage}{count}{channel}, {self.run_label()}")
        self.view.update_row(job)

    def poll_progress(self):
        if self.progress and self.current:
            try:
                if self.current.read_progress(self.progress) and not self.stop.is_set():
                    self.stage("Processing")
            except (OSError, ValueError) as error:
                # Never let an unreadable progress stream break the Tk poll
                # loop. Incomplete counts stop the queue when this worker exits.
                self.progress = None
                self.app.log(f"Cannot read job progress: {error}\n")

    def finish_job(self, error=None, cancelled=False):
        self.poll_progress()
        job = self.current
        self.progress = None
        if self.session:
            self.session.close()
            self.session = None
        if cancelled or self.stop.is_set():
            job.status = "Cancelled"
        elif error or job.counts["failed"] or job.finished != job.total:
            job.status = "Failed"
            job.error = error or "Incomplete batch. See the report."
        else:
            job.status = "Completed"
            job.checked = False
        self.view.update_row(job)
        if job.error:
            self.app.log(f"{self.label(job)} - {job.error}\n")
        advance = job.status == "Completed" or (job.status == "Failed" and self.continue_on_error.get())
        if advance:
            for index in range(self.index + 1, len(self.run)):
                if self.run[index].status == "Queued":
                    self.begin(index)
                    return
        failed = [item for item in self.run if item.status == "Failed"]
        self.selected = failed[0] if failed else job
        if job.status == "Cancelled":
            outcome = "Queue cancelled"
        elif failed:
            outcome = f"{len(failed)} job{'s' if len(failed) != 1 else ''} failed"
        else:
            outcome = "Queue complete"
        result = f"{outcome}. {summary(self.run)}"
        self.app.log(f"{result}\n")
        self.app.preview.clear()
        self.app.preview.filename.set(self.reference)
        self.app.preview.preferences = self.app.preferences
        self.unlock(result)
        if self.view.window.state() == "withdrawn":
            self.caption.configure(text=result)

    def unlock(self, message):
        self.current = None
        self.run = []
        self.status.set(message)
        self.caption.configure(text="")
        self.app.set_batch_locked(False)
        self.app.update_activity()
        self.refresh()
