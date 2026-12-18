"""Non-modal job list. Row selection and inclusion in a run are independent."""
import tkinter as tk
from tkinter import ttk

from source.interaction import scroll_pixels
from source.ui_style import is_dark


def enable(widget, enabled):
    widget.state(["!disabled" if enabled else "disabled"])


class JobRow:
    def __init__(self, view, job, row):
        self.view, self.job = view, job
        parent = view.listing
        surface = ttk.Style(parent).lookup("TFrame", "background") or view.window.cget("background")
        self.background = tk.Canvas(parent, width=1, height=1, background=surface,
                                    highlightthickness=0, borderwidth=0)
        self.background.grid(row=row, column=0, columnspan=6, sticky="nsew")
        self.background.bind("<Configure>", self.draw_outline)
        self.checked = tk.BooleanVar(parent, job.checked)
        self.overwrite = tk.BooleanVar(parent, job.settings["OVERWRITE"])
        self.name = tk.StringVar(parent, job.name)
        self.check = ttk.Checkbutton(parent, variable=self.checked, command=self.toggle)
        self.entry = ttk.Entry(parent, width=1, textvariable=self.name)
        self.replace = ttk.Checkbutton(parent, variable=self.overwrite, command=self.toggle_overwrite)
        self.progress = ttk.Progressbar(parent, maximum=job.total, length=100)
        self.count = ttk.Label(parent, width=9, anchor="center")
        self.status = ttk.Label(parent, width=17, anchor="w")
        for col, widget in enumerate((self.check, self.entry, self.replace, self.progress,
                                      self.count, self.status)):
            widget.grid(row=row, column=col, sticky="" if col in (0, 2) else "ew", padx=6, pady=10)
        for widget in (self.background, self.count, self.status, self.progress):
            widget.bind("<Button-1>", lambda e: view.select(job))
            widget.bind("<Double-Button-1>", lambda e: view.select(job, load=True))
        self.entry.bind("<FocusIn>", lambda e: view.select(job))
        self.entry.bind("<Button-1>", lambda e: view.select(job))
        trace = self.name.trace_add("write", self.rename)
        self.entry.bind("<Destroy>", lambda event: self.name.trace_remove("write", trace))
        self.update()

    def rename(self, *args):
        self.job.name = self.name.get()
        if self.job is self.view.queue.selected:
            self.view.show_details()

    def toggle(self):
        self.job.checked = self.checked.get()
        self.view.select(self.job)

    def toggle_overwrite(self):
        self.view.queue.overwrite_output(self.job, self.overwrite.get())
        self.view.select(self.job)

    def draw_outline(self, event=None):
        canvas = self.background
        canvas.delete("outline")
        if self.job is not self.view.queue.selected:
            return
        left, top = 2, 2
        right, bottom = canvas.winfo_width() - 3, canvas.winfo_height() - 3
        if right <= left or bottom <= top:
            return
        r = min(15, (bottom - top) / 2, (right - left) / 2)
        # Cubic corners ease into the straight edges of the selection ring.
        k = r * .35
        canvas.create_line(
            left + r, top,
            left + r, top, right - r, top, right - r, top,
            right - k, top, right, top + k, right, top + r,
            right, top + r, right, bottom - r, right, bottom - r,
            right, bottom - k, right - k, bottom, right - r, bottom,
            right - r, bottom, left + r, bottom, left + r, bottom,
            left + k, bottom, left, bottom - k, left, bottom - r,
            left, bottom - r, left, top + r, left, top + r,
            left, top + k, left + k, top, left + r, top,
            smooth="raw", splinesteps=16, width=2, tags="outline",
            fill="#409cff" if is_dark(canvas) else "#007aff")

    def update(self):
        job = self.job
        self.checked.set(job.checked)
        self.progress.configure(value=job.finished)
        self.count.configure(text=f"{job.current}/{job.total}")
        label = f"{job.status} {job.channel}" if job.status == "Processing" and job.channel else job.status
        self.status.configure(text=label)


class JobWindow:
    def __init__(self, queue):
        self.queue = queue
        self.rows = {}
        window = self.window = tk.Toplevel(queue.app.window)
        window.title("Job Queue")
        window.geometry("940x640")
        window.minsize(800, 525)
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        body = ttk.Frame(window, padding=12)
        body.pack(fill="both", expand=True)
        toolbar = ttk.Frame(body)
        toolbar.pack(fill="x", pady=(0, 10))
        self.save = ttk.Button(toolbar, text="Add job", command=queue.save)
        self.save.pack(side="left")
        self.load_queue = ttk.Button(toolbar, text="Load job queue…", command=queue.load_queue)
        self.save_queue = ttk.Button(toolbar, text="Save job queue…", command=queue.save_queue)
        self.load_queue.pack(side="right")
        self.save_queue.pack(side="right", padx=5)
        table = ttk.Frame(body)
        table.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(table, height=100, width=1, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.canvas.yview)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.configure(yscrollcommand=scroll.set)
        self.listing = ttk.Frame(self.canvas)
        self.item = self.canvas.create_window(0, 0, anchor="nw", window=self.listing)
        self.canvas.bind("<Configure>", self.layout)
        self.listing.bind("<Configure>", self.layout)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            window.bind(event, self.wheel)

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=8)
        self.load = ttk.Button(actions, text="Load job", command=queue.load)
        self.overwrite = ttk.Button(actions, text="Overwrite job", command=lambda: queue.save(True))
        self.delete = ttk.Button(actions, text="Delete job", command=queue.delete)
        self.up = ttk.Button(actions, text="↑", width=3, command=lambda: queue.move(-1))
        self.down = ttk.Button(actions, text="↓", width=3, command=lambda: queue.move(1))
        for button in (self.load, self.overwrite, self.delete):
            button.pack(side="left", padx=(0, 5))
        for button in (self.down, self.up):
            button.pack(side="right", padx=(5, 0))

        box = ttk.LabelFrame(body, text="Job details", padding=6)
        box.pack(fill="x")
        self.details = tk.Text(box, width=1, height=9, font="TkDefaultFont", wrap="word",
                               tabs=("110",), relief="flat", padx=5, pady=4, state="disabled")
        scrollbar = ttk.Scrollbar(box, command=self.details.yview)
        self.details.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.details.pack(fill="x", expand=True)
        status = ttk.Label(body, textvariable=queue.status, width=1, anchor="w", justify="left")
        status.pack(fill="x", pady=9)
        status.bind("<Configure>", lambda e: status.configure(wraplength=max(1, e.width - 4)))
        bottom = ttk.Frame(body)
        bottom.pack(fill="x")
        self.run = ttk.Button(bottom, command=queue.start)
        self.run.pack(side="left")
        self.cancel = ttk.Button(bottom, text="Cancel queue", command=queue.app.cancel)
        self.cancel.pack(side="left", padx=5)
        self.proceed = ttk.Checkbutton(bottom, text="Continue on error", variable=queue.continue_on_error)
        self.proceed.pack(side="left", padx=8)
        ttk.Button(bottom, text="Close", command=window.withdraw).pack(side="right")

    def wheel(self, event):
        if str(event.widget).startswith(str(self.canvas)):
            scroll_pixels(self.canvas, event)

    def layout(self, event=None):
        height = max(self.canvas.winfo_height(), self.listing.winfo_reqheight())
        width = self.canvas.winfo_width()
        self.canvas.itemconfigure(self.item, width=width, height=height)
        self.canvas.configure(scrollregion=(0, 0, width, height))

    def rebuild(self):
        for widget in self.listing.winfo_children():
            widget.destroy()
        self.rows.clear()
        q = self.queue
        columns = (("Run", 5), ("Job name", 1), ("Overwrite existing", 17),
                   ("Progress", 13), ("", 9), ("Status", 17))
        for col, (text, width) in enumerate(columns):
            self.listing.columnconfigure(col, weight={1: 3, 3: 1}.get(col, 0))
            ttk.Label(self.listing, text=text, width=width, anchor="center" if col in (0, 2) else "w").grid(
                row=0, column=col, sticky="ew", padx=6, pady=5)
        for row, job in enumerate(q.items, 1):
            self.rows[job] = JobRow(self, job, row)
        self.select(q.selected)
        self.window.after_idle(self.reveal)

    def reveal(self):
        self.layout()
        job = self.queue.selected
        if job:
            row = self.rows[job].background
            height = self.listing.winfo_reqheight()
            top, bottom = self.canvas.yview()
            y = row.winfo_y()
            if y < top * height or y + row.winfo_height() > bottom * height:
                self.canvas.yview_moveto(max(0, (y - 35) / height))

    def select(self, job, load=False):
        previous = self.queue.selected
        self.queue.selected = job
        if previous in self.rows and previous is not job:
            self.rows[previous].draw_outline()
        if job:
            self.rows[job].draw_outline()
        self.show_details()
        self.update_controls()
        if job and load:
            self.queue.load()

    def show_details(self):
        job = self.queue.selected
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        values = job.details() if job else {}
        keys = ("Job", "Input", "Output", "Selection", "PSFs", "PSF export", "Processing", "Results", "Problem")
        self.details.insert("1.0", "\n".join(f"{key}\t{values.get(key, '')}" for key in keys))
        self.details.configure(state="disabled")

    def update_row(self, job):
        self.rows[job].update()
        if job is self.queue.selected:
            position = self.details.yview()[0]
            self.show_details()
            self.details.yview_moveto(position)

    def update_controls(self):
        q = self.queue
        idle = q.idle
        has_selection = idle and q.selected is not None
        index = q.items.index(q.selected) if has_selection else -1
        enable(self.save, idle)
        enable(self.save_queue, idle and q.items)
        enable(self.load_queue, idle)
        enable(self.proceed, idle)
        for button in (self.load, self.overwrite, self.delete):
            enable(button, has_selection)
        enable(self.up, index > 0)
        enable(self.down, has_selection and index < len(q.items)-1)
        for row in self.rows.values():
            for widget in (row.check, row.entry, row.replace):
                enable(widget, idle)
        count = sum(job.checked for job in q.items)
        self.run.configure(text=f"Run checked jobs ({count})")
        enable(self.run, idle and count and not q.app.process and not q.app.view_loading)
        enable(self.cancel, q.active and not q.stop.is_set())

