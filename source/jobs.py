"""Batch snapshots, progress, and disk checks. No Tk or worker processes."""
from collections import Counter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from source.psf_channels import psf_filename, read_psf_channels
from source.scene_export import destination, preflight, processing_tag
from source.scene_io import Dataset


@dataclass(eq=False)
class Job:
    name: str
    editor: dict
    request: dict
    checked: bool = True
    status: str = "Queued"
    counts: Counter = field(default_factory=Counter)
    current: int = 0
    filename: str = ""
    channel: str = ""
    report: str = ""
    error: str = ""
    offset: int = 0

    @property
    def settings(self):
        return self.request["settings"]

    @property
    def total(self):
        return len(self.settings["INPUT_FILES"])

    @property
    def finished(self):
        return sum(self.counts.values())

    def reset(self):
        self.status = "Queued"
        self.counts.clear()
        self.current = self.offset = 0
        self.filename = self.channel = self.report = self.error = ""

    def read_progress(self, path):
        # The worker appends one JSON line per event. Retry a partial last
        # line on the next poll, including when a write spans multiple reads.
        changed = False
        with path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                self.offset += len(line)
                changed = True
                if "report" in event:
                    self.report = event["report"]
                elif event["status"] == "running":
                    self.current = event["index"]
                    self.filename = event["name"]
                    self.channel = ""
                elif event["status"] == "channel":
                    self.channel = f"C{event['channel']}"
                elif event["status"] == "saving":
                    self.channel = ""
                elif event["status"] in ("completed", "skipped", "failed"):
                    self.channel = ""
                    self.counts[event["status"]] += 1
        return changed

    def details(self):
        settings = self.settings
        generator = self.request["generator"]
        if generator:
            psfs = "Internal, " + ", ".join(
                f"C{c['index']+1} {c['name']} ({c['excitation_nm']:g}/{c['emission_nm']:g} nm)"
                for c in generator["CHANNELS"])
        else:
            assigned = [f"C{i+1} {path}" for i, path in self.request["external"].items()]
            psfs = "External, " + ", ".join(assigned) if assigned else "None"
        processing = []
        for i in settings["CHANNEL_INDICES"]:
            parts = []
            if i in self.request["enabled"]:
                parts.append(f"{settings['CHANNEL_ITERATIONS'][str(i)]} iterations")
                parts.append(f"reg {settings['CHANNEL_REGULARIZATION'][str(i)]:g}")
            method = settings["CHANNEL_POST_PROCESSING"][str(i)]["filter"]
            if method != "None":
                parts.append(method)
            processing.append(f"C{i+1} " + ", ".join(parts))
        rows = [
            ("Job", self.name),
            ("Input", settings["INPUT_DIR"]),
            ("Output", f"{settings['OUTPUT_DIR']}, {settings['OUTPUT_FORMAT']}"),
            ("Selection", f"{self.total} Z-stack{'s' if self.total != 1 else ''}"),
            ("PSFs", psfs),
            ("PSF export", self.request["export"] or "Off"),
            ("Processing", ". ".join(processing) or "Preserve channels"),
        ]
        if self.finished:
            rows.append(("Results", summary([self])))
        if self.error:
            rows.insert(0, ("Problem", self.error))
        return dict(rows)


def summary(jobs):
    counts = sum((job.counts for job in jobs), Counter())
    remaining = sum(job.total for job in jobs) - sum(counts.values())
    return (f"{counts['completed']} completed, {counts['skipped']} skipped, "
            f"{counts['failed']} failed, {remaining} remaining")


def check_folder(value):
    folder = Path(value).expanduser().resolve()
    parent = folder
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"Cannot write to {folder}")
    return folder


def targets(job, stop):
    """Use exactly the worker's naming and format rules without creating outputs."""
    request = job.request
    settings = job.settings
    if not Path(settings["INPUT_DIR"]).expanduser().is_dir():
        raise ValueError(f"Missing input folder: {settings['INPUT_DIR']}")
    if request["external"]:
        read_psf_channels(request["external"].values(), validate=True)
    if request["export"]:
        folder = check_folder(request["export"])
        for pos, channel in enumerate(request["generator"]["CHANNELS"]):
            yield folder / psf_filename(channel, pos), True
    output = check_folder(settings["OUTPUT_DIR"])
    tag = processing_tag(settings["CHANNEL_ITERATIONS"], settings["CHANNEL_REGULARIZATION"],
                         default_regularization=settings["RLTV_REGULARIZATION"])
    entries = settings["INPUT_FILES"]
    indices = settings["CHANNEL_INDICES"]
    for entry in entries:
        if stop.is_set():
            return
        with Dataset(entry["path"]) as reader:
            scene = reader.select(entry["index"])
            if len(entries) == 1 and any(i >= scene.shape[1] for i in indices):
                raise ValueError(f"Missing selected channel in {scene.label}")
            preflight(scene, settings["OUTPUT_FORMAT"], any(i < scene.shape[1] for i in indices))
            family, name = destination(scene, settings["OUTPUT_FORMAT"], tag,
                                       disambiguate=entry.get("disambiguate", False))
        path = output / name
        if settings["OVERWRITE"] and path.exists():
            if path.is_dir() != (family == "OME-Zarr"):
                raise ValueError(f"Destination has an incompatible file type: {path}")
        yield path, False


def validate_jobs(jobs, stop):
    problems, replacements, owners = {}, [], {}
    conflict = False
    sources = set()
    for job in jobs:
        if stop.is_set():
            return {}, [], False
        paths = [entry["path"] for entry in job.settings["INPUT_FILES"]]
        paths.extend(job.request["external"].values())
        try:
            sources.update(str(Path(path).resolve()).casefold() for path in set(paths))
        except OSError as error:
            problems[job] = str(error)
    for job in jobs:
        if stop.is_set():
            break
        try:
            for path, psf in targets(job, stop):
                key = str(path.resolve()).casefold()
                if key in sources:
                    conflict = True
                    raise ValueError(f"Destination is a queue input: {path}")
                if key in owners:
                    conflict = True
                    other = owners[key]
                    problems[other] = f"Destination also used by job {jobs.index(job)+1}: {path}"
                    raise ValueError(f"Destination also used by job {jobs.index(other)+1}: {path}")
                owners[key] = job
                if psf and path.exists():
                    if not path.is_file():
                        raise ValueError(f"Cannot replace PSF: {path}")
                    replacements.append((job, path))
        except Exception as error:
            problems[job] = str(error)
    return problems, [path for job, path in replacements if job not in problems], conflict
