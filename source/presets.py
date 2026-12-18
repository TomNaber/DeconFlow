"""Versioned JSON presets. Save editor values, never worker commands or runtime paths."""
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from source.jobs import Job
from source.processing_settings import ProcessingSettings
from source.median_kernels import kernel_label


def save_preset(path, kind, data):
    path = Path(path)
    contents = json.dumps(dict(format=f"DeconFlow {kind}", version=1, data=data),
                          ensure_ascii=False, allow_nan=False, indent=2)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def require(valid):
    if not valid:
        raise ValueError("Invalid or incomplete DeconFlow preset.")


def scene_key(value):
    path, index = value
    require(isinstance(path, str) and type(index) is int and index >= 0)
    return path, index


def decode_settings(state, schema):
    require(set(state["fields"]) == set(schema))
    for group, fields in schema.items():
        values = state["fields"][group]
        require(set(values) == set(fields))
        for key, (_, kind, _) in fields.items():
            require(isinstance(values[key], bool if kind is bool else str))
    require(state["source"] in ("internal", "external"))
    require(set(state["auto"]) == {"Z_STEP_UM", "XY_PIXEL_SIZE_UM"})
    require(all(type(v) is bool for v in state["auto"].values()))
    require(type(state["export"]) is bool and isinstance(state["folder"], str))
    require(isinstance(state["imported"], list) and all(isinstance(p, str) for p in state["imported"]))
    require(math.isfinite(state["regularization"]))
    require(set(state["assignments"]) == {"internal", "external"})
    for mapping in state["assignments"].values():
        require(all(k.isdigit() and isinstance(v, str) for k, v in mapping.items()))
    names = state["signature"]
    require(isinstance(names, list) and all(isinstance(n, str) for n in names))
    for table in ("preferences", "definitions"):
        require(isinstance(state[table], dict) and all(k.isdigit() for k in state[table]))
    targets = []
    for i in range(len(names)):
        row = state["definitions"][str(i)]
        require(all(k in row for k in ("name", "excitation_nm", "emission_nm")))
        targets.append(row["input_index"])
        pref = state["preferences"][str(i)]
        require(isinstance(pref["name"], str) and isinstance(pref["color"], str))
        kernel_label(pref.get("post_kernel", 3))
        for key in ("post_sigma_pixels", "post_sigma_intensity"):
            require(math.isfinite(float(pref.get(key, 1))))
    require(sorted(targets) == list(range(len(names))))
    state["selected"] = tuple(scene_key(key) for key in state["selected"])
    if state["reference"] is not None:
        state["reference"] = scene_key(state["reference"])
    return state


def queue_data(jobs, continue_on_error):
    return dict(continue_on_error=continue_on_error, jobs=[
        dict(name=job.name, checked=job.checked, editor=job.editor,
             external=job.request["external"],
             disambiguate=[i for i, entry in enumerate(job.settings["INPUT_FILES"])
                           if entry.get("disambiguate")])
        for job in jobs])


def decode_queue(data, schema):
    require(type(data["continue_on_error"]) is bool and isinstance(data["jobs"], list))
    jobs = []
    for saved in data["jobs"]:
        require(isinstance(saved["name"], str) and type(saved["checked"]) is bool)
        state = decode_settings(saved["editor"], schema)
        external = {int(k): v for k, v in saved["external"].items()}
        require(all(isinstance(p, str) for p in external.values()))
        inputs = [dict(path=p, index=i) for p, i in state["selected"]]
        for position in saved["disambiguate"]:
            inputs[position]["disambiguate"] = True
        request = ProcessingSettings(schema, state).batch_request(inputs, external, [])
        jobs.append(Job(saved["name"], state, request, checked=saved["checked"]))
    return jobs, data["continue_on_error"]


def load_preset(path, kind, schema):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        if document["format"] != f"DeconFlow {kind}" or document["version"] != 1:
            raise ValueError(f"Choose a DeconFlow {kind} file (version 1).")
        decode = decode_queue if kind == "job queue" else decode_settings
        return decode(document["data"], schema)
    except (KeyError, AttributeError, IndexError, TypeError, OverflowError) as error:
        raise ValueError("Invalid or incomplete DeconFlow preset.") from error
