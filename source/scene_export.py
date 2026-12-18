"""Lossless scene writers and validated publication of file/directory outputs."""

from pathlib import Path
from hashlib import sha256
import shutil
import json

import numpy as np
import tifffile

from source.scene_io import Dataset

SUFFIX = {
    "Imaris": ".ims",
    "TIFF": ".tif",
    "BigTIFF": ".btf",
    "OME-TIFF": ".ome.tiff",
    "OME-Zarr": ".ome.zarr",
}


def processing_tag(iterations, regularizations, default_iterations=20, default_regularization=.002):
    def label(values, default, fmt):
        counts = {int(key): value for key, value in values.items()}
        if not counts:
            return format(default, fmt)
        if len(set(counts.values())) == 1:
            return format(next(iter(counts.values())), fmt)
        return "_".join(f"C{key + 1}-{value:{fmt}}" for key, value in sorted(counts.items()))

    return (f"iter{label(iterations, default_iterations, '')}"
            f"_reg{label(regularizations, default_regularization, '.10g')}")


def destination(scene, requested, tag, *, disambiguate=False):
    family = requested
    if family == "Follow input":
        family = scene.family if scene.family in SUFFIX else "OME-TIFF"
    path = Path(scene.path)
    suffix = SUFFIX[family]
    stem = path.stem if scene.family == "Imaris" else path.name
    # Keep historical IMS names when they identify a single input.
    if scene.family != "Imaris" or disambiguate:
        identity = f"{scene.path}\0{scene.index}".encode()
        stem += "-" + sha256(identity).hexdigest()[:10]
    if scene.series_count > 1:
        stem += f"_scene{scene.index + 1}"
    if requested == "Follow input" and scene.family == family:
        suffix = (
            "".join(path.suffixes[-2:])
            if path.stem.lower().endswith(".ome")
            else path.suffix
        )
    return family, f"{stem}_deconvolved_{tag}{suffix}"


def output_dtype(dtype, family, *, processing):
    source = np.dtype(dtype)
    # Keep the existing extra headroom for deconvolution of 8-bit data.
    dtype = np.dtype({"uint8": "uint16", "int8": "int16"}.get(source.name, source)
                     if processing else source)
    supported = {"uint8", "uint16", "uint32", "float32"}
    if family != "Imaris":
        supported.update({"int8", "int16", "int32", "float64"})
    if family in ("TIFF", "BigTIFF", "OME-Zarr") and not processing:
        supported.update({"int64", "uint64"})
    if dtype.name not in supported:
        raise ValueError(
            f"{family} cannot safely {'process' if processing else 'store'} {source.name} "
            "in DeconFlow. Select a compatible format or convert the input explicitly."
        )
    return dtype


def preflight(scene, requested, processing):
    if scene.shape[2] < 2:
        raise ValueError(f"{scene.label} is a single-plane image. Select a Z-stack with at least two slices.")
    family, _ = destination(scene, requested, "")
    return output_dtype(scene.dtype, family, processing=processing)


def encode(staged, output, bounds, processed):
    # One common gain across processed channels and time points preserves ratios.
    dtype = output.dtype
    factor = 1.0
    integer = dtype.kind in "iu"
    if integer and processed:
        limits = np.iinfo(dtype)
        for c in processed:
            low, high = bounds[c]
            if high > limits.max:
                factor = min(factor, limits.max / high)
            if low < limits.min:
                if limits.min == 0:
                    raise ValueError("Negative result cannot be represented in unsigned output.")
                factor = min(factor, limits.min / low)
    for t, c in np.ndindex(staged.shape[:2]):
        if integer and c in processed:
            block = staged[t, c].astype(np.float64)
            np.multiply(block, factor, out=block)
            np.rint(block, out=block)
            if not np.isfinite(block).all() or block.min() < limits.min or block.max() > limits.max:
                raise ValueError(f"Invalid integer output at T{t + 1}, C{c + 1}")
            output[t, c] = block
        else:
            output[t, c] = staged[t, c]
    output.flush()
    return factor


def display_ranges(output):
    ranges = []
    for c in range(output.shape[1]):
        low, high = np.inf, -np.inf
        for volume in output[:, c]:
            if output.dtype.kind == "f" and not np.isfinite(volume).all():
                volume = volume[np.isfinite(volume)]
            if volume.size:
                low = min(low, float(volume.min()))
                high = max(high, float(volume.max()))
        if low >= high:
            low, high = min(0., low), max(0., high)
            if low == high:
                high = 1.
        ranges.append((low, high))
    return ranges


def color_hex(ch):
    return "".join(f"{round(255 * v):02X}" for v in ch["color"])


def ome_description(data, meta, source, index, processed):
    """Use new storage/layout metadata and retain this image's acquisition context."""
    from ome_types import from_xml, to_xml
    from app_version import APP_NAME, __version__

    xml = tifffile.OmeXml(Creator=f"{APP_NAME} {__version__}")
    y, x = data.shape[-2:]
    xml.addimage(data.dtype, data.shape, (data.size // (y*x), 1, 1, y, x, 1), **meta)
    result = from_xml(xml.tostring())
    image = result.images[0]
    pixels = image.pixels
    original = source.images[index]
    for key in ("instruments", "experimenters", "experimenter_groups", "experiments",
                "structured_annotations", "rights"):
        setattr(result, key, getattr(source, key))
    for key in ("experimenter_ref", "experimenter_group_ref", "experiment_ref",
                "description", "instrument_ref", "objective_settings", "imaging_environment",
                "stage_label", "annotation_refs"):
        setattr(image, key, getattr(original, key))
    ids = {ref.id for ref in original.roi_refs}
    result.rois = [roi for roi in source.rois if roi.id in ids]
    image.roi_refs = original.roi_refs
    if not processed:
        pixels.significant_bits = original.pixels.significant_bits
    pixels.time_increment = original.pixels.time_increment
    pixels.time_increment_unit = original.pixels.time_increment_unit
    if len(original.pixels.channels) == len(pixels.channels):
        for old, new in zip(original.pixels.channels, pixels.channels):
            for key in type(old).model_fields:
                if key.startswith(("excitation_wavelength", "emission_wavelength")):
                    continue
                if key not in {"name", "color", "samples_per_pixel", "id"}:
                    setattr(new, key, getattr(old, key))
    return to_xml(result, exclude_defaults=False).encode("utf-8")


def write_scene(data, path, family, scene, ranges, record, *, follow=False,
                source_ome=None, imagej=None):
    channels = scene.channels
    names = [ch["name"] for ch in channels]
    omissions = record.setdefault("metadata_notes", [])
    if scene.family == "Bio-Formats":
        omissions.append(
            "Vendor-specific acquisition fields outside the exported scene metadata are omitted."
        )
    if scene.family == "Imaris" and family != "Imaris":
        omissions.append(
            "Imaris-specific DataSetInfo sections, scene objects and resolution pyramids are omitted."
        )
    if family == "Imaris":
        from source.ims_writer import write_imaris

        native = scene.family == "Imaris"
        if scene.planes:
            omissions.append(
                "IMS stores time-point timestamps and image extents. Individual plane acquisition records are omitted."
            )
        if not native and any(v is None for v in scene.spacing):
            omissions.append(
                "IMS requires extents. Missing spatial scales use one micrometer per pixel."
            )
        if not native and not scene.times and data.shape[0] > 1:
            omissions.append(
                "Source time intervals unavailable. IMS time points use the same timestamp."
            )
        if not native and not scene.acquired:
            omissions.append(
                "IMS absolute time origin unavailable. Relative times anchored to 1970-01-01."
            )
        write_imaris(
            data,
            path,
            source_ims=scene.path if native else None,
            scene=scene,
            channel_names=names,
            channel_colors=[ch["color"] for ch in channels],
            excitation_wavelengths_nm=[ch.get("excitation_nm") for ch in channels],
            emission_wavelengths_nm=[ch.get("emission_nm") for ch in channels],
            channel_ranges=ranges,
            actions=[ch["action"] for ch in record.get("channels", [])],
        )
        return
    details = dict(
        name=scene.name,
        channels=channels,
        spacing=scene.spacing,
        times=scene.times,
        acquired=scene.acquired,
        origin=scene.origin,
        planes=scene.planes,
    )
    if family == "OME-Zarr":
        from bioio_ome_zarr.writers import OMEZarrWriter
        from bioio_ome_zarr.writers.metadata import Channel
        import zarr

        version = 3 if follow and scene.ngff == "0.5" else 2
        dt = np.diff(scene.times)
        regular = len(dt) and dt[0] > 0 and np.allclose(dt, dt[0])
        dims = tuple(min(n, b) for n, b in zip(data.shape, (1, 1, 16, 256, 256)))
        colors = [
            Channel(
                label=ch["name"],
                color=color_hex(ch),
                window=dict(start=lo, end=hi, min=lo, max=hi),
            )
            for ch, (lo, hi) in zip(channels, ranges)
        ]
        offset = [scene.times[0] if regular else 0.0, 0.0, *scene.origin]
        with OMEZarrWriter(
            str(path),
            [data.shape],
            data.dtype,
            zarr_format=version,
            chunk_shape=dims,
            channels=colors,
            image_name=scene.name,
            root_transform=dict(type="translation", translation=offset)
            if any(offset)
            else None,
            axes_names=list("tczyx"),
            axes_types=["time", "channel", *(["space"] * 3)],
            axes_units=[
                "second" if regular else None,
                None,
                *["micrometer" if v else None for v in scene.spacing],
            ],
            physical_pixel_size=[
                float(dt[0]) if regular else 1.0,
                1.0,
                *(v or 1.0 for v in scene.spacing),
            ],
        ) as writer:
            for t, c in np.ndindex(data.shape[:2]):
                region = (
                    slice(t, t + 1),
                    slice(c, c + 1),
                    *(slice(0, n) for n in data.shape[2:]),
                )
                writer.write_region(data[region], region)
        zarr.open_group(str(path), mode="r+").attrs["deconflow"] = details
        return
    bigtiff = family == "BigTIFF" or (follow and scene.bigtiff) or data.nbytes >= 2**32 - 2**25
    # ImageJ hyperstacks are classic TIFF only. Use OME-XML for BigTIFF axes.
    ome = family == "OME-TIFF" or (bigtiff and data.dtype.name not in ("int64", "uint64"))
    meta = {"axes": "TCZYX"}
    if ome:
        rgba = [
            int.from_bytes(bytes.fromhex(color_hex(ch) + "FF"), "big", signed=True)
            for ch in channels
        ]
        entries = []
        for name, color, ch in zip(names, rgba, channels):
            entry = dict(Name=name, Color=color)
            for field, key in (
                ("ExcitationWavelength", "excitation_nm"),
                ("EmissionWavelength", "emission_nm"),
            ):
                if ch.get(key) is not None:
                    entry[field] = ch[key]
            entries.append(entry)
        meta.update(Name=scene.name, Channel=entries)
        if scene.acquired:
            meta["AcquisitionDate"] = scene.acquired
        for a, v in zip("ZYX", scene.spacing):
            if v is not None:
                meta["PhysicalSize" + a] = v
                meta["PhysicalSize" + a + "Unit"] = "µm"
        if scene.planes or scene.times or any(scene.origin):
            recorded = {(t, c, z): fields for t, c, z, fields in scene.planes}
            planes = []
            for t, c, z in np.ndindex(data.shape[:3]):
                plane = dict(recorded.get((t, c, z), {}))
                if scene.times:
                    plane.setdefault("DeltaT", scene.times[t])
                if any(scene.origin):
                    for axis, value in zip("ZYX", scene.origin):
                        key = "Position" + axis
                        if key not in plane:
                            plane[key] = value + (
                                z * (scene.spacing[0] or 0.0) if axis == "Z" else 0.0
                            )
                            plane[key + "Unit"] = "µm"
                planes.append(plane)
            meta["Plane"] = planes
    else:
        meta["deconflow"] = details
    dy, dx = scene.spacing[1:]
    resolution = (
        dict(resolution=(10000.0 / dx, 10000.0 / dy), resolutionunit="CENTIMETER")
        if dx and dy and 10000.0 / min(dx, dy) <= 2**32 - 1
        else {}
    )
    options = {}
    if ome and source_ome is not None:
        processed = any(ch["action"] != "preserve" for ch in record["channels"])
        options["description"] = ome_description(data, meta, source_ome, scene.index, processed)
        # Supply our own UTF-8 OME-XML instead of a second generated description.
        ome, meta = False, None
    elif not ome and data.dtype.name in ("uint8", "uint16", "float32"):
        # ImageJ hyperstacks use Z before C in memory. Keep the full private
        # metadata too, as the ImageJ fields only support regular time steps.
        data = data.transpose(0, 2, 1, 3, 4)
        options["imagej"] = True
        meta = dict(imagej or {})
        if any(ch["action"] != "preserve" for ch in record.get("channels", [])):
            meta.pop("Ranges", None)
            meta.pop("min", None)
            meta.pop("max", None)
        meta.update(axes="TZCYX", deconflow=json.dumps(details))
        if dx and dy:
            meta["unit"] = "um"
            meta.pop("yunit", None)
        if scene.spacing[0]:
            meta.update(spacing=scene.spacing[0], zunit="um")
        dt = np.diff(scene.times)
        if len(dt) and dt[0] > 0 and np.allclose(dt, dt[0]):
            meta.update(finterval=float(dt[0]), tunit="s")
        if not imagej or any(ch["requested_output_name"] != ch["input_name"]
                                 for ch in record.get("channels", [])):
            meta["Labels"] = names * (data.shape[0] * data.shape[1])
    elif not ome:
        omissions.append("TIFF dimensions and calibration use tifffile JSON for this dtype. "
                         "Use OME-TIFF for interoperability.")
    tifffile.imwrite(
        path,
        data,
        **options,
        **resolution,
        ome=ome,
        metadata=meta,
        photometric="minisblack",
        compression="deflate",
        bigtiff=bigtiff,
    )


def validate_output(path, expected, scene, source, processed):
    with Dataset(path) as ds:
        actual = ds.select(0)
        if actual.shape != expected.shape or np.dtype(actual.dtype) != expected.dtype:
            raise ValueError(
                f"Output dimensions or dtype mismatch: {actual.shape}, {actual.dtype}"
            )
        if [ch["name"] for ch in actual.channels] != [
            ch["name"] for ch in scene.channels
        ]:
            raise ValueError("Output channel names differ")
        for wanted, found in zip(scene.channels, actual.channels):
            if not np.allclose(wanted["color"], found["color"], atol=1 / 255 + 1e-5):
                raise ValueError(f"Output channel color differs for {wanted['name']}")
        if scene.times and (
            len(scene.times) != len(actual.times)
            or not np.allclose(scene.times, actual.times, rtol=0, atol=0.002)
        ):
            raise ValueError("Output frame timestamps differ")
        for key in ("spacing", "origin"):
            for wanted, found in zip(getattr(scene, key), getattr(actual, key)):
                if wanted is not None and (found is None or not np.isclose(wanted, found, rtol=1e-6, atol=1e-9)):
                    raise ValueError(f"Output {key} mismatch: {wanted} vs {found}")
        for wanted, found in zip(scene.channels, actual.channels):
            for key in ("excitation_nm", "emission_nm"):
                if wanted.get(key) is not None and (
                    found.get(key) is None or not np.isclose(wanted[key], found[key])
                ):
                    raise ValueError(f"Output {key} differs for {wanted['name']}")
        if scene.acquired and actual.acquired != scene.acquired:
            from datetime import datetime
            if not actual.acquired or datetime.fromisoformat(scene.acquired) != datetime.fromisoformat(actual.acquired):
                raise ValueError("Output acquisition date differs")
        if actual.family != "Imaris" and scene.planes:
            planes = {(t, c, z): fields for t, c, z, fields in actual.planes}
            for t, c, z, fields in scene.planes:
                found = planes.get((t, c, z), {})
                if any(found.get(k) != v for k, v in fields.items()):
                    raise ValueError(f"Output plane metadata differs at T{t+1}, C{c+1}, Z{z+1}")
        for t, c in np.ndindex(expected.shape[:2]):
            pixels = ds.volume(t, c)
            if c not in processed and not np.array_equal(pixels, source.volume(t, c), equal_nan=True):
                raise ValueError(f"Unprocessed pixels changed at T{t + 1}, C{c + 1}")
            if not np.array_equal(pixels, expected[t, c], equal_nan=True):
                raise ValueError(f"Output pixels differ at T{t + 1}, C{c + 1}")


def publish(staged, target, overwrite):
    from source.platform_support import exclusive_file_lock

    with exclusive_file_lock(
        target.parent / ".deconflow-publish.lock", 30, lambda: None
    ):
        _replace(staged, target, overwrite)


def _replace(staged, target, overwrite):
    backup = target.with_name(f".{target.name}.deconflow-previous")
    if backup.is_dir():
        if target.exists():
            shutil.rmtree(backup)
        else:
            backup.rename(target)
    if target.exists() and not overwrite:
        raise FileExistsError(target)
    if not target.is_dir():
        staged.replace(target)
        return
    target.rename(backup)
    try:
        staged.rename(target)
    except BaseException:
        backup.rename(target)
        raise
    shutil.rmtree(backup)
