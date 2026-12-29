"""Read-only statistics for the currently saved output images and local exports."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from statistics import mean
from uuid import uuid4
import csv
import json
import math
import re

from PIL import Image
from . import history_filters as history
from .history import image_path

PERIODS = ("All time", "Today", "Last 7 days", "Last 30 days", "This month")
GROUPS = ("Day", "Week", "Month")
FORMATS = ("CSV", "JSON", "PDF")
FIELDS = (
    "filename", "date", "date_source", "mode", "model", "width", "height",
    "size_bytes", "processing_seconds", "peak_allocated_vram_gb", "gpu", "memory_mode",
    "seed", "metadata_available", "current_matching_gpu_capacity_gib", "vram_exceeds_current_capacity",
)
SCOPE = "Currently saved output image files; deleted files and separate image exports are excluded."


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _number(value):
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0):
        return value
    return None


def _date(entry):
    raw = entry.metadata.get("timestamp")
    if isinstance(raw, str):
        try:
            return datetime.strptime(raw, "%Y%m%d_%H%M%S"), "metadata"
        except ValueError:
            try:
                dt = datetime.fromisoformat(raw)
                if dt.tzinfo is not None:
                    dt = dt.astimezone().replace(tzinfo=None)
                return dt, "metadata"
            except ValueError:
                pass
    match = re.search(r"(?<!\d)(\d{8}_\d{6})(?!\d)", entry.name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S"), "filename"
        except ValueError:
            pass
    return datetime.fromtimestamp(entry.modified_ns / 1e9), "file modification"


def _in_period(date, period, now):
    if period == PERIODS[0]:
        return True
    when = date.date()
    day = now.date()
    if when > day:
        return False
    if period == "Today":
        return when == day
    if period == "Last 7 days":
        return when >= day - timedelta(days=6)
    if period == "Last 30 days":
        return when >= day - timedelta(days=29)
    return when >= day.replace(day=1)


def _bucket(dt, group):
    if group == "Month":
        return dt.strftime("%Y-%m")
    if group == "Week":
        monday = dt.date() - timedelta(days=dt.weekday())
        return monday.isoformat()
    return dt.date().isoformat()


def _dimensions(root, name):
    try:
        # Pillow opens only the image header here. No full-size pixel decode.
        with Image.open(image_path(root, name)) as image:
            return image.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, None


def _counts(rows, key):
    counts = Counter(row[key] for row in rows)
    return [{"label": name, "count": count} for name, count in
            sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))]


def _mean(values):
    return round(mean(values), 2) if values else None


def current_gpu_capacities():
    """Query device properties, not GPU allocations; failure must not block a report."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        devices = defaultdict(set)
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            devices[props.name.strip().casefold()].add(props.total_memory / 1024**3)
        # Identically named devices with different capacities cannot be matched reliably.
        return {name: next(iter(values)) for name, values in devices.items() if len(values) == 1}
    except Exception:
        return {}


def build_report(root, period="All time", mode=history.ALL_MODES,
                 group="Day", now=None, gpu_capacities=None):
    if period not in PERIODS or group not in GROUPS:
        raise ValueError("Invalid report filter.")
    now = now or datetime.now()
    entries = history.scan_entries(root)
    gpu_capacities = gpu_capacities or {}
    modes, _ = history.filter_choices(entries, ("", mode, history.ALL_MODELS, history.SORTS[0]))
    rows = []
    activity = Counter()
    for entry in entries:
        dt, date_source = _date(entry)
        if not _in_period(dt, period, now) or (mode != history.ALL_MODES and entry.mode != mode):
            continue
        w, h = _dimensions(root, entry.name)
        meta = entry.metadata
        rows.append(dict(
            filename=entry.name, date=dt.isoformat(timespec="seconds"),
            date_source=date_source, mode=entry.mode, model=entry.model,
            width=w, height=h, size_bytes=entry.size_bytes,
            processing_seconds=_number(meta.get("generation_time_seconds")),
            peak_allocated_vram_gb=_number(meta.get("peak_allocated_vram_gb")),
            gpu=_text(meta.get("gpu")), memory_mode=_text(meta.get("memory_mode")),
            seed=meta.get("seed") if isinstance(meta.get("seed"), int)
                 and not isinstance(meta.get("seed"), bool) else None,
            metadata_available=bool(meta),
        ))
        row = rows[-1]
        capacity = _number(gpu_capacities.get(row["gpu"].casefold()))
        peak = row["peak_allocated_vram_gb"]
        row["current_matching_gpu_capacity_gib"] = round(capacity, 2) if capacity else None
        row["vram_exceeds_current_capacity"] = (
            peak > capacity + 0.01 if capacity and peak is not None else None
        )
        activity[_bucket(dt, group)] += 1
    rows.sort(key=lambda r: (r["date"], r["filename"]), reverse=True)
    times = [r["processing_seconds"] for r in rows if r["processing_seconds"] is not None]
    vram = [r["peak_allocated_vram_gb"] for r in rows if r["peak_allocated_vram_gb"] is not None]
    mp = [r["width"] * r["height"] / 1_000_000 for r in rows if r["width"] and r["height"]]
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"]].append(row)
    performance = []
    for name, items in groups.items():
        durations = [item["processing_seconds"] for item in items if item["processing_seconds"] is not None]
        peaks = [item["peak_allocated_vram_gb"] for item in items if item["peak_allocated_vram_gb"] is not None]
        performance.append(dict(model=name, images=len(items), timed_images=len(durations),
                                avg_seconds=_mean(durations), peak_vram_gb=max(peaks) if peaks else None))
    performance.sort(key=lambda item: (-item["images"], item["model"].casefold()))
    gpu_rows = [r for r in rows if r["gpu"] and r["gpu"].casefold() not in ("not used", "cpu", "none")]
    return {
        "version": 1, "created_at": now.isoformat(timespec="seconds"), "scope": SCOPE,
        "filters": {"period": period, "mode": mode, "activity_group": group},
        "summary": {
            "images": len(rows), "all_saved_images": len(entries),
            "image_bytes": sum(r["size_bytes"] for r in rows),
            "total_processing_seconds": round(sum(times), 2) if times else None,
            "average_processing_seconds": _mean(times),
            "average_megapixels": _mean(mp),
            "peak_allocated_vram_gb": max(vram) if vram else None,
            "metadata_count": sum(r["metadata_available"] for r in rows),
            "timed_images": len(times), "vram_samples": len(vram),
            "resolution_samples": len(mp),
            "vram_capacity_checked": sum(r["vram_exceeds_current_capacity"] is not None for r in rows),
            "vram_above_current_capacity": sum(r["vram_exceeds_current_capacity"] is True for r in rows),
            "date_fallback_count": sum(r["date_source"] != "metadata" for r in rows),
        },
        "by_mode": _counts(rows, "mode"), "by_model": _counts(rows, "model"),
        "activity": [{"label": name, "count": count} for name, count in sorted(activity.items())],
        "model_performance": performance, "by_gpu": _counts(gpu_rows, "gpu"),
        "images": rows, "mode_choices": modes,
    }


def _bytes(value):
    if value >= 1024**3:
        return f"{value / 1024**3:.2f} GiB"
    if value >= 1024**2:
        return f"{value / 1024**2:.2f} MiB"
    return f"{value / 1024:.1f} KiB"


def _duration(value):
    if value is None:
        return "N/A"
    if value >= 3600:
        return f"{int(value//3600)}h {int(value%3600//60):02d}m"
    if value >= 60:
        return f"{int(value//60)}m {int(value%60):02d}s"
    return f"{value:.2f}s"


def _measure(value, unit):
    return f"{value:.2f} {unit}" if value is not None else "N/A"


def summary_items(report):
    s = report["summary"]
    return [
        ("Saved images", f"{s['images']:,} / {s['all_saved_images']:,}"),
        ("Image storage", _bytes(s["image_bytes"])),
        ("Total processing time", _duration(s["total_processing_seconds"])),
        ("Average processing time", _duration(s["average_processing_seconds"])),
        ("Average resolution", _measure(s["average_megapixels"], "MP")),
        ("Recorded peak VRAM", _measure(s["peak_allocated_vram_gb"], "GiB")),
    ]


def coverage(report):
    s = report["summary"]
    return (f"Metadata: {s['metadata_count']}/{s['images']} · Timing: {s['timed_images']}/{s['images']} · "
            f"VRAM: {s['vram_samples']}/{s['images']} · Resolution: {s['resolution_samples']}/{s['images']}. "
            f"Dates inferred from filenames or file modification time: {s['date_fallback_count']}. "
            f"VRAM checked against matching current GPU capacity: {s.get('vram_capacity_checked', 0)}/{s['vram_samples']}. "
            "Missing metrics are excluded from averages; VRAM is the recorded peak allocation, not total GPU usage.")


def vram_warning(report):
    s = report["summary"]
    count = s.get("vram_above_current_capacity", 0)
    if not count:
        return ""
    capacities = sorted({(r["gpu"], r["current_matching_gpu_capacity_gib"])
                         for r in report["images"] if r.get("vram_exceeds_current_capacity") is True})
    devices = ", ".join(f"{name}: {cap:.2f} GiB" for name, cap in capacities)
    return (f"{count} recorded VRAM value(s) exceed the capacity of a currently installed GPU "
            f"with the same name ({devices}). Historical hardware may differ; reported allocations may exceed "
            "dedicated VRAM. Original measurements are retained, not treated as physical VRAM usage.")


def render_html(report):
    def bars(title, data, limit=12, activity=False):
        selected = data[-limit:] if activity else data[:limit]
        peak = max((row["count"] for row in selected), default=1)
        contents = []
        for row in selected:
            label = escape(row["label"])
            count = row["count"]
            pct = 100 * count / peak
            contents.append(f'<div class="report-bar-row"><span>{label}</span><strong>{count}</strong></div>'
                            f'<div class="report-track"><div style="width:{pct:.2f}%"></div></div>')
        note = f'<p class="report-note">Showing {len(selected)} of {len(data)} groups. Full data in export.</p>' if len(data) > limit else ""
        return (f'<section class="report-panel"><h3>{escape(title)}</h3>'
                + ("".join(contents) or '<p class="report-note">No data</p>') + note + '</section>')
    cards = "".join(f'<div class="report-stat"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
                    for label, value in summary_items(report))
    perf = "".join(f'<tr><td>{escape(row["model"])}</td><td>{row["images"]}</td>'
                   f'<td>{row["timed_images"]}</td><td>{escape(_duration(row["avg_seconds"]))}</td>'
                   f'<td>{escape(_measure(row["peak_vram_gb"], "GiB"))}</td></tr>'
                   for row in report["model_performance"][:12])
    table_note = ('<p class="report-note">Showing first 12 models. Full data in export.</p>'
                  if len(report["model_performance"]) > 12 else "")
    table = ('<section class="report-panel"><h3>Processing by model / tool</h3>'
             '<div class="report-table-scroll"><table><thead><tr><th>Model / tool</th><th>Images</th>'
             '<th>Timed</th><th>Avg. time</th><th>Peak VRAM</th></tr></thead><tbody>'
             + (perf or '<tr><td colspan="5">No data</td></tr>') + '</tbody></table></div>'
             + table_note + '</section>')
    group = report["filters"]["activity_group"]
    activity_title = "Activity by " + ("week (Monday start)" if group == "Week" else group.lower())
    return ('<div class="studio-report"><p class="report-note">'
            + escape(f'{report["filters"]["period"]} · {report["filters"]["mode"]} · Snapshot: {report["created_at"].replace("T", " ")}')
            + '</p><div class="report-stats">' + cards + '</div>'
            + (f'<p class="report-warning">{escape(vram_warning(report))}</p>' if vram_warning(report) else '')
            + '<div class="report-pair">' + bars("By mode", report["by_mode"]) + bars("By model / tool", report["by_model"])
            + '</div>' + bars(activity_title, report["activity"], activity=True)
            + table + (bars("GPU recorded", report["by_gpu"]) if report["by_gpu"] else "")
            + f'<p class="report-note">{escape(coverage(report))}</p>'
            + f'<p class="report-note">{escape(SCOPE)}</p></div>')


def _csv_value(value):
    # Prevent formula execution when opening untrusted text in a spreadsheet.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _write_csv(file, report):
    writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in report["images"]:
        writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _write_pdf(file, report):
    # Lazy import keeps generation, history, CSV and JSON available without ReportLab.
    try:
        from .report_pdf import write_pdf
    except ModuleNotFoundError as error:
        if error.name and error.name.split(".")[0] in ("reportlab", "charset_normalizer"):
            raise ValueError("PDF export requires ReportLab. Install it with: python -m pip install reportlab") from error
        raise
    write_pdf(file, report, summary_items(report), coverage(report),
              vram_warning(report), _duration, _measure)


def export_report(report, fmt, root):
    if not isinstance(report, dict) or report.get("version") != 1:
        raise ValueError("Refresh the report first.")
    if fmt not in FORMATS:
        raise ValueError("Choose CSV, JSON or PDF.")
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'report_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.{fmt.lower()}'
    created = False
    try:
        if fmt == "PDF":
            with path.open("xb") as file:
                created = True
                _write_pdf(file, report)
        else:
            with path.open("x", encoding="utf-8-sig" if fmt == "CSV" else "utf-8", newline="") as file:
                created = True
                if fmt == "CSV":
                    _write_csv(file, report)
                else:
                    json.dump({key: value for key, value in report.items() if key != "mode_choices"},
                              file, ensure_ascii=False, indent=2, allow_nan=False)
    except Exception:
        if created:
            path.unlink(missing_ok=True)
        raise
    return path
