"""Format scan summaries for the GUI."""

from __future__ import annotations

from collections import Counter


def format_scan_summary(summary: dict, *, max_error_lines: int = 8) -> str:
    errs: list[str] = list(summary.get("errors") or [])
    warns: list[str] = list(summary.get("warnings") or [])
    no_face_count = sum(1 for w in warns if w.endswith(": no_faces"))

    elapsed = float(summary.get("elapsed_s") or 0)
    processed = summary.get("images_processed_this_run", "?")
    faces = summary.get("face_rows_written", "?")

    lines = [
        f"Pictures done this run: {processed}",
        f"Stored faces: {faces}",
        f"Elapsed: {_fmt_duration(elapsed)}",
        f"Warnings: {len(warns)}",
        f"Errors: {len(errs)}",
    ]

    # Provider info (Phase 1: GPU vs CPU reporting)
    provider = summary.get("active_provider")
    if provider:
        lines.append(f"Acceleration: {provider}")

    # ANN index status
    if summary.get("search_index_built"):
        lines.append("Search index: built ✓ (searches will be fast)")
    elif summary.get("search_index_built") is False:
        lines.append("Search index: not built (table too small, brute-force used)")

    workers = summary.get("workers")
    if workers and int(workers) > 1:
        lines.append(f"Workers used: {workers}")

    if no_face_count:
        lines.append(f"  • {no_face_count} photo(s) had no face detected (may be normal for distant shots).")

    if errs:
        lines.append("")
        lines.append("Sample errors (for support):")
        messages = [_error_message_only(line) for line in errs]
        counts = Counter(messages)
        shown = 0
        for msg, count in counts.most_common():
            suffix = f" (×{count})" if count > 1 else ""
            lines.append(f"  • {msg}{suffix}")
            shown += 1
            if shown >= max_error_lines:
                remaining = len(counts) - shown
                if remaining > 0:
                    lines.append(f"  • …and {remaining} more error type(s)")
                break

    return "\n".join(lines)


def _fmt_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.0f}s"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}h {mins}m"


def _error_message_only(line: str) -> str:
    if ": " in line:
        return line.split(": ", 1)[1]
    return line
