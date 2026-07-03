"""Plain-language error messages for non-technical users."""

from __future__ import annotations

from pathlib import Path


def friendly_scan_error(exc: BaseException) -> str:
    return _friendly_exception(
        exc,
        default="The scan stopped unexpectedly. Try closing other heavy apps and scan again.",
    )


def friendly_face_read_error(exc: BaseException) -> str:
    return _friendly_exception(
        exc,
        default="Could not read the registration photo. Check the file is a normal photo and try again.",
    )


def friendly_generic_error(exc: BaseException, *, default: str) -> str:
    return _friendly_exception(exc, default=default)


def friendly_model_download_error(exc: BaseException) -> str:
    return _friendly_exception(
        exc,
        default=(
            "FaceFlock could not download its AI face components.\n\n"
            "Check your internet connection, try again, and make sure your firewall "
            "allows the app to reach the internet. You only need to do this once."
        ),
    )


def _friendly_exception(exc: BaseException, *, default: str) -> str:
    raw = str(exc).strip()
    low = raw.lower()

    if any(k in low for k in ("connection", "network", "timed out", "timeout", "urlopen", "getaddrinfo")):
        return (
            "Could not reach the download server.\n\n"
            "Check your internet connection and try again. You only need to download "
            "these components once."
        )

    if "no space" in low or "disk full" in low or "errno 28" in low:
        return (
            "Not enough disk space to save the AI components.\n\n"
            "Free some space on your main drive and try again."
        )

    if "no such file" in low or "cannot find" in low or "errno 2" in low:
        return "A file or folder could not be found. Check your folder choices on the setup tab."

    if "permission" in low or "errno 13" in low:
        return "Permission denied. Try a folder you own, or run the app as a normal user with access to the photos."

    if "cuda" in low or "gpu" in low:
        return "A graphics driver message appeared. This app uses the CPU only—you can ignore GPU errors unless the app refuses to start."

    if not raw:
        return default

    # Keep short technical hints for support, but lead with human text
    if len(raw) > 180:
        raw = raw[:177] + "…"
    return f"{default}\n\nDetails (for support): {raw}"


def registration_not_found_message(member_id: str, path: Path) -> str:
    return (
        f"No registration photo found for member ID {member_id!r}.\n\n"
        f"Expected a photo in your registration folder with a matching file name "
        f'(for example "{member_id}.png" or "{member_id}.jpg").\n\n'
        f"Looked for: {path}"
    )


def no_search_index_message() -> str:
    return (
        "No search catalogue was found yet.\n\n"
        'Run a scan from the "Scan pictures" tab first, then search again.'
    )


def no_matches_message() -> str:
    return (
        "No matching photos passed your minimum match level.\n\n"
        "Try lowering the minimum match slightly, run a fresh scan, or check that "
        "the registration photo is clear and well lit."
    )
