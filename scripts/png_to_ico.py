#!/usr/bin/env python3
"""Build a multi-size Windows .ico from the in-app church logo PNG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PNG = _REPO_ROOT / "faceflock" / "gui" / "assets" / "app_logo.png"
DEFAULT_ICO = _REPO_ROOT / "packaging" / "FaceFlock.ico"
ICO_SIZES = (256, 48, 32, 16)


def png_to_ico(png_path: Path, ico_path: Path, sizes: tuple[int, ...] = ICO_SIZES) -> None:
    if not png_path.is_file():
        raise FileNotFoundError(
            f"Logo not found: {png_path}\n"
            "Add app_logo.png under faceflock/gui/assets/ before building."
        )
    with Image.open(png_path) as im:
        im = im.convert("RGBA")
        icons = [im.resize((s, s), Image.Resampling.LANCZOS) for s in sizes]
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    icons[0].save(
        ico_path,
        format="ICO",
        sizes=[(s, s) for s in sizes],
        append_images=icons[1:],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert app_logo.png to FaceFlock.ico")
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--ico", type=Path, default=DEFAULT_ICO)
    args = parser.parse_args(argv)
    try:
        png_to_ico(args.png, args.ico)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Wrote {args.ico}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
