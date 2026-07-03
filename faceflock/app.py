"""Minimal CLI for indexing and member search (GUI lands in Phase 4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from faceflock.database_manager import DatabaseManager
from faceflock.face_engine import FaceEngine
from faceflock.file_ops import CollisionPolicy
from faceflock.indexer import index_events
from faceflock.member_store import MemberPhotoError, MemberStore
from faceflock.model_bootstrap import ensure_models, models_present
from faceflock.runtime_config import resolved_config
from faceflock.settings import CONFIG, AppConfig


def _cmd_index(cfg: AppConfig, args: argparse.Namespace) -> int:
    if not models_present(cfg.model_root):
        print("Downloading AI face models (one-time)…", file=sys.stderr)
    try:
        ensure_models(cfg.model_root)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to download AI models: {exc}", file=sys.stderr)
        return 2
    summary = index_events(cfg, force_rescan=bool(args.force), progress=not args.quiet)
    print(
        f"Indexed {summary['images_processed_this_run']} images "
        f"({summary['face_rows_written']} face rows) in {summary['elapsed_s']:.1f}s "
        f"using {summary['workers']} worker(s)."
    )
    if summary["warnings"]:
        print(f"Warnings ({len(summary['warnings'])}):", file=sys.stderr)
        for w in summary["warnings"][:25]:
            print(f"  - {w}", file=sys.stderr)
        if len(summary["warnings"]) > 25:
            print("  …", file=sys.stderr)
    if summary["errors"]:
        print(f"Errors ({len(summary['errors'])}):", file=sys.stderr)
        for e in summary["errors"][:25]:
            print(f"  - {e}", file=sys.stderr)
        if len(summary["errors"]) > 25:
            print("  …", file=sys.stderr)
    return 0 if not summary["errors"] else 1


def _cmd_search(cfg: AppConfig, args: argparse.Namespace) -> int:
    if not models_present(cfg.model_root):
        print("Downloading AI face models (one-time)…", file=sys.stderr)
    try:
        ensure_models(cfg.model_root)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to download AI models: {exc}", file=sys.stderr)
        return 2
    engine = FaceEngine(cfg.model_root)
    store = MemberStore(engine, cfg)
    db = DatabaseManager(cfg)
    try:
        query = store.embedding_for_member(args.member_id)
    except MemberPhotoError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI surface
        print(f"Failed to read registration face: {exc}", file=sys.stderr)
        return 2

    hits = db.search_cosine(query, top_k=int(args.top_k), min_similarity=float(args.min_similarity))
    if not hits:
        print(
            "No matches above the similarity threshold. "
            "Try lowering --min-similarity or re-index with better-lit photos.",
            file=sys.stderr,
        )
        return 3

    print(f"Top matches for member {args.member_id!r}:")
    for rank, hit in enumerate(hits, start=1):
        print(
            f"{rank:>3}. score={hit.similarity:.3f}  det={hit.det_score:.2f}  "
            f"face#{hit.face_index}  {hit.image_path}"
        )

    copy_to = str(getattr(args, "copy_to", "") or "").strip()
    if copy_to:
        from faceflock.file_ops import copy_file_to_dir

        policy = CollisionPolicy(args.copy_collision)
        dest = Path(copy_to).expanduser()
        n_copied = 0
        for hit in hits:
            src = Path(hit.image_path)
            if not src.is_file():
                continue
            res = copy_file_to_dir(src, dest, policy)
            if res.status != "skipped_exists":
                n_copied += 1
        print(f"Copied {n_copied} file(s) to {dest}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="church-vision", description="Offline church event face search")
    sub = parser.add_subparsers(dest="command", required=False)

    p_gui = sub.add_parser("gui", help="Launch the graphical app (pastor-friendly)")
    p_gui.set_defaults(command="gui")

    p_index = sub.add_parser("index", help="Scan Events directory into LanceDB")
    p_index.add_argument("--force", action="store_true", help="Ignore manifest and re-run every file")
    p_index.add_argument("--quiet", action="store_true", help="Disable tqdm progress bar")

    p_search = sub.add_parser("search", help="Search indexed events for a registered member ID")
    p_search.add_argument(
        "--member-id",
        required=True,
        help="Matches Registration/<id>.<ext> (png, jpg, heic, …)",
    )
    p_search.add_argument("--top-k", type=int, default=25)
    p_search.add_argument(
        "--min-similarity",
        type=float,
        default=CONFIG.similarity_threshold,
        help="Cosine similarity threshold in [0,1]",
    )
    p_search.add_argument(
        "--copy-to",
        default="",
        help="Copy matched event photos into this folder",
    )
    p_search.add_argument(
        "--copy-collision",
        choices=[p.value for p in CollisionPolicy],
        default="rename",
        help="What to do when a destination file already exists",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()

    cli_argv = argv if argv is not None else sys.argv[1:]
    if not cli_argv:

        from faceflock.gui.launch import run_gui

        return run_gui()


    args = parser.parse_args(cli_argv)
    cfg: AppConfig = resolved_config()



    cmd = getattr(args, "command", None)

    if cmd in (None, "gui"):


        from faceflock.gui.launch import run_gui

        return run_gui()


    if cmd == "index":
        return _cmd_index(cfg, args)
    if cmd == "search":
        return _cmd_search(cfg, args)
    parser.error("Unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
