"""Open a local review gallery for a selected numbered gameplay video."""

from __future__ import annotations

import argparse
import ctypes
import re
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

from vantasight.input import VideoReader
from vantasight.input.sampling import frame_step_for_sample_rate


def _open_gallery_window(url: str, project_root: Path) -> bool:
    """Request a separate Windows browser window, then fall back to the default handler."""
    if sys.platform == "win32":
        candidates = [shutil.which("msedge.exe"), shutil.which("chrome.exe")]
        candidates.extend((
            Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
            Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
            Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        ))
        for candidate in candidates:
            if candidate is None:
                continue
            executable = Path(candidate)
            if not executable.is_file():
                continue
            try:
                launch_result = ctypes.windll.shell32.ShellExecuteW(
                    None,
                    "open",
                    str(executable),
                    f'--new-window "{url}"',
                    str(project_root),
                    1,
                )
                if launch_result > 32:
                    return True
            except (AttributeError, OSError):
                continue
    return webbrowser.open(url, new=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the local review gallery for a numbered video.")
    parser.add_argument(
        "--video",
        type=Path,
        help="open this numbered video directly instead of showing the video picker",
    )
    parser.add_argument(
        "--prefill-jsonl",
        type=Path,
        help="optional unverified draft labels to show as suggestions for manual review",
    )
    args = parser.parse_args()

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        print(f"Could not load the Windows file dialog: {exc}", file=sys.stderr)
        return 2

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    project_root = Path(__file__).resolve().parents[1]
    videos_dir = project_root / "data" / "input" / "videos"
    if args.video is None:
        video_name = filedialog.askopenfilename(
            parent=root,
            title="Select a numbered VantaSight source video",
            initialdir=videos_dir,
            filetypes=[("Numbered MP4 videos", "vd-*.mp4")],
        )
        if not video_name:
            root.destroy()
            return 0
        video = Path(video_name).resolve()
    else:
        video = (project_root / args.video).resolve() if not args.video.is_absolute() else args.video.resolve()

    if video.parent != videos_dir.resolve() or re.fullmatch(r"vd-[1-9][0-9]*\.mp4", video.name) is None:
        messagebox.showerror(
            "VantaSight video name is invalid",
            "Choose an MP4 named vd-N.mp4 from data/input/videos.",
            parent=root,
        )
        root.destroy()
        return 2
    if not video.is_file():
        messagebox.showerror(
            "VantaSight video is missing",
            f"The selected source video was not found:\n{video}",
            parent=root,
        )
        root.destroy()
        return 2

    stem = video.stem
    report = project_root / "reports" / f"{stem}_dashboard_tracks_dense.json"
    shortlist = project_root / "reports" / f"{stem}_manual_review_shortlist.csv"
    shortlist_tool = project_root / "tools" / "create_review_shortlist.py"
    exporter = project_root / "tools" / "export_review_gallery.py"
    python = Path(sys.executable)

    if not shortlist.is_file():
        if not report.is_file():
            try:
                with VideoReader(video) as reader:
                    if reader.info is None:
                        raise ValueError("Could not read video metadata")
                    frame_step = frame_step_for_sample_rate(reader.info.fps)
            except (OSError, ValueError) as exc:
                messagebox.showerror("VantaSight video metadata failed", str(exc), parent=root)
                root.destroy()
                return 2
            command = (
                f'.venv\\Scripts\\python.exe tools\\track_video.py '
                f'"data\\input\\videos\\{video.name}" --frame-step {frame_step} '
                f'--preserve-source-resolution --output '
                f'"reports\\{stem}_dashboard_tracks_dense.csv" --json-output '
                f'"reports\\{stem}_dashboard_tracks_dense.json"'
            )
            messagebox.showerror(
                "VantaSight tracking report is missing",
                f"Generate the offline tracking report first:\n\n{command}",
                parent=root,
            )
            root.destroy()
            return 2
        result = subprocess.run(
            [str(python), str(shortlist_tool), str(report), "--output", str(shortlist)],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            details = result.stderr.strip() or result.stdout.strip() or "Could not create the shortlist."
            messagebox.showerror("VantaSight shortlist failed", details, parent=root)
            root.destroy()
            return result.returncode

    output_dir = project_root / "data" / "previews" / f"{stem}_review_gallery"
    export_command = [
        str(python),
        str(exporter),
        str(video),
        "--shortlist-csv",
        str(shortlist),
        "--output-dir",
        str(output_dir),
    ]
    if args.prefill_jsonl is not None:
        prefill_path = args.prefill_jsonl.expanduser()
        if not prefill_path.is_absolute():
            prefill_path = project_root / prefill_path
        export_command.extend(["--prefill-jsonl", str(prefill_path.resolve())])
    result = subprocess.run(
        export_command,
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or "Could not export the review gallery."
        messagebox.showerror("VantaSight gallery export failed", details, parent=root)
        root.destroy()
        return result.returncode

    gallery = output_dir / "index.html"
    gallery_url = gallery.resolve().as_uri()
    opened = _open_gallery_window(gallery_url, project_root)
    if not opened:
        messagebox.showerror(
            "VantaSight gallery exported",
            f"The browser could not be opened automatically. Open this local file:\n{gallery}",
            parent=root,
        )
        root.destroy()
        return 2

    root.title("VantaSight Review Gallery")
    root.geometry("640x220")
    root.resizable(False, False)
    root.deiconify()
    root.lift()
    root.attributes("-topmost", True)
    root.after(1500, lambda: root.attributes("-topmost", False))

    content = ttk.Frame(root, padding=18)
    content.pack(fill="both", expand=True)
    ttk.Label(
        content,
        text=f"Review gallery prepared for {video.name}",
        font=("Segoe UI", 13, "bold"),
    ).pack(anchor="w")
    ttk.Label(
        content,
        text=(
            "A separate browser window was requested. If you cannot see it, use Open gallery. "
            "The page reviews recorded footage locally and does not create labels for you."
        ),
        wraplength=600,
        justify="left",
    ).pack(anchor="w", pady=(8, 12))

    path_entry = ttk.Entry(content)
    path_entry.insert(0, str(gallery.resolve()))
    path_entry.configure(state="readonly")
    path_entry.pack(fill="x")

    status = tk.StringVar(value="Browser launch request succeeded; visual confirmation is still needed.")
    ttk.Label(content, textvariable=status, wraplength=600).pack(anchor="w", pady=(8, 0))

    buttons = ttk.Frame(content)
    buttons.pack(anchor="e", pady=(10, 0))

    def open_gallery_again() -> None:
        if _open_gallery_window(gallery_url, project_root):
            status.set("Browser launch requested again. Review and save each frame yourself.")
        else:
            status.set("Could not open the browser. Copy the local gallery path above and open it manually.")

    def copy_gallery_path() -> None:
        root.clipboard_clear()
        root.clipboard_append(str(gallery.resolve()))
        status.set("Local gallery path copied to the clipboard.")

    ttk.Button(buttons, text="Copy local path", command=copy_gallery_path).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Open gallery", command=open_gallery_again).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Close", command=root.destroy).pack(side="left")
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
