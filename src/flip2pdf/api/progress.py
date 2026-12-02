"""Terminal and non-TTY stderr progress reporter for batch-run."""

from __future__ import annotations

import sys
import time
from pathlib import PurePosixPath
from typing import Any, TextIO

from tqdm import tqdm

from flip2pdf.domain.batch import BatchProgressEvent


def _format_eta(seconds: float) -> str:
    """Format remaining seconds concisely for non-TTY log lines."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _short_label(relative_path: str, max_len: int = 28) -> str:
    """Shorten a batch relative path to its tail filename for tqdm descriptions."""
    name = PurePosixPath(relative_path).name if relative_path else ""
    if len(name) <= max_len:
        return name
    return f"...{name[-(max_len - 3) :]}"


class BatchProgressReporter:
    """Render BatchProgressEvent updates strictly to stderr (TTY tqdm or non-TTY lines)."""

    def __init__(
        self,
        stream: TextIO | None = None,
        enabled: bool = True,
        force_tty: bool | None = None,
    ) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stderr
        self._enabled = enabled
        self._is_tty = (
            force_tty
            if force_tty is not None
            else bool(getattr(self._stream, "isatty", lambda: False)())
        )
        self._bar: Any = None
        self._start_mono: float = 0.0

    def __call__(self, event: BatchProgressEvent) -> None:
        """Handle a single BatchProgressEvent emitted by BatchWorkerService."""
        if not self._enabled:
            return

        if event.stage == "start":
            self._start_mono = time.monotonic()
            if self._is_tty and event.total > 0:
                self._bar = tqdm(
                    total=event.total,
                    file=self._stream,
                    dynamic_ncols=True,
                    mininterval=0.5,
                    unit="pdf",
                    desc="batch-run",
                )
            elif not self._is_tty:
                self._write_line(
                    f"[batch] start pending={event.total} skipped={event.skipped_count}"
                )
            return

        if event.stage == "item_start":
            if self._bar is not None and event.relative_path:
                self._bar.set_description(f"batch-run [{_short_label(event.relative_path)}]")
            return

        if event.stage == "item_done":
            if self._bar is not None:
                self._bar.update(1)
                self._bar.set_postfix_str(
                    f"ok={event.done_count} fail={event.failed_count} "
                    f"{event.avg_sec_per_page:.2f}s/p"
                )
            else:
                elapsed = max(0.001, time.monotonic() - self._start_mono)
                remaining = max(0, event.total - event.index)
                eta_s = (elapsed / max(1, event.index)) * remaining
                status_str = event.status.value if event.status is not None else "done"
                timing_str = (
                    f"{event.pages}p in {event.elapsed_seconds:.1f}s, "
                    f"{event.avg_sec_per_page:.2f}s/p"
                )
                self._write_line(
                    f"[batch {event.index}/{event.total}] {status_str} {event.relative_path} "
                    f"({timing_str}) eta={_format_eta(eta_s)} | "
                    f"ok={event.done_count} fail={event.failed_count}"
                )
            return

        if event.stage == "complete":
            self.close()
            if not self._is_tty:
                self._write_line(
                    f"[batch] complete ok={event.done_count} fail={event.failed_count} "
                    f"skip={event.skipped_count} total={event.total} "
                    f"elapsed={event.elapsed_seconds:.1f}s"
                )

    def _write_line(self, message: str) -> None:
        self._stream.write(f"{message}\n")
        self._stream.flush()

    def close(self) -> None:
        """Close any active tqdm progress bar safely."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def __enter__(self) -> BatchProgressReporter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
