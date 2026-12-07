"""Lightweight local HTTP server for the flip2pdf HITL review workbench."""

from __future__ import annotations

import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from flip2pdf.services.review_service import ReviewWorkspaceService

_UI_HTML_PATH = Path(__file__).resolve().with_name("review_ui.html")


def create_review_server(
    service: ReviewWorkspaceService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by ReviewWorkspaceService."""
    ui_bytes = _UI_HTML_PATH.read_bytes()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(
            self,
            payload: dict[str, Any],
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(ui_bytes, "text/html; charset=utf-8")
                    return
                if parsed.path == "/api/tree":
                    self._send_json(service.build_file_tree())
                    return
                if parsed.path == "/api/doc":
                    rel = (qs.get("path") or [""])[0]
                    self._send_json(service.get_document_info(rel))
                    return
                if parsed.path == "/api/page":
                    rel = (qs.get("path") or [""])[0]
                    page_num = int((qs.get("page") or ["1"])[0])
                    include_chars = (qs.get("chars") or ["0"])[0] in ("1", "true", "yes")
                    source = (qs.get("source") or ["primary"])[0]
                    self._send_json(
                        service.get_page_overlay(
                            rel,
                            page_num,
                            include_chars=include_chars,
                            source=source,
                        )
                    )
                    return
                if parsed.path == "/api/render":
                    rel = (qs.get("path") or [""])[0]
                    page_num = int((qs.get("page") or ["1"])[0])
                    dpi = int((qs.get("dpi") or ["144"])[0])
                    source = (qs.get("source") or ["primary"])[0]
                    png = service.render_page_png(rel, page_num, dpi=dpi, source=source)
                    self._send_bytes(png, "image/png")
                    return
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, IndexError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in ("/api/review", "/api/word-edit"):
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(max(0, length))
                data = json.loads(body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object.")
                if parsed.path == "/api/word-edit":
                    res = service.save_word_edit(
                        str(data.get("path", "")),
                        int(data.get("page", 1)),
                        str(data.get("word_id", "")),
                        original_text=str(data.get("original", "")),
                        corrected_text=str(data.get("corrected", "")),
                    )
                    self._send_json(res)
                    return
                res = service.save_review(
                    str(data.get("path", "")),
                    str(data.get("status", "pending")),
                    notes=str(data.get("notes", "")),
                    page_flags=(
                        dict(data["page_flags"])
                        if isinstance(data.get("page_flags"), dict)
                        else None
                    ),
                )
                self._send_json(res)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return ThreadingHTTPServer((host, port), _Handler)


def run_review_server(
    root_path: Path,
    *,
    compare_dir: Path | None = None,
    state_path: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    """Start the local HITL review server and block until interrupted."""
    service = ReviewWorkspaceService(
        root_path,
        compare_dir=compare_dir,
        state_path=state_path,
    )
    server = create_review_server(service, host=host, port=port)
    actual_port = int(server.server_address[1])
    url = f"http://{host}:{actual_port}/"
    print(f"[flip2pdf review] Serving {service.root_dir} at {url}", file=sys.stderr, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
