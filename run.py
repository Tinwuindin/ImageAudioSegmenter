"""Entry point to launch AutoImageAudio local web interface."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoImageAudio — Diarización local GPU + XML para Adobe Premiere Pro")
    parser.add_argument("--host", default="127.0.0.1", help="Host de escucha (por defecto 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP (por defecto 8000)")
    parser.add_argument("--no-browser", action="store_true", help="No abrir automáticamente el navegador")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"Iniciando AutoImageAudio en {url} ...")
    if not args.no_browser:
        threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()

    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
