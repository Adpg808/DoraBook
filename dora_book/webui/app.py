from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Generator

from flask import Flask, jsonify, render_template, request, send_from_directory

from dora_book.env import load_dotenv
from dora_book.webui.runner import HistoryManager, TaskStatus, get_runner

# Web UI may be launched from different working directories, so load the
# project-level .env explicitly instead of relying on the current cwd.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

_sse_clients: list[tuple[Lock, list[dict]]] = []
_history_manager = HistoryManager()


def _broadcast_event(data: dict) -> None:
    for lock, queue in _sse_clients:
        with lock:
            queue.append(data)


def _progress_callback(status: TaskStatus, result: dict | None) -> None:
    event = {"type": "status", "status": get_runner(_history_manager).get_status()}
    if result:
        event["result"] = result.as_dict() if hasattr(result, "as_dict") else result
    _broadcast_event(event)


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload() -> tuple[dict, int]:
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No selected file"}), 400

    if not file.filename.endswith(".csv"):
        return jsonify({"success": False, "error": "Please upload a CSV file"}), 400

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = Path(tmpdir) / "input.csv"
        file.save(str(file_path))
        result = get_runner(_history_manager).load_csv(str(file_path), file.filename)

    return jsonify(result), 200 if result["success"] else 400


@app.route("/api/start", methods=["POST"])
def start() -> tuple[dict, int]:
    data = request.get_json() or {}
    decision_style = data.get("decision_style", "balanced")
    concurrency = int(data.get("concurrency", 6))
    retrieval_concurrency = int(data.get("retrieval_concurrency", 0))
    judge_concurrency = int(data.get("judge_concurrency", 0))
    offline = bool(data.get("offline", False))
    force_refresh = bool(data.get("force_refresh", False))
    cache_dir = data.get("cache_dir", ".cache/dora_book")
    judge_mode = data.get("judge_mode", "hybrid")

    runner = get_runner(_history_manager)
    runner.add_progress_callback(_progress_callback)

    result = runner.start(
        decision_style=decision_style,
        concurrency=concurrency,
        retrieval_concurrency=retrieval_concurrency,
        judge_concurrency=judge_concurrency,
        offline=offline,
        force_refresh=force_refresh,
        cache_dir=cache_dir,
        judge_mode=judge_mode,
    )

    if result["success"]:
        _broadcast_event({"type": "status", "status": runner.get_status()})

    return jsonify(result), 200 if result["success"] else 400


@app.route("/api/status", methods=["GET"])
def status() -> tuple[dict, int]:
    return jsonify(get_runner(_history_manager).get_status()), 200


@app.route("/api/progress", methods=["GET"])
def progress() -> tuple[str, dict]:
    def generate() -> Generator[str, None, None]:
        lock = Lock()
        queue: list[dict] = []
        client = (lock, queue)
        _sse_clients.append(client)

        try:
            initial_status = get_runner(_history_manager).get_status()
            yield f"data: {__import__('json').dumps({'type': 'status', 'status': initial_status})}\n\n"

            while True:
                with lock:
                    if queue:
                        events = queue.copy()
                        queue.clear()
                    else:
                        events = []

                for event in events:
                    yield f"data: {__import__('json').dumps(event)}\n\n"

                if not events:
                    time.sleep(0.1)
        finally:
            if client in _sse_clients:
                _sse_clients.remove(client)

    return (
        app.response_class(generate(), mimetype="text/event-stream"),
        {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/results", methods=["GET"])
def results() -> tuple[dict, int]:
    decision = request.args.get("decision")
    return jsonify({"results": get_runner(_history_manager).get_results(decision)}), 200


@app.route("/api/results/<decision>", methods=["GET"])
def results_by_decision(decision: str) -> tuple[dict, int]:
    if decision not in ("accept", "reject", "review"):
        return jsonify({"success": False, "error": "Invalid decision"}), 400
    return jsonify({"results": get_runner(_history_manager).get_results(decision)}), 200


@app.route("/api/review", methods=["POST"])
def review() -> tuple[dict, int]:
    data = request.get_json() or {}
    record_id = data.get("record_id")
    manual_decision = data.get("manual_decision")

    if not record_id or manual_decision not in ("accept", "reject"):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "record_id and manual_decision (accept/reject) required",
                }
            ),
            400,
        )

    result = get_runner(_history_manager).update_review(record_id, manual_decision)

    if result["success"]:
        _broadcast_event({"type": "status", "status": get_runner(_history_manager).get_status()})
        _broadcast_event(
            {"type": "review_updated", "record_id": record_id, "result": result["result"]}
        )

    return jsonify(result), 200 if result["success"] else 400


@app.route("/api/rejudge", methods=["POST"])
def rejudge() -> tuple[dict, int]:
    data = request.get_json() or {}
    record_id = data.get("record_id")

    if not record_id:
        return jsonify({"success": False, "error": "record_id required"}), 400

    result = get_runner(_history_manager).rejudge(record_id)

    if result["success"]:
        _broadcast_event({"type": "status", "status": get_runner(_history_manager).get_status()})
        _broadcast_event(
            {"type": "result_updated", "record_id": record_id, "result": result["result"]}
        )

    return jsonify(result), 200 if result["success"] else 404


@app.route("/api/rejudge-batch", methods=["POST"])
def rejudge_batch() -> tuple[dict, int]:
    data = request.get_json() or {}
    scope = data.get("scope", "all")

    result = get_runner(_history_manager).rejudge_batch(scope)

    if result["success"]:
        _broadcast_event({"type": "status", "status": get_runner(_history_manager).get_status()})

    return jsonify(result), 200 if result["success"] else 400


@app.route("/api/recheck-batch", methods=["POST"])
def recheck_batch() -> tuple[dict, int]:
    data = request.get_json() or {}
    scope = data.get("scope", "all")

    result = get_runner(_history_manager).recheck_batch(scope)

    if result["success"]:
        _broadcast_event({"type": "status", "status": get_runner(_history_manager).get_status()})

    return jsonify(result), 200 if result["success"] else 400


@app.route("/api/export", methods=["POST"])
def export() -> tuple[dict, int]:
    data = request.get_json() or {}
    output_dir = data.get("output_dir")

    if not output_dir:
        output_dir = str(Path.cwd() / "webui_output")

    result = get_runner(_history_manager).export_results(output_dir)
    return jsonify(result), 200


@app.route("/api/history", methods=["GET"])
def history_list() -> tuple[dict, int]:
    limit = int(request.args.get("limit", 50))
    return jsonify({"history": get_runner(_history_manager).list_history(limit)}), 200


@app.route("/api/history/<record_id>", methods=["GET"])
def history_detail(record_id: str) -> tuple[dict, int]:
    record = get_runner(_history_manager).get_history(record_id)
    if record is None:
        return jsonify({"success": False, "error": "Record not found"}), 404
    return jsonify(record), 200


@app.route("/api/history/<record_id>", methods=["DELETE"])
def history_delete(record_id: str) -> tuple[dict, int]:
    result = get_runner(_history_manager).delete_history(record_id)
    return jsonify(result), 200


@app.route("/api/history/<record_id>/load", methods=["POST"])
def history_load(record_id: str) -> tuple[dict, int]:
    result = get_runner(_history_manager).load_history(record_id)
    if result["success"]:
        _broadcast_event({"type": "status", "status": get_runner(_history_manager).get_status()})
    return jsonify(result), 200 if result["success"] else 404


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Dora-Book Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host to listen on")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    print(f"Starting Dora-Book Web UI on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")
    # Initialize runner with history manager
    get_runner(_history_manager)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
