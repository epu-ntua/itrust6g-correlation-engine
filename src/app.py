from fastapi import FastAPI, BackgroundTasks, Request
import subprocess
import os
import sys
import json
import re
import threading
from datetime import datetime
from pathlib import Path

app = FastAPI()


BASE_DIR = Path(__file__).resolve().parent
PAYLOAD_DIR = BASE_DIR / "webhook_payloads"
PAYLOAD_DIR.mkdir(exist_ok=True)

PYTHON = sys.executable

ONLINE_STEPS = [
    "fetch_alert.py",
    "infer.py",
    "push_rabbit.py",
]

OFFLINE_STEPS = [
    "global_semantics.py",
    "enrich_nvd.py",
    "global_data_builder_new.py",
    "data_builder.py",
    "train_semantic.py",
    "export_inference_cache.py",
]

PIPELINE_LOCK = threading.Lock()


def extract_report_id(payload: dict) -> str | None:
    candidates = [
        payload.get("data", {}).get("id"),
        payload.get("data", {}).get("entity_id"),
        payload.get("report_id"),
    ]

    for cid in candidates:
        if isinstance(cid, str) and cid.startswith("report--"):
            return cid

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from walk(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v)
        elif isinstance(obj, str):
            yield obj

    for text in walk(payload):
        match = re.search(r"(report--[a-f0-9\-]{36})", text)
        if match:
            return match.group(1)

    return None

def extract_playbook_name(payload: dict) -> str | None:

    candidates = [
        payload.get("playbook"),
        payload.get("playbook_name"),
        payload.get("data", {}).get("playbook"),
        payload.get("data", {}).get("playbook_name"),
    ]

    for c in candidates:
        if isinstance(c, str) and c.strip():
            return c

    def walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from walk(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v)
        elif isinstance(obj, str):
            yield obj

    for text in walk(payload):
        if "playbook" in text.lower():
            return text

    return None


def save_payload(payload: dict, report_id: str | None):
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    rid = report_id or "no-report-id"
    path = PAYLOAD_DIR / f"{ts}_{rid}.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"💾 Payload saved → {path}", flush=True)


def run_steps(steps: list[str], env: dict | None = None):
    for step in steps:
        print(f"▶ Running {step}", flush=True)
        subprocess.run(
            [PYTHON, step],
            cwd=BASE_DIR,
            env=env or os.environ.copy(),
            check=True
        )


def run_online_pipeline(report_id: str, playbook_name: str | None):
    env = os.environ.copy()
    env["REPORT_ID"] = report_id
    env.setdefault("INFERENCE_FORCE_ENABLE", "1")
    if playbook_name:
        env["PLAYBOOK_NAME"] = playbook_name

    with PIPELINE_LOCK:
        print(f"🚀 Starting ONLINE pipeline for {report_id}", flush=True)
        run_steps(ONLINE_STEPS, env)
    print(playbook_name)
    print(f"✅ ONLINE pipeline completed for {report_id}", flush=True)


def run_offline_pipeline():
    print("🏗️ Starting OFFLINE pipeline (graph build + training)", flush=True)
    run_steps(OFFLINE_STEPS)
    print("✅ OFFLINE pipeline completed, model exported", flush=True)


def run_offline_pipeline_locked():
    try:
        run_offline_pipeline()
    finally:
        PIPELINE_LOCK.release()


@app.get("/")
def health():
    return {"status": "ok", "service": "GNN webhook listener"}


@app.post("/webhook")
async def webhook(request: Request, bg: BackgroundTasks):
    payload = await request.json()
    print("📩 Webhook received", flush=True)

    report_id = extract_report_id(payload)
    playbook_name = extract_playbook_name(payload)

    save_payload(payload, report_id)

    if not report_id:
        print("⚠️ No report ID found — ignoring", flush=True)
        return {"status": "ignored", "reason": "no report_id"}

    print(f"🎯 Extracted REPORT_ID={report_id}", flush=True)

    bg.add_task(run_online_pipeline, report_id, playbook_name)

    return {
        "status": "accepted",
        "report_id": report_id
    }


@app.post("/train")
def train(bg: BackgroundTasks):
    if not PIPELINE_LOCK.acquire(blocking=False):
        return {"status": "busy", "reason": "a pipeline is already running"}
    bg.add_task(run_offline_pipeline_locked)
    return {"status": "accepted", "pipeline": "offline"}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        run_offline_pipeline()
    else:
        print("Usage: python app.py train")
        sys.exit(1)
