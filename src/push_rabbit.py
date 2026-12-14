import base64
import json
import os
import sys
from datetime import datetime, timezone

import pika

RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "localhost")
RABBITMQ_PORT = int(os.getenv("RABBITMQ_PORT", "5672"))
RABBITMQ_USER = os.getenv("RABBITMQ_USER")
RABBITMQ_PASS = os.getenv("RABBITMQ_PASS")
RABBITMQ_QUEUE = os.getenv("RABBITMQ_QUEUE", "gnn_file_ingest")

JSON_FILE = "data/enriched_bundle.json"

if not RABBITMQ_USER or not RABBITMQ_PASS:
    print("❌ RABBITMQ_USER and RABBITMQ_PASS must be set")
    sys.exit(1)

with open(JSON_FILE, "rb") as f:
    encoded_data = base64.b64encode(f.read()).decode()

message = {
    "internal": False,
    "connector": "external-python-publisher",
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "file_name": JSON_FILE,
    "mime_type": "application/json",
    "data": encoded_data,
}

credentials = pika.PlainCredentials(RABBITMQ_USER, RABBITMQ_PASS)

connection = pika.BlockingConnection(
    pika.ConnectionParameters(
        host=RABBITMQ_HOST,
        port=RABBITMQ_PORT,
        credentials=credentials,
        heartbeat=600,
        blocked_connection_timeout=300,
    )
)

channel = connection.channel()
channel.confirm_delivery()

channel.basic_publish(
    exchange="",
    routing_key=RABBITMQ_QUEUE,
    body=json.dumps(message),
)

connection.close()
print(f"✅ Message published to queue '{RABBITMQ_QUEUE}'")
