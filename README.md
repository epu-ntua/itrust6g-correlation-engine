
# Correlation Engine

A heterogeneous graph neural network (GNN) correlation engine for Cyber Threat Intelligence, built to work with [OpenCTI](https://github.com/OpenCTI-Platform/opencti).

The engine receives OpenCTI webhooks, fetches the report's context over GraphQL, predicts links between the report's entities and the knowledge base with a pre-trained GNN, and publishes an enriched STIX 2.1 bundle to RabbitMQ.


## Pipeline

**Online** (runs on every webhook, triggered by `app.py`):

```
fetch_alert.py  →  infer.py  →  push_rabbit.py
```

| Step | Output |
|------|--------|
| `fetch_alert.py` | `data/final_graph.json`: the report as a STIX bundle |
| `infer.py` | `data/enriched_bundle.json`: the bundle plus predicted relationships |
| `push_rabbit.py` | The enriched bundle, published to RabbitMQ |

Inference is fail-open. If it cannot run, `enriched_bundle.json` is still written as a copy of the input with `"x_gnn_inference_status": "failed"`.

**Offline** (run once, or whenever the knowledge base is refreshed). Train with one command:

```bash
python src/app.py train                   # from the command line
curl -X POST http://localhost:8000/train  # or through the running service
```

While training runs, incoming webhooks are queued until the new model has been exported. The individual steps, run from `src/`, are:

```bash
python global_semantics.py           # extract the OpenCTI knowledge base and external feeds -> data/v3
python enrich_nvd.py                 # add NVD vendor/product/CWE metadata
python global_data_builder_new.py    # build the graph, with event times
python data_builder.py               # build node features (CTI-BERT)
python train_semantic.py             # train, evaluate, calibrate and gate relations
python export_inference_cache.py     # export the deployment cache -> data/inference_cache/full
python export_inference_cache.py --snapshot train && python evaluate_incidents.py   # optional: incident-level evaluation
```

The online pipeline needs a trained model in `src/data/inference_cache/full` before it can make predictions. `evaluate_incidents.py` is optional and isn't part of `train`.

## Configuration

Copy `.env.example` to `.env` and fill in the values. Credentials are read only from environment variables; there are no defaults.

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENCTI_API_URL` | Yes | OpenCTI GraphQL endpoint, e.g. `http://localhost:8080/graphql` |
| `OPENCTI_API_TOKEN` | Yes | API token of an OpenCTI user with read access |
| `RABBITMQ_HOST` / `RABBITMQ_PORT` | No | Broker address (default `localhost:5672`) |
| `RABBITMQ_USER` / `RABBITMQ_PASS` | Yes | Broker credentials |
| `RABBITMQ_QUEUE` | No | Destination queue (default `gnn_file_ingest`) |
| `NVD_API_KEY`, `THREATFOX_API_KEY`, `OTX_API_KEY` | No | Optional keys for external feeds used offline |
| `INFERENCE_MODE` | No | `high_precision` (default) or `exploratory` |

## Running

Locally (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd src && uvicorn app:app --host 0.0.0.0 --port 8000
```

With Docker Compose (starts the engine and a RabbitMQ broker):

```bash
docker compose up --build
```

A Kubernetes manifest is provided in `K8s/`. It expects a secret named `correlation-engine-secrets` with the keys `opencti-token`, `rabbitmq-user` and `rabbitmq-pass`.

## Usage

Point an OpenCTI webhook or playbook notifier at `POST /webhook`. Any payload that contains a `report--<uuid>` identifier is accepted.

```bash
curl http://localhost:8000/

curl -X POST http://localhost:8000/webhook \
  -H "Content-Type: application/json" \
  -d '{"report_id":"report--12345678-1234-1234-1234-123456789abc"}'
```


## License

Copyright (C) 2024–2026 National Technical University of Athens (NTUA)

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program (see [LICENSE](LICENSE)). If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

SPDX-License-Identifier: GPL-3.0-or-later

