#!/usr/bin/env python3
import os
import sys
import json
import time
import uuid
import requests
from datetime import datetime


OPENCTI_API_URL = os.getenv("OPENCTI_API_URL", "http://localhost:8080/graphql")
OPENCTI_API_TOKEN = os.getenv("OPENCTI_API_TOKEN")

if not OPENCTI_API_TOKEN:
    print("❌ OPENCTI_API_TOKEN missing")
    sys.exit(1)

HEADERS = {
    "Authorization": f"Bearer {OPENCTI_API_TOKEN}",
    "Content-Type": "application/json",
}

REPORT_ID = os.getenv("REPORT_ID") or (sys.argv[1] if len(sys.argv) > 1 else None)
if not REPORT_ID:
    print("❌ REPORT_ID not provided")
    sys.exit(1)

if not REPORT_ID.startswith("report--"):
    REPORT_ID = f"report--{REPORT_ID}"

print(f"📡 Fetching report: {REPORT_ID}")


def normalize_node(raw):
    if not raw or "__typename" not in raw:
        return None

    if raw["__typename"] == "ObservedData":
        return {
            "opencti_id": raw.get("id"),
            "standard_id": raw.get("standard_id"),
            "entity_type": "ObservedData",
            "value": None,
        }

    value = raw.get("value") or raw.get("observable_value") or raw.get("name")
    if not value:
        return None

    return {
        "opencti_id": raw.get("id"),
        "standard_id": raw.get("standard_id"),
        "entity_type": raw["__typename"],
        "value": value,
    }


def expand_context(opencti_id):
    QUERY = """
query ExpandContext($id: String!) {
  stixCoreObject(id: $id) {
    stixCoreRelationships(first: 500) {
      edges {
        node {
          relationship_type
          from { ... on BasicObject { id } }
          to   { ... on BasicObject { id } }
        }
      }
    }
  }
}
"""
    r = requests.post(
        OPENCTI_API_URL,
        json={"query": QUERY, "variables": {"id": opencti_id}},
        headers=HEADERS,
    )
    return r.json().get("data", {})


REPORT_QUERY = """
query GetReport($id: String!) {
  report(id: $id) {
    id
    name
    objects(first:500) {
      edges {
        node {
          __typename
          ... on Indicator { id standard_id name }
          ... on Vulnerability { id standard_id name }
          ... on Malware { id standard_id name }
          ... on AttackPattern { id standard_id name }
          ... on DomainName { id standard_id value }
          ... on IPv4Addr { id standard_id value }
          ... on ObservedData { id standard_id }
          ... on CourseOfAction { id standard_id name }
          ... on Report { id standard_id name }
        }
      }
    }
  }
}
"""

report = None
for _ in range(10):
    r = requests.post(
        OPENCTI_API_URL,
        json={"query": REPORT_QUERY, "variables": {"id": REPORT_ID}},
        headers=HEADERS,
    )
    report = r.json().get("data", {}).get("report")
    if report:
        break
    time.sleep(1)

if not report:
    print("❌ Report not found")
    sys.exit(1)


nodes = []
opencti_id_map = {}

for e in report["objects"]["edges"]:
    n = normalize_node(e["node"])
    if not n or not n["standard_id"] or not n["opencti_id"]:
        continue
    nodes.append(n)
    opencti_id_map[n["opencti_id"]] = n["standard_id"]

print(f"✅ Graph nodes: {len(nodes)}")


relationships = []
seen_rels = set()

for n in nodes:
    ctx = expand_context(n["opencti_id"])
    rels = (
        ctx
        .get("stixCoreObject", {})
        .get("stixCoreRelationships", {})
        .get("edges", [])
    )
    for edge in rels:
        rel = edge["node"]

        src_id = opencti_id_map.get(rel["from"]["id"])
        dst_id = opencti_id_map.get(rel["to"]["id"])

        if not src_id or not dst_id:
            continue

        key = (src_id, rel["relationship_type"], dst_id)
        if key in seen_rels:
            continue
        seen_rels.add(key)

        relationships.append({
            "type": "relationship",
            "id": f"relationship--{uuid.uuid4()}",
            "relationship_type": rel["relationship_type"],
            "source_ref": src_id,
            "target_ref": dst_id,
            "spec_version": "2.1",
        })

print(f"🔗 Extracted relationships: {len(relationships)}")


stix_objects = []
now = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

report_object_refs = [n["standard_id"] for n in nodes]

stix_objects.append({
    "type": "report",
    "id": REPORT_ID,
    "name": report["name"],
    "published": now,
    "object_refs": report_object_refs,
    "spec_version": "2.1",
})

for n in nodes:
    if n["entity_type"] == "ObservedData":
        stix_objects.append({
            "type": "observed-data",
            "id": n["standard_id"],
            "first_observed": now,
            "last_observed": now,
            "number_observed": 1,
            "spec_version": "2.1",
        })
    else:
        stix_objects.append({
            "type": n["entity_type"].replace("_", "-").lower(),
            "id": n["standard_id"],
            "name": n["value"],
            "spec_version": "2.1",
        })

stix_objects.extend(relationships)

bundle = {
    "type": "bundle",
    "spec_version": "2.1",
    "id": f"bundle--{uuid.uuid4()}",
    "objects": stix_objects,
}

os.makedirs("data", exist_ok=True)
with open("data/final_graph.json", "w") as f:
    json.dump(bundle, f, indent=2)

print("✅ final_graph.json written successfully")
