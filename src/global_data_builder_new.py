#!/usr/bin/env python3

import json
import os
import re
import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

import cti_time as T

from cti_schema import (

    LP_RELATIONS, MP_ONLY_RELATIONS, TYPE_NORM, flatten_scalars, is_private_ip,

    norm_type,

)


DATA_DIR = os.getenv("CE_DATA_DIR", "data")


V3_DIR       = os.getenv("V3_DIR", f"{DATA_DIR}/v3")

NODES_DIR    = f"{V3_DIR}/nodes"

RELS_PATH    = f"{V3_DIR}/relationships.json"

SIGHTINGS_PATH = f"{V3_DIR}/sightings.json"

REPORTS_PATH = f"{V3_DIR}/reports.json"


NVD_PATH     = f"{V3_DIR}/nvd_cve_meta.json"

CWE_NAMES_PATH = f"{V3_DIR}/cwe_names.json"

NODES_OUT    = f"{DATA_DIR}/graph_nodes.json"

EDGES_OUT    = f"{DATA_DIR}/graph_edges.json"

STATS_OUT    = f"{DATA_DIR}/graph_stats.json"

MANIFEST_OUT = f"{DATA_DIR}/graph_manifest.json"

REPORT_INDEX_OUT = f"{DATA_DIR}/report_index.json"
LP_SUPERVISION_OUT = f"{DATA_DIR}/lp_supervision_edges.json"
APPLICATION_PRIORS_OUT = f"{DATA_DIR}/application_priors.json"
RELATION_CATALOG_OUT = f"{DATA_DIR}/relation_catalog.json"
QUALITY_OUT = f"{DATA_DIR}/graph_quality_report.json"
ER_REVIEW_OUT = f"{DATA_DIR}/entity_resolution_review.json"
AUDIT_SAMPLE_OUT = f"{DATA_DIR}/graph_audit_sample.json"

def _parse_env_ts(value: str | None) -> float | None:
    if not value:
        return None
    value = str(value).strip()
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except Exception as exc:
        raise ValueError(f"Invalid GRAPH_CUTOFF_TS={value!r}") from exc

GRAPH_CUTOFF_TS = _parse_env_ts(os.getenv("GRAPH_CUTOFF_TS"))
POINT_IN_TIME_STRICT = os.getenv("POINT_IN_TIME_STRICT", "0") == "1"
MASK_DYNAMIC_AT_CUTOFF = os.getenv("MASK_DYNAMIC_AT_CUTOFF", "1") == "1"
MIN_LP_REL_SUPPORT = int(os.getenv("MIN_LP_REL_SUPPORT", "100"))
DEMOTE_LOW_SUPPORT_LP = os.getenv("DEMOTE_LOW_SUPPORT_LP", "1") == "1"
AUDIT_SAMPLE_PER_REL = int(os.getenv("AUDIT_SAMPLE_PER_REL", "25"))
STRICT_VALIDATE = os.getenv("STRICT_VALIDATE", "1") == "1"
LEGACY_NAME_DEDUP = os.getenv("LEGACY_NAME_DEDUP", "0") == "1"
INCLUDE_APPLICATION_PRIORS = os.getenv("INCLUDE_APPLICATION_PRIORS", "0") == "1"

_DYNAMIC_META_FIELDS = {
    "epss_score", "epss_percentile", "kev_listed", "exploit_available",
    "exploit_count", "active_exploitation",
}


TIER_ACTOR    = {"Threat-Actor", "Intrusion-Set", "Campaign"}

TIER_BEHAVIOR = {"Malware", "Tool", "Attack-Pattern", "Vulnerability",

                 "Infrastructure", "Software"}

TIER_EVIDENCE = {"Indicator", "IPv4Addr", "IPv6Addr", "DomainName", "Hostname",

                 "Url", "EmailAddr", "StixFile", "NetworkTraffic",

                 "AutonomousSystem", "X509Certificate", "MacAddr",

                 "CryptocurrencyWallet", "AlertSignature"}

def get_tier(t: str) -> str:

    if t in TIER_ACTOR:    return "actor"

    if t in TIER_BEHAVIOR: return "behavior"

    if t in TIER_EVIDENCE: return "evidence"

    return "structural"


KEEP_UNKNOWN_STRUCTURAL = os.getenv("KEEP_UNKNOWN_STRUCTURAL", "0") == "1"


INJECT_KILL_CHAIN_PHASE_NODES = os.getenv("INJECT_KILL_CHAIN_PHASE_NODES", "0") == "1"


LP_TRAIN_TRIPLETS: set[tuple] = set(LP_RELATIONS)

PRIOR_ONLY_TRIPLETS: set[tuple] = {
    ("AlertSignature", "indicates", "Attack-Pattern"),
}


MP_ONLY_TRIPLETS: set[tuple] = set(MP_ONLY_RELATIONS)

if INJECT_KILL_CHAIN_PHASE_NODES:

    MP_ONLY_TRIPLETS |= {

        ("Attack-Pattern", "has-phase", "KillChainPhase"),

        ("Malware",        "has-phase", "KillChainPhase"),

    }


DROP_TRIPLETS: set[tuple] = {

    ("Report", "references", "Malware"),

    ("Report", "references", "Attack-Pattern"),

    ("Report", "references", "Indicator"),

    ("Report", "references", "Vulnerability"),

    ("Report", "references", "Intrusion-Set"),

    ("Report", "references", "Campaign"),

    ("Report", "object-ref", "Malware"),

    ("Report", "object-ref", "Attack-Pattern"),

    ("Report", "object-ref", "Indicator"),

    ("Report", "object-ref", "Vulnerability"),

}

def edge_role(src_type: str, rel_type: str, dst_type: str) -> str:

    t = (src_type, rel_type, dst_type)

    if t in DROP_TRIPLETS:
        return "drop"
    if t in PRIOR_ONLY_TRIPLETS:
        return "prior_only"
    if t in LP_TRAIN_TRIPLETS:
        return "lp_train"
    if t in MP_ONLY_TRIPLETS:
        return "mp_only"
    return "structural" if KEEP_UNKNOWN_STRUCTURAL else "drop"


def parse_ts(v: str | None) -> float | None:

    if not v or not isinstance(v, str):

        return None

    try:

        return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()

    except Exception:

        return None


_COMMON_NODE_KEYS = {

    "id", "standard_id", "type", "entity_type", "name", "value",

    "observable_value", "description", "confidence",

    "created_ts", "modified_ts", "created_at", "modified_at",

    "created", "modified", "labels", "objectLabel",

}

def _as_ts(payload: dict, *keys: str) -> float | None:


    for key in keys:

        value = payload.get(key)

        if value is None:

            continue

        if isinstance(value, (int, float)):

            return float(value)

        parsed = parse_ts(value)

        if parsed is not None:

            return parsed

    return None

def _stable_unique(values) -> list:


    out = []

    seen = set()

    for value in values or []:

        try:

            marker = json.dumps(value, sort_keys=True, ensure_ascii=False)

        except TypeError:

            marker = repr(value)

        if marker not in seen:

            seen.add(marker)

            out.append(value)

    return out

def _source_tokens(value) -> list[str]:


    if value is None:

        return []

    if isinstance(value, str):

        value = value.strip()

        return [value] if value else []

    if isinstance(value, (int, float)):

        return [str(value)]

    if isinstance(value, list):

        out: list[str] = []

        for item in value:

            out.extend(_source_tokens(item))

        return out

    if isinstance(value, dict):


        for key in ("name", "id", "standard_id", "value", "source_name", "provider"):

            if value.get(key):

                return _source_tokens(value[key])

    return []

def _extract_sources(payload: dict) -> list[str]:

    candidates = []

    for key in (

        "source", "sources", "source_name", "provider", "providers",

        "connector", "connector_name", "origin", "created_by", "createdBy",

        "x_opencti_source",

    ):

        candidates.extend(_source_tokens(payload.get(key)))

    return _stable_unique(candidates)

def _merge_meta(left, right):


    if left is None:

        return right

    if right is None:

        return left

    if isinstance(left, dict) and isinstance(right, dict):

        out = dict(left)

        for key, value in right.items():

            out[key] = _merge_meta(out.get(key), value) if key in out else value

        return out

    if isinstance(left, list) and isinstance(right, list):

        return _stable_unique([*left, *right])

    if left == right:

        return left


    left_values = left if isinstance(left, list) else [left]

    right_values = right if isinstance(right, list) else [right]

    return _stable_unique([*left_values, *right_values])

def _merge_node(existing: dict, incoming: dict) -> dict:

    out = dict(existing)


    out["id"] = existing["id"]

    out["type"] = existing["type"]

    out["tier"] = existing["tier"]

    if not out.get("name") and incoming.get("name"):

        out["name"] = incoming["name"]


    old_desc = out.get("description") or ""

    new_desc = incoming.get("description") or ""

    if len(new_desc) > len(old_desc):

        out["description"] = incoming.get("description")

    confidences = [v for v in (out.get("confidence"), incoming.get("confidence")) if isinstance(v, (int, float))]

    out["confidence"] = max(confidences) if confidences else (out.get("confidence") or incoming.get("confidence"))

    created = [v for v in (out.get("created_ts"), incoming.get("created_ts")) if isinstance(v, (int, float))]

    updated = [v for v in (out.get("updated_ts"), incoming.get("updated_ts")) if isinstance(v, (int, float))]

    out["created_ts"] = min(created) if created else (out.get("created_ts") or incoming.get("created_ts"))

    out["updated_ts"] = max(updated) if updated else (out.get("updated_ts") or incoming.get("updated_ts"))

    out["labels"] = _stable_unique([*(out.get("labels") or []), *(incoming.get("labels") or [])])
    out["sources"] = _stable_unique([*(out.get("sources") or []), *(incoming.get("sources") or [])])
    out["source_ids"] = _stable_unique([*(out.get("source_ids") or [out["id"]]), *(incoming.get("source_ids") or [incoming["id"]])])
    out["is_stub"] = bool(out.get("is_stub")) and bool(incoming.get("is_stub"))
    out["is_synthetic"] = bool(out.get("is_synthetic")) or bool(incoming.get("is_synthetic"))
    out["candidate_eligible"] = bool(out.get("name")) and not out["is_stub"] and not out["is_synthetic"]
    out["benchmark_eligible"] = out["candidate_eligible"]
    out["identity_key"] = out.get("identity_key") or incoming.get("identity_key")
    out["meta"] = _merge_meta(out.get("meta") or {}, incoming.get("meta") or {})
    return out

_COMMON_EDGE_KEYS = {

    "id", "standard_id", "src", "dst", "src_type", "dst_type", "type", "role",

    "confidence", "created_ts", "modified_ts", "created_at", "modified_at",

    "updated_at", "created", "modified", "first_seen", "last_seen",

    "first_seen_ts", "last_seen_ts",

    "start_time_ts", "start_ts", "start_time",

    "stop_time_ts", "stop_ts", "stop_time",

}

def _extract_edge_meta(payload: dict) -> dict:

    return {k: v for k, v in payload.items() if k not in _COMMON_EDGE_KEYS}

def _merge_edge(existing: dict, incoming: dict) -> dict:
    out = dict(existing)
    out["role"] = existing.get("role") or incoming.get("role")
    confs = [v for v in (out.get("confidence"), incoming.get("confidence")) if isinstance(v, (int, float))]
    out["confidence"] = max(confs) if confs else (out.get("confidence") or incoming.get("confidence"))
    for field, reducer in (("created_ts", min), ("first_seen_ts", min),
                           ("start_time_ts", min), ("stop_time_ts", max),
                           ("updated_ts", max), ("last_seen_ts", max)):
        vals = [v for v in (out.get(field), incoming.get(field)) if isinstance(v, (int, float))]
        out[field] = reducer(vals) if vals else (out.get(field) or incoming.get(field))
    out["sources"] = _stable_unique([*(out.get("sources") or []), *(incoming.get("sources") or [])])
    out["assertion_ids"] = _stable_unique([*(out.get("assertion_ids") or []), *(incoming.get("assertion_ids") or [])])
    out["assertion_count"] = int(out.get("assertion_count") or 1) + int(incoming.get("assertion_count") or 1)
    out["support_count"] = len(out["sources"]) if out["sources"] else out["assertion_count"]
    out["is_synthetic"] = bool(out.get("is_synthetic")) or bool(incoming.get("is_synthetic"))
    for fld, fn in (("confidence_min", min), ("confidence_max", max)):
        vals = [v for v in (out.get(fld), incoming.get(fld)) if isinstance(v, (int, float))]
        out[fld] = fn(vals) if vals else None
    out["confidence_sum"] = float(out.get("confidence_sum") or 0.0) + float(incoming.get("confidence_sum") or 0.0)
    out["confidence_n"] = int(out.get("confidence_n") or 0) + int(incoming.get("confidence_n") or 0)
    out["meta"] = _merge_meta(out.get("meta") or {}, incoming.get("meta") or {})
    return out

def _extract_meta(payload: dict) -> dict:

    meta = {k: v for k, v in payload.items() if k not in _COMMON_NODE_KEYS}


    kill_chain = meta.get("kill_chain")

    if kill_chain:

        meta["kill_chain_stages"] = [

            kc["phase"] for kc in kill_chain

            if isinstance(kc, dict) and kc.get("chain") == "mitre-attack" and kc.get("phase")

        ]

    return meta


_CVSS_KEYS = {

    "AV": ("cvss_attack_vector", {"N": "NETWORK", "A": "ADJACENT_NETWORK", "L": "LOCAL", "P": "PHYSICAL"}),

    "AC": ("cvss_attack_complexity", {"L": "LOW", "H": "HIGH"}),

    "PR": ("cvss_privileges_required", {"N": "NONE", "L": "LOW", "H": "HIGH"}),

    "UI": ("cvss_user_interaction", {"N": "NONE", "R": "REQUIRED", "P": "PASSIVE", "A": "ACTIVE"}),

    "S":  ("cvss_scope", {"U": "UNCHANGED", "C": "CHANGED"}),

}

def parse_cvss_vector(vec) -> dict:


    out: dict = {}

    for s in flatten_scalars(vec):

        for part in s.split("/"):

            if ":" not in part:

                continue

            k, v = part.split(":", 1)

            spec = _CVSS_KEYS.get(k.strip().upper())

            if spec:

                field, mapping = spec

                out.setdefault(field, mapping.get(v.strip().upper(), v.strip().upper()))

        if out:

            break

    return out

def enrich_vulnerability(payload: dict, nvd: dict, cwe_names: dict) -> dict:


    name = str(payload.get("name") or "").strip().upper()

    extra = dict(nvd.get(name) or {})

    if extra:

        for k, v in extra.items():

            if v in (None, "", []):

                continue

            if payload.get(k) in (None, "", []):

                payload[k] = v

        if payload.get("published_ts") is None and extra.get("nvd_published_ts"):

            payload["published_ts"] = extra["nvd_published_ts"]

    for k, v in parse_cvss_vector(payload.get("cvss_vector_string")).items():

        if payload.get(k) in (None, ""):

            payload[k] = v


    for sw in payload.get("affected_software") or []:

        if isinstance(sw, dict):

            vend = sw.get("vendor") or sw.get("x_opencti_vendor")

            prod = sw.get("product") or sw.get("name")

            if prod:

                payload.setdefault("cpe_products", [])

                label = f"{vend} {prod}".strip() if vend else str(prod)

                if label not in payload["cpe_products"]:

                    payload["cpe_products"].append(label)

            if vend:

                payload.setdefault("cpe_vendors", [])

                if vend not in payload["cpe_vendors"]:

                    payload["cpe_vendors"].append(vend)

    if payload.get("cwe_ids") and cwe_names:

        payload["cwe_names"] = [cwe_names[c] for c in payload["cwe_ids"] if c in cwe_names]

    return payload

_PATTERN_CMP_RE = re.compile(
    r"([a-z0-9-]+):([a-z0-9_.'\[\]\*\- ]+?)\s*(?:=|MATCHES|LIKE|IN)\s*'((?:[^'\\]|\\.)*)'",
    re.IGNORECASE,
)
_PATTERN_PORT_RE = re.compile(
    r"network-traffic:(?:dst|src)_port\s*=\s*(\d+)", re.IGNORECASE
)
_PATTERN_PROTO_RE = re.compile(
    r"protocols\[\*\]\s*=\s*'([a-z0-9-]+)'", re.IGNORECASE
)

_HASH_KEYS = {"md5", "sha-1", "sha1", "sha-256", "sha256", "sha-512", "sha512", "ssdeep"}

def _tld(host: str) -> str | None:

    host = host.strip().strip(".").lower()

    if "://" in host:

        host = host.split("://", 1)[1]

    host = host.split("/", 1)[0].split(":", 1)[0]

    if not host or host.replace(".", "").isdigit() or "." not in host:

        return None

    return host.rsplit(".", 1)[1]

def parse_indicator_pattern(payload: dict) -> dict:


    pattern = " ".join(flatten_scalars(payload.get("pattern")))

    out = {"ioc_types": [], "ioc_values": [], "ioc_ports": [], "ioc_protocols": [],

           "ioc_tlds": [], "ioc_private_ip": False, "ioc_hash_algos": []}

    if not pattern:

        return out

    for obj_type, path, value in _PATTERN_CMP_RE.findall(pattern):

        obj_type = obj_type.lower()

        if obj_type not in out["ioc_types"]:

            out["ioc_types"].append(obj_type)

        if len(out["ioc_values"]) < 8 and value not in out["ioc_values"]:

            out["ioc_values"].append(value)

        low_path = path.lower()

        for h in _HASH_KEYS:

            if h in low_path and h not in out["ioc_hash_algos"]:

                out["ioc_hash_algos"].append(h)

        if obj_type in ("domain-name", "url", "hostname", "email-addr"):

            tld = _tld(value.split("@")[-1])

            if tld and tld not in out["ioc_tlds"]:

                out["ioc_tlds"].append(tld)

        if obj_type in ("ipv4-addr", "ipv6-addr") and is_private_ip(value):

            out["ioc_private_ip"] = True

    out["ioc_ports"] = sorted({int(p) for p in _PATTERN_PORT_RE.findall(pattern)})

    out["ioc_protocols"] = sorted({p.lower() for p in _PATTERN_PROTO_RE.findall(pattern)})

    return out


_ENRICH: dict[str, dict] = {"nvd": {}, "cwe_names": {}}

def observable_context(entity_type: str, payload: dict) -> dict:

    value = str(payload.get("value") or payload.get("name") or "")

    out: dict = {}

    if entity_type in ("IPv4Addr", "IPv6Addr") and value:

        out["is_private_ip"] = is_private_ip(value)

    if entity_type in ("DomainName", "Hostname", "Url", "EmailAddr") and value:

        tld = _tld(value.split("@")[-1])

        if tld:

            out["tld"] = tld

    return out

_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)
_ATTACK_ID_RE = re.compile(r"\b(?:T\d{4}(?:\.\d{3})?|G\d{4}|S\d{4}|M\d{4}|C\d{4})\b", re.IGNORECASE)
_SAFE_NAME_DEDUP_TYPES = {"Country", "Sector", "City", "KillChainPhase"}

def _norm_text(value) -> str | None:
    if value is None:
        return None
    value = " ".join(str(value).strip().lower().split())
    return value or None

def _norm_observable_value(ntype: str, value) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if ntype in {"DomainName", "Hostname"}:
        return raw.lower().rstrip(".")
    if ntype == "EmailAddr":
        if "@" in raw:
            local, domain = raw.rsplit("@", 1)
            return f"{local.lower()}@{domain.lower().rstrip('.')}"
        return raw.lower()
    if ntype == "Url":
        try:
            u = urlsplit(raw)
            host = (u.hostname or "").lower().rstrip(".")
            port = f":{u.port}" if u.port else ""
            netloc = host + port
            return urlunsplit((u.scheme.lower(), netloc, u.path or "", u.query or "", ""))
        except Exception:
            return raw
    return raw.lower()

def _first_scalar(value):
    vals = flatten_scalars(value)
    return vals[0] if vals else None

def _extract_attack_id(node: dict) -> str | None:
    meta = node.get("meta") or {}
    for key in ("mitre_id", "x_mitre_id", "external_id"):
        raw = _first_scalar(meta.get(key))
        if raw and _ATTACK_ID_RE.fullmatch(str(raw).strip()):
            return str(raw).strip().upper()
    for raw in flatten_scalars(meta.get("external_refs")):
        m = _ATTACK_ID_RE.search(str(raw))
        if m:
            return m.group(0).upper()
    return None

def canonical_identity_key(node: dict) -> str | None:
    ntype = node["type"]
    meta = node.get("meta") or {}
    name = node.get("name")
    value = node.get("value")

    if ntype == "Vulnerability":
        for raw in (name, meta.get("cve_id"), meta.get("external_id")):
            if raw:
                m = _CVE_RE.search(str(raw))
                if m:
                    return f"{ntype}::cve::{m.group(0).upper()}"

    if ntype in {"Attack-Pattern", "Intrusion-Set", "Campaign", "Malware", "Tool", "Course-Of-Action"}:
        attack_id = _extract_attack_id(node)
        if attack_id:
            return f"{ntype}::attack::{attack_id}"

    if ntype == "Indicator":
        pat = _norm_text(_first_scalar(meta.get("pattern")))
        if pat:
            return f"{ntype}::pattern::{pat}"

    if ntype in {"IPv4Addr", "IPv6Addr", "DomainName", "Hostname", "Url", "EmailAddr", "CryptocurrencyWallet"}:
        v = _norm_observable_value(ntype, value or name)
        if v:
            return f"{ntype}::value::{v}"

    if ntype == "StixFile":
        for algo in ("sha256", "sha1", "md5"):
            h = _norm_text(_first_scalar(meta.get(algo)))
            if h:
                return f"{ntype}::{algo}::{h}"

    if ntype == "Software":
        cpe = _norm_text(_first_scalar(meta.get("cpe")))
        if cpe:
            return f"{ntype}::cpe::{cpe}"
        vendor = _norm_text(_first_scalar(meta.get("vendor")))
        version = _norm_text(_first_scalar(meta.get("version")))
        nm = _norm_text(name)
        if vendor and nm and version:
            return f"{ntype}::tuple::{vendor}|{nm}|{version}"

    if ntype == "AutonomousSystem":
        asn = _norm_text(value or _first_scalar(meta.get("number")))
        if asn:
            return f"{ntype}::asn::{asn.removeprefix('as')}"

    if ntype == "AlertSignature":
        seed_key = _norm_text(_first_scalar(meta.get("seed_key")) or name)
        if seed_key:
            return f"{ntype}::seed::{seed_key}"

    if ntype in _SAFE_NAME_DEDUP_TYPES or LEGACY_NAME_DEDUP:
        nm = _norm_text(name)
        if nm:
            return f"{ntype}::name::{nm}"

    return None

def _node_alias_tokens(node: dict) -> set[str]:
    meta = node.get("meta") or {}
    vals = [node.get("name"), *(flatten_scalars(meta.get("aliases")) or [])]
    return {v for raw in vals if (v := _norm_text(raw))}

def _availability(node: dict) -> tuple[float | None, str, bool]:
    meta = node.get("meta") or {}
    candidates = [
        ("published", T.clean_ts(meta.get("published_ts"))),
        ("first_reported", T.clean_ts(meta.get("first_reported_ts"))),
        ("stix_created", T.clean_ts(meta.get("stix_created_ts"))),
        ("ingested", T.clean_ts(node.get("created_ts"))),
    ]
    candidates = [(src, ts) for src, ts in candidates if ts is not None]
    if not candidates:
        return None, "none", False
    src, ts = min(candidates, key=lambda x: x[1])
    return ts, src, src in {"published", "first_reported", "stix_created"}

def _mask_dynamic_features_for_cutoff(node: dict) -> None:
    if GRAPH_CUTOFF_TS is None or not MASK_DYNAMIC_AT_CUTOFF:
        return
    meta = node.get("meta") or {}
    for field in _DYNAMIC_META_FIELDS:
        asof = T.clean_ts(meta.get(f"{field}_as_of_ts"))
        if asof is None or asof > GRAPH_CUTOFF_TS:
            meta.pop(field, None)
    node["meta"] = meta

def make_node(node_id: str, entity_type: str, payload: dict) -> dict:
    et = norm_type(entity_type)
    payload = dict(payload or {})
    if et == "Vulnerability" and payload:
        payload = enrich_vulnerability(payload, _ENRICH["nvd"], _ENRICH["cwe_names"])
    elif et == "Indicator" and payload:
        payload = {**payload, **parse_indicator_pattern(payload)}
    elif payload:
        ctx = observable_context(et, payload)
        if ctx:
            payload = {**payload, **ctx}

    value = payload.get("value") or payload.get("observable_value")
    name = (payload.get("name") or value or payload.get("sha256")
            or payload.get("sha1") or payload.get("md5"))
    sources = _extract_sources(payload)
    is_stub = not bool(name)
    is_synthetic = et == "AlertSignature" or any(
        "use_case_priors" in str(x).lower() or str(x).lower().startswith("seed")
        for x in sources
    )
    node = {
        "id": node_id,
        "type": et,
        "tier": get_tier(et),
        "name": name,
        "value": value,
        "description": payload.get("description"),
        "confidence": payload.get("confidence"),
        "created_ts": _as_ts(payload, "created_ts", "created_at", "created"),
        "updated_ts": _as_ts(payload, "modified_ts", "updated_at", "modified_at", "modified"),
        "labels": payload.get("labels") or payload.get("objectLabel") or [],
        "sources": sources,
        "source_ids": [node_id],
        "is_stub": is_stub,
        "is_synthetic": is_synthetic,
        "candidate_eligible": bool(name) and not is_stub and not is_synthetic,
        "benchmark_eligible": bool(name) and not is_stub and not is_synthetic,
        "meta": _extract_meta(payload),
    }
    if is_stub:
        node["meta"]["stub"] = True
    node["identity_key"] = canonical_identity_key(node)
    return node

def make_edge(src: str, src_type: str, dst: str, dst_type: str,
              rel_type: str, role: str, payload: dict | None = None) -> dict:
    payload = payload or {}
    sources = _extract_sources(payload)
    conf = payload.get("confidence")
    assertion_id = payload.get("id") or payload.get("standard_id")
    synthetic = role == "prior_only" or any(
        "use_case_priors" in str(x).lower() or str(x).lower().startswith("seed")
        for x in sources
    )
    return {
        "src": src, "src_type": src_type,
        "dst": dst, "dst_type": dst_type,
        "type": rel_type, "role": role,
        "confidence": conf,
        "confidence_min": conf if isinstance(conf, (int, float)) else None,
        "confidence_max": conf if isinstance(conf, (int, float)) else None,
        "confidence_sum": float(conf) if isinstance(conf, (int, float)) else 0.0,
        "confidence_n": 1 if isinstance(conf, (int, float)) else 0,
        "created_ts": _as_ts(payload, "created_ts", "created_at", "created"),
        "updated_ts": _as_ts(payload, "modified_ts", "updated_at", "modified_at", "modified"),
        "first_seen_ts": _as_ts(payload, "first_seen_ts", "first_seen"),
        "last_seen_ts": _as_ts(payload, "last_seen_ts", "last_seen"),
        "start_time_ts": _as_ts(payload, "start_time_ts", "start_ts", "start_time"),
        "stop_time_ts": _as_ts(payload, "stop_time_ts", "stop_ts", "stop_time"),
        "sources": sources,
        "assertion_ids": [assertion_id] if assertion_id else [],
        "assertion_count": 1,
        "support_count": len(sources) if sources else 1,
        "is_synthetic": synthetic,
        "meta": _extract_edge_meta(payload),
    }


def load(path: str):

    if not os.path.exists(path):

        return None

    with open(path, encoding="utf-8") as f:

        return json.load(f)

def _finalize_edge_confidence(edge: dict) -> None:
    n = int(edge.pop("confidence_n", 0) or 0)
    total = float(edge.pop("confidence_sum", 0.0) or 0.0)
    edge["confidence_mean"] = (total / n) if n else None

def _triplet(e: dict) -> tuple[str, str, str]:
    return (e["src_type"], e["type"], e["dst_type"])

def _build_er_review(nodes: dict[str, dict]) -> dict:
    idx: dict[tuple[str, str], list[str]] = defaultdict(list)
    for nid, n in nodes.items():
        if n.get("is_stub"):
            continue
        for alias in _node_alias_tokens(n):
            idx[(n["type"], alias)].append(nid)
    conflicts = []
    for (ntype, alias), ids in idx.items():
        ids = sorted(set(ids))
        if len(ids) > 1:
            conflicts.append({
                "type": ntype, "alias": alias, "node_ids": ids[:20],
                "count": len(ids),
            })
    conflicts.sort(key=lambda x: (-x["count"], x["type"], x["alias"]))
    return {"conflict_count": len(conflicts), "conflicts": conflicts}

def _relation_catalog(nodes: dict[str, dict], edges: list[dict]) -> dict:
    rels: dict[tuple, dict] = {}
    for e in edges:
        if e["role"] not in {"lp_train", "mp_only", "prior_only"}:
            continue
        t = _triplet(e)
        r = rels.setdefault(t, {
            "edge_count": 0, "sources": set(), "targets": set(),
            "timed": 0, "confident_timed": 0, "multi_supported": 0,
        })
        r["edge_count"] += 1
        r["sources"].add(e["src"]); r["targets"].add(e["dst"])
        if e.get("event_ts") is not None: r["timed"] += 1
        if e.get("event_ts_confident"): r["confident_timed"] += 1
        if (e.get("support_count") or 1) > 1: r["multi_supported"] += 1

    by_type_candidates = defaultdict(int)
    for n in nodes.values():
        if n.get("candidate_eligible"):
            by_type_candidates[n["type"]] += 1

    out = {}
    for t, r in sorted(rels.items(), key=lambda kv: (-kv[1]["edge_count"], kv[0])):
        count = r["edge_count"]
        band = "core" if count >= 1000 else "low_resource" if count >= MIN_LP_REL_SUPPORT else "few_shot"
        key = str(t)
        out[key] = {
            "triplet": list(t), "edge_count": count,
            "unique_sources": len(r["sources"]), "unique_targets": len(r["targets"]),
            "source_candidate_pool": by_type_candidates[t[0]],
            "target_candidate_pool": by_type_candidates[t[2]],
            "temporal_coverage": round(r["timed"] / count, 6) if count else 0.0,
            "confident_temporal_coverage": round(r["confident_timed"] / count, 6) if count else 0.0,
            "multi_supported_edges": r["multi_supported"],
            "support_band": band,
            "benchmark_trainable": (t in LP_TRAIN_TRIPLETS
                                    and count >= MIN_LP_REL_SUPPORT
                                    and t not in PRIOR_ONLY_TRIPLETS),
        }
    return out

def _validate_graph(nodes: dict[str, dict], edges: list[dict]) -> dict:
    missing = []
    type_mismatch = []
    duplicates = []
    bad_prior = []
    seen = set()
    self_loops = 0
    for e in edges:
        key = (e["src"], e["type"], e["dst"])
        if key in seen: duplicates.append(key)
        seen.add(key)
        if e["src"] not in nodes or e["dst"] not in nodes:
            missing.append(key); continue
        if nodes[e["src"]]["type"] != e["src_type"] or nodes[e["dst"]]["type"] != e["dst_type"]:
            type_mismatch.append(key)
        if e["src"] == e["dst"]: self_loops += 1
        if _triplet(e) in PRIOR_ONLY_TRIPLETS and e["role"] == "lp_train":
            bad_prior.append(key)
    stubs = sum(bool(n.get("is_stub")) for n in nodes.values())
    synthetic = sum(bool(n.get("is_synthetic")) for n in nodes.values())
    eligible = sum(bool(n.get("candidate_eligible")) for n in nodes.values())
    report = {
        "missing_endpoint_edges": len(missing),
        "type_mismatch_edges": len(type_mismatch),
        "duplicate_canonical_edges": len(duplicates),
        "prior_edges_in_lp_train": len(bad_prior),
        "self_loops": self_loops,
        "stub_nodes": stubs,
        "synthetic_nodes": synthetic,
        "candidate_eligible_nodes": eligible,
        "valid": not (missing or type_mismatch or duplicates or bad_prior),
    }
    if STRICT_VALIDATE and not report["valid"]:
        raise RuntimeError(f"Graph integrity validation failed: {report}")
    return report

def _audit_sample(nodes: dict[str, dict], edges: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for e in edges:
        if not e.get("supervision_eligible"):
            continue
        grouped[_triplet(e)].append(e)
    sample = []
    for t, rel_edges in sorted(grouped.items()):
        rel_edges = sorted(rel_edges, key=lambda e: (-(e.get("support_count") or 1), e["src"], e["dst"]))
        for e in rel_edges[:AUDIT_SAMPLE_PER_REL]:
            sample.append({
                "triplet": list(t), "source_id": e["src"],
                "source_name": nodes[e["src"]].get("name"),
                "target_id": e["dst"], "target_name": nodes[e["dst"]].get("name"),
                "support_count": e.get("support_count", 1),
                "sources": e.get("sources") or [],
                "event_ts": e.get("event_ts"),
                "event_ts_source": e.get("event_ts_source"),
                "review": None,
            })
    return sample


def main():

    print("🚀 Building CTI graph for link prediction")

    nvd_state = load(NVD_PATH) or {}

    _ENRICH["nvd"] = nvd_state.get("cves") or {}

    _ENRICH["cwe_names"] = load(CWE_NAMES_PATH) or {}

    if _ENRICH["nvd"]:

        status = "complete" if nvd_state.get("complete") else "PARTIAL"

        print(f"  NVD enrichment: {len(_ENRICH['nvd']):,} CVEs ({status}), "

              f"{len(_ENRICH['cwe_names']):,} CWE names")

    else:

        print("  ⚠️  No NVD cache — Vulnerability nodes will lack vendor/product/CPE/CWE. "

              "Run enrich_nvd.py first for incident-grounded CVE candidates.")

    nodes:       dict[str, dict] = {}

    edges:       list[dict]      = []

    edge_index:  dict[str, int]  = {}

    id_to_type:  dict[str, str]  = {}

    identity_index: dict[str, str] = {}
    id_aliases: dict[str, str] = {}
    application_priors: list[dict] = []

    def add_node(node: dict) -> str:
        nid = node["id"]
        ntype = node["type"]
        identity_key = node.get("identity_key") or canonical_identity_key(node)
        node["identity_key"] = identity_key

        if identity_key and identity_key in identity_index:
            canonical = identity_index[identity_key]
            nodes[canonical] = _merge_node(nodes[canonical], node)
            id_to_type[nid] = ntype
            id_aliases[nid] = canonical
            return canonical

        nodes[nid] = node
        id_to_type[nid] = ntype
        id_aliases[nid] = nid
        if identity_key:
            identity_index[identity_key] = nid
        return nid

    def add_edge(e: dict):
        e["src"] = id_aliases.get(e["src"], e["src"])
        e["dst"] = id_aliases.get(e["dst"], e["dst"])
        if e["src"] in nodes:
            e["src_type"] = nodes[e["src"]]["type"]
        if e["dst"] in nodes:
            e["dst_type"] = nodes[e["dst"]]["type"]
        key = f"{e['src']}|{e['type']}|{e['dst']}"
        idx = edge_index.get(key)
        if idx is None:
            edge_index[key] = len(edges)
            edges.append(e)
        else:
            edges[idx] = _merge_edge(edges[idx], e)

    print("\n  [0/2] Aggregating sightings prevalence...")
    sighting_prev: dict[str, dict] = {}
    for sight in (load(SIGHTINGS_PATH) or []):
        sid = sight.get("sighting_of_id")
        if not sid:
            continue
        first = T.clean_ts(sight.get("first_seen_ts"))
        last = T.clean_ts(sight.get("last_seen_ts"))
        created = T.clean_ts(sight.get("created_ts"))
        if GRAPH_CUTOFF_TS is not None:
            earliest = first if first is not None else created
            if earliest is not None and earliest > GRAPH_CUTOFF_TS:
                continue
        agg = sighting_prev.setdefault(sid, {
            "sighting_count": 0, "sighting_last_seen_ts": None,
            "sighting_count_lower_bound": False,
        })
        if GRAPH_CUTOFF_TS is not None and last is not None and last > GRAPH_CUTOFF_TS:
            agg["sighting_count"] += 1
            agg["sighting_count_lower_bound"] = True
            safe_last = first if first is not None and first <= GRAPH_CUTOFF_TS else None
        else:
            agg["sighting_count"] += sight.get("count") or 1
            safe_last = last
        if safe_last is not None and (agg["sighting_last_seen_ts"] is None or safe_last > agg["sighting_last_seen_ts"]):
            agg["sighting_last_seen_ts"] = safe_last
    print(f"        {len(sighting_prev):,} nodes have cutoff-safe sighting prevalence")


    print("  [1/2] Loading nodes...")

    node_files = (sorted(fn for fn in os.listdir(NODES_DIR) if fn.endswith(".json"))

                  if os.path.isdir(NODES_DIR) else [])

    sighting_hits = 0

    for fn in node_files:

        type_nodes = load(f"{NODES_DIR}/{fn}") or {}

        for sid, payload in type_nodes.items():

            etype = norm_type(payload.get("type"))

            if etype == "Unknown":
                continue
            if etype == "AlertSignature" and not INCLUDE_APPLICATION_PRIORS:
                continue

            if sid in sighting_prev:

                payload = {**payload, **sighting_prev[sid]}

                sighting_hits += 1

            add_node(make_node(sid, etype, payload))

    print(f"        {len(nodes):,} nodes from {len(node_files)} type files "

          f"({sighting_hits:,} with sighting prevalence)")


    kc_node_count = 0

    kc_edge_count = 0

    if INJECT_KILL_CHAIN_PHASE_NODES:

        print("  [1b/2] Injecting kill-chain-phase nodes (experimental)...")

        for nid in list(nodes.keys()):

            node = nodes[nid]

            ntype = node["type"]

            if ntype not in ("Attack-Pattern", "Malware"):

                continue

            stages = (node.get("meta") or {}).get("kill_chain_stages", [])

            for stage in stages:

                phase_key = f"kc-phase::{stage}"

                if phase_key not in id_to_type:

                    add_node(make_node(phase_key, "KillChainPhase", {"name": stage}))

                    kc_node_count += 1

                add_edge(make_edge(nid, ntype, phase_key, "KillChainPhase",

                                   "has-phase", "mp_only", {"source": "derived:kill-chain"}))

                kc_edge_count += 1

        print(f"        {kc_node_count} phase nodes, {kc_edge_count} has-phase edges")

    else:

        print("  [1b/2] Kill-chain phase nodes disabled; stages retained as node features")


    print("  [2/2] Loading relationships...")

    stats_role:    dict[str, int] = defaultdict(int)

    stats_triplet: dict[str, int] = defaultdict(int)

    dropped_triplet: dict[str, int] = defaultdict(int)

    skipped = 0

    for r in (load(RELS_PATH) or []):

        src          = r.get("src")

        dst          = r.get("dst")

        src_type_raw = r.get("src_type")

        dst_type_raw = r.get("dst_type")

        rel_type     = r.get("type")

        if not src or not dst or not rel_type:

            continue

        src_type = norm_type(src_type_raw)
        dst_type = norm_type(dst_type_raw)

        raw_role = edge_role(src_type, rel_type, dst_type)
        if raw_role == "prior_only" and not INCLUDE_APPLICATION_PRIORS:
            application_priors.append(r)
            continue


        src = id_aliases.get(src, src)

        dst = id_aliases.get(dst, dst)


        if src not in id_to_type:

            if src_type != "Unknown":

                add_node(make_node(src, src_type, {}))

            else:

                skipped += 1

                continue

        if dst not in id_to_type:

            if dst_type != "Unknown":

                add_node(make_node(dst, dst_type, {}))

            else:

                skipped += 1

                continue

        role = edge_role(src_type, rel_type, dst_type)

        if role == "drop":

            dropped_triplet[f"({src_type}, {rel_type}, {dst_type})"] += 1

            continue

        add_edge(make_edge(src, src_type, dst, dst_type, rel_type, role, r))

    if skipped:

        print(f"        ⚠️  {skipped} relationships skipped (Unknown type)")

    print("  Resolving edge aliases + aggregating duplicate assertions...")
    final_edges: list[dict] = []
    final_index: dict[str, int] = {}
    for e in edges:
        e["src"] = id_aliases.get(e["src"], e["src"])
        e["dst"] = id_aliases.get(e["dst"], e["dst"])
        if e["src"] not in nodes or e["dst"] not in nodes:
            continue
        e["src_type"] = nodes[e["src"]]["type"]
        e["dst_type"] = nodes[e["dst"]]["type"]
        e["role"] = edge_role(e["src_type"], e["type"], e["dst_type"])
        if e["role"] == "drop":
            continue
        key = f"{e['src']}|{e['type']}|{e['dst']}"
        idx = final_index.get(key)
        if idx is None:
            final_index[key] = len(final_edges)
            final_edges.append(e)
        else:
            final_edges[idx] = _merge_edge(final_edges[idx], e)
    edges = final_edges

    print("  [3/5] Resolving report membership and event times...")
    reports = load(REPORTS_PATH) or []
    membership = T.ReportMembership(reports, id_aliases)

    report_times_by_node: dict[str, list[float]] = defaultdict(list)
    report_index = []
    for rep in reports:
        rep_ts = T.clean_ts(rep.get("published_ts"))
        objs = []
        for o in rep.get("object_refs") or []:
            oid = id_aliases.get(o.get("id"), o.get("id"))
            if oid in nodes and oid not in objs:
                objs.append(oid)
                if rep_ts is not None:
                    report_times_by_node[oid].append(rep_ts)
        if GRAPH_CUTOFF_TS is None or rep_ts is None or rep_ts <= GRAPH_CUTOFF_TS:
            report_index.append({
                "id": rep.get("id"), "name": rep.get("name"),
                "description": rep.get("description"), "labels": rep.get("labels") or [],
                "published_ts": rep_ts, "objects": objs,
            })

    for nid, n in nodes.items():
        times = sorted(report_times_by_node.get(nid) or [])
        if times:
            n["meta"]["first_reported_ts"] = times[0]
            n["meta"]["report_count_total"] = len(times)
            if GRAPH_CUTOFF_TS is None:
                n["meta"]["report_count"] = len(times)
            else:
                n["meta"]["report_count"] = sum(t <= GRAPH_CUTOFF_TS for t in times)
        avail, src, confident = _availability(n)
        n["availability_ts"] = avail
        n["availability_ts_source"] = src
        n["availability_ts_confident"] = confident
        _mask_dynamic_features_for_cutoff(n)

    by_type_tmp: dict[str, dict] = defaultdict(dict)
    for nid, n in nodes.items():
        by_type_tmp[n["type"]][nid] = n
    node_times = T.build_node_time_index(by_type_tmp)
    del by_type_tmp

    time_sources: dict[str, int] = defaultdict(int)
    for e in edges:
        res = T.edge_event_time(e, node_times, membership)
        e["event_ts"] = res.ts
        e["event_ts_source"] = res.source
        e["event_ts_confident"] = res.confident
        if e["role"] == "lp_train":
            time_sources[res.source] += 1

    if GRAPH_CUTOFF_TS is not None:
        before = len(edges)
        kept = []
        for e in edges:
            ts = e.get("event_ts")
            if ts is not None and ts > GRAPH_CUTOFF_TS:
                continue
            if POINT_IN_TIME_STRICT and ts is None:
                continue
            kept.append(e)
        edges = kept
        print(f"        cutoff removed {before - len(edges):,} future/untimed edges")

        if POINT_IN_TIME_STRICT:
            drop_nodes = {
                nid for nid, n in nodes.items()
                if n.get("availability_ts") is None or n["availability_ts"] > GRAPH_CUTOFF_TS
            }
            if drop_nodes:
                edges = [e for e in edges if e["src"] not in drop_nodes and e["dst"] not in drop_nodes]
                for nid in drop_nodes:
                    nodes.pop(nid, None)
            print(f"        strict cutoff pruned {len(drop_nodes):,} unavailable nodes and their edges")

    lp_support = defaultdict(int)
    for e in edges:
        if e["role"] == "lp_train":
            lp_support[_triplet(e)] += 1
    demoted = 0
    if DEMOTE_LOW_SUPPORT_LP:
        for e in edges:
            if e["role"] == "lp_train" and lp_support[_triplet(e)] < MIN_LP_REL_SUPPORT:
                e["role"] = "mp_only"
                e["benchmark_exclusion_reason"] = "low_relation_support"
                demoted += 1
    if demoted:
        print(f"  [4/5] Demoted {demoted:,} LP edges from relations with <{MIN_LP_REL_SUPPORT} support")
    else:
        print("  [4/5] No low-support LP relations required demotion")

    for e in edges:
        e["supervision_eligible"] = e["role"] == "lp_train" and not e.get("is_synthetic", False)

    time_sources.clear()
    for e in edges:
        if e["supervision_eligible"]:
            time_sources[e.get("event_ts_source") or "none"] += 1

    print("  [5/5] Deriving cutoff-safe evidence metadata from context edges...")
    derived = 0
    for e in edges:
        if e["role"] != "mp_only":
            continue
        s_node, d_node = nodes.get(e["src"]), nodes.get(e["dst"])
        if not s_node or not d_node:
            continue
        if e["type"] == "based-on" and s_node["type"] == "Indicator":
            m = s_node["meta"]
            for lab in d_node.get("labels") or []:
                m.setdefault("observable_labels", [])
                if lab not in m["observable_labels"] and len(m["observable_labels"]) < 20:
                    m["observable_labels"].append(lab)
            m.setdefault("observable_types", [])
            if d_node["type"] not in m["observable_types"]:
                m["observable_types"].append(d_node["type"])
            if (d_node.get("meta") or {}).get("is_private_ip"):
                m["ioc_private_ip"] = True
            derived += 1
        elif e["type"] == "has" and s_node["type"] == "Software" and d_node["type"] == "Vulnerability":
            m = d_node["meta"]
            vendor = " ".join(flatten_scalars((s_node.get("meta") or {}).get("vendor")))
            label = f"{vendor} {s_node.get('name') or ''}".strip()
            if label:
                m.setdefault("cpe_products", [])
                if label not in m["cpe_products"]: m["cpe_products"].append(label)
                if vendor:
                    m.setdefault("cpe_vendors", [])
                    if vendor not in m["cpe_vendors"]: m["cpe_vendors"].append(vendor)
                derived += 1
    print(f"        {derived:,} metadata facts derived")

    for e in edges:
        _finalize_edge_confidence(e)

    edges.sort(key=lambda e: (e["src_type"], e["type"], e["dst_type"], e["src"], e["dst"]))

    print(f"        LP edge time sources: {dict(time_sources)}")


    node_type_counts: dict[str, int] = defaultdict(int)

    tier_counts:      dict[str, int] = defaultdict(int)

    for n in nodes.values():

        node_type_counts[n["type"]] += 1

        tier_counts[n["tier"]]      += 1

    stats_role.clear()
    stats_triplet.clear()
    for e in edges:
        stats_role[e["role"]] += 1
        stats_triplet[f"({e['src_type']}, {e['type']}, {e['dst_type']})"] += 1

    lp_triplet_counts: dict[tuple, int] = defaultdict(int)
    for e in edges:
        if e.get("supervision_eligible"):
            lp_triplet_counts[_triplet(e)] += 1
    lp_found = {t: lp_triplet_counts.get(t, 0) for t in LP_TRAIN_TRIPLETS}

    stats = {

        "node_count":        len(nodes),

        "edge_count":        len(edges),

        "node_types":        dict(sorted(node_type_counts.items(), key=lambda x: -x[1])),

        "tier_counts":       dict(tier_counts),

        "edge_roles": {

            "lp_train":   stats_role["lp_train"],

            "mp_only":    stats_role["mp_only"],

            "structural": stats_role["structural"],
            "prior_only": stats_role["prior_only"],

        },

        "policy": {

            "keep_unknown_structural": KEEP_UNKNOWN_STRUCTURAL,

            "inject_kill_chain_phase_nodes": INJECT_KILL_CHAIN_PHASE_NODES,
            "graph_cutoff_ts": GRAPH_CUTOFF_TS,
            "point_in_time_strict": POINT_IN_TIME_STRICT,
            "min_lp_relation_support": MIN_LP_REL_SUPPORT,
            "demote_low_support_lp": DEMOTE_LOW_SUPPORT_LP,
            "legacy_name_dedup": LEGACY_NAME_DEDUP,
            "include_application_priors": INCLUDE_APPLICATION_PRIORS,

        },

        "dropped_triplets": dict(sorted(dropped_triplet.items(), key=lambda x: -x[1])),

        "multi_supported_edges": sum(1 for e in edges if (e.get("support_count") or 1) > 1),

        "lp_train_triplets": {str(k): v for k, v in

                               sorted(lp_found.items(), key=lambda x: -x[1])},

        "top_triplets":      dict(sorted(stats_triplet.items(),

                                         key=lambda x: -x[1])[:20]),

        "built_at":          datetime.now(timezone.utc).isoformat(),

        "lp_time_sources":   dict(time_sources),

        "nvd_enriched_cves": len(_ENRICH["nvd"]),

        "reports_indexed":   len(report_index),

    }

    er_review = _build_er_review(nodes)
    relation_catalog = _relation_catalog(nodes, edges)
    quality = _validate_graph(nodes, edges)
    audit_sample = _audit_sample(nodes, edges)

    h = hashlib.sha256()
    for nid in sorted(nodes):
        h.update(nid.encode()); h.update(b"\\n")
    for e in edges:
        h.update(f"{e['src']}|{e['type']}|{e['dst']}\\n".encode())
    stats["graph_sha256"] = h.hexdigest()
    stats["quality"] = quality
    stats["entity_resolution_conflicts"] = er_review["conflict_count"]

    lp_supervision_edges = [e for e in edges if e.get("supervision_eligible")]


    os.makedirs(DATA_DIR, exist_ok=True)

    print("\n  💾 Saving...")

    by_type_tmp_out: dict[str, dict] = defaultdict(dict)
    for nid in sorted(nodes):
        n = nodes[nid]
        by_type_tmp_out[n["type"]][nid] = n
    by_type = {t: by_type_tmp_out[t] for t in sorted(by_type_tmp_out)}

    with open(NODES_OUT,    "w", encoding="utf-8") as f: json.dump(by_type, f)

    with open(EDGES_OUT,    "w", encoding="utf-8") as f: json.dump(edges,   f)

    with open(STATS_OUT,    "w", encoding="utf-8") as f: json.dump(stats,   f, indent=2)

    with open(REPORT_INDEX_OUT, "w", encoding="utf-8") as f: json.dump(report_index, f)
    with open(LP_SUPERVISION_OUT, "w", encoding="utf-8") as f: json.dump(lp_supervision_edges, f)
    with open(APPLICATION_PRIORS_OUT, "w", encoding="utf-8") as f: json.dump(application_priors, f, indent=2)
    with open(RELATION_CATALOG_OUT, "w", encoding="utf-8") as f: json.dump(relation_catalog, f, indent=2)
    with open(QUALITY_OUT, "w", encoding="utf-8") as f: json.dump(quality, f, indent=2)
    with open(ER_REVIEW_OUT, "w", encoding="utf-8") as f: json.dump(er_review, f, indent=2)
    with open(AUDIT_SAMPLE_OUT, "w", encoding="utf-8") as f: json.dump(audit_sample, f, indent=2)

    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:

        json.dump({"node_counts": dict(node_type_counts),

                   "edge_count":  len(edges),

                   "built_at":    stats["built_at"]}, f, indent=2)


    import shutil

    shutil.copy2(NODES_OUT, f"{DATA_DIR}/graph_nodes_hetero.json")

    shutil.copy2(EDGES_OUT, f"{DATA_DIR}/graph_edges_hetero.json")

    print("  Synced → graph_nodes_hetero.json + graph_edges_hetero.json")

    print("\n🎉 Graph build complete")

    print(f"   Nodes:       {len(nodes):,}")

    print(f"   Edges:       {len(edges):,}")

    print(f"     lp_train:  {stats_role['lp_train']:,}")

    print(f"     mp_only:   {stats_role['mp_only']:,}")

    print(f"     structural:{stats_role['structural']:,}")
    print(f"     prior_only:{stats_role['prior_only']:,}")

    print("\n   LP training triplets:")

    for triplet, count in sorted(lp_found.items(), key=lambda x: -x[1]):

        status = "✔" if count >= 100 else "⚠️ " if count > 0 else "✗ "

        print(f"     {status} {triplet}: {count:,}")

    print(f"\n   Stats → {STATS_OUT}")
    print(f"   Relation catalog → {RELATION_CATALOG_OUT}")
    print(f"   Quality report → {QUALITY_OUT}")
    print(f"   Entity-resolution review → {ER_REVIEW_OUT}")
    print(f"   Human-audit sample → {AUDIT_SAMPLE_OUT}")
    print(f"   LP supervision edges → {LP_SUPERVISION_OUT}")
    print(f"   Application priors → {APPLICATION_PRIORS_OUT}")

if __name__ == "__main__":

    main()
