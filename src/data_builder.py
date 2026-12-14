from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from cti_schema import flatten_scalars

logger = logging.getLogger(__name__)

FEATURE_SCHEMA_VERSION = "cti_features_v4_1_incident_inductive_cutoff_safe"
STRICT_NODE_TYPES = os.getenv("CTI_STRICT_NODE_TYPES", "1") == "1"
TEXT_CACHE_PATH = os.getenv("CTI_BERT_CACHE_PATH", "").strip()

_DYNAMIC_META_FIELDS = {
    "epss_score", "epss_percentile", "kev_listed", "kev_ransomware_use",
    "exploit_available", "exploit_count", "active_exploitation",
    "sighting_count", "sighting_last_seen_ts", "report_count",
}

MODEL_NAME = "ibm-research/CTI-BERT"
BERT_DIM = 768
MAX_TOKENS = 256


NODE_TYPE_LIST = sorted([
    "Malware", "Tool", "Attack-Pattern", "Vulnerability", "Infrastructure",
    "Software", "Intrusion-Set", "Campaign", "Threat-Actor", "Incident",
    "Indicator", "Report", "Observed-Data", "Course-Of-Action", "Identity",
    "Organization", "Sector", "Country", "City", "Note",
    "Data-Component", "Data-Source",
    "IPv4Addr", "IPv6Addr", "DomainName", "Hostname", "Url",
    "EmailAddr", "StixFile", "NetworkTraffic", "AutonomousSystem", "UserAccount",
    "MacAddr", "X509Certificate", "CryptocurrencyWallet",
    "ItemType", "ItemCategory", "Item",
    "KillChainPhase", "AlertSignature",
])
NODE_TYPE_INDEX = {t: i for i, t in enumerate(NODE_TYPE_LIST)}
TYPE_DIM = len(NODE_TYPE_LIST)
STRUCT_DIM = 53
TOTAL_DIM = BERT_DIM + STRUCT_DIM + TYPE_DIM


_MODEL = None
_TOKENIZER = None
_DEVICE = None


def _load_model():
    global _MODEL, _TOKENIZER, _DEVICE
    if _MODEL is None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
        _MODEL = AutoModel.from_pretrained(MODEL_NAME, add_pooling_layer=False).to(_DEVICE).eval()
        if _MODEL.config.hidden_size != BERT_DIM:
            raise RuntimeError(f"{MODEL_NAME} hidden size {_MODEL.config.hidden_size} != {BERT_DIM}")
    return _MODEL, _TOKENIZER, _DEVICE


_ATTACK_VECTOR_ORD = {"NETWORK": 1.0, "ADJACENT": 0.66, "ADJACENT_NETWORK": 0.66,
                      "LOCAL": 0.33, "PHYSICAL": 0.0}
_IMPACT_ORD = {"HIGH": 1.0, "COMPLETE": 1.0, "MEDIUM": 0.66,
               "LOW": 0.5, "PARTIAL": 0.5, "NONE": 0.0}
_PR_ORD = {"NONE": 1.0, "LOW": 0.5, "HIGH": 0.0}
_TS_FLOOR = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
_TS_CEIL = datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp()
_HEX_RE = re.compile(r"^[0-9a-f]{32,128}$", re.IGNORECASE)

NETWORK_IOC = {"ipv4-addr", "ipv6-addr", "domain-name", "hostname", "url", "email-addr",
               "network-traffic", "IPv4Addr", "IPv6Addr", "DomainName", "Hostname",
               "Url", "EmailAddr", "NetworkTraffic"}
FILE_IOC = {"file", "StixFile", "artifact"}
OBSERVABLES = {"IPv4Addr", "IPv6Addr", "DomainName", "Hostname", "Url", "EmailAddr",
               "StixFile", "NetworkTraffic", "AutonomousSystem", "MacAddr",
               "X509Certificate", "CryptocurrencyWallet", "UserAccount"}
LEXICAL_IDENTIFIER_TYPES = {
    "Malware", "Tool", "Intrusion-Set", "Campaign", "Threat-Actor", "Incident", "Attack-Pattern",
    "Vulnerability", "Software", "Sector", "Country", "City", "Organization",
    "AlertSignature", "Course-Of-Action", "Infrastructure", "DomainName", "Hostname",
    "Url", "EmailAddr",
}


def _raw_meta(node: dict) -> dict:
    m = node.get("meta") or node.get("metadata") or {}
    return m if isinstance(m, dict) else {}


def _cutoff_ts(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _meta(node: dict, cutoff_ts: float | str | None = None) -> dict:
    raw = _raw_meta(node)
    cutoff = _cutoff_ts(cutoff_ts)
    if cutoff is None:
        return raw
    out = dict(raw)
    for field in _DYNAMIC_META_FIELDS:
        if field not in out:
            continue
        as_of = _clean_ts(out.get(f"{field}_as_of_ts"), "max")
        if as_of is None or as_of > cutoff:
            out.pop(field, None)
    for field in ("last_seen_ts", "first_reported_ts"):
        ts = _clean_ts(out.get(field), "max")
        if ts is not None and ts > cutoff:
            out.pop(field, None)
    return out


def _textify(v) -> str:
    return " ".join(flatten_scalars(v))


def _num(v, *, mode: str = "max") -> float | None:
    vals = []
    for item in flatten_scalars(v):
        try:
            vals.append(float(item))
        except (TypeError, ValueError):
            pass
    if not vals:
        return None
    return min(vals) if mode == "min" else vals[0] if mode == "first" else max(vals)


def _bool_any(v) -> bool:
    if isinstance(v, bool):
        return v
    for item in flatten_scalars(v):
        if item.strip().lower() in {"1", "true", "yes", "y", "t"}:
            return True
    return False


def _best_ordinal(v, mapping: dict[str, float]) -> float:
    vals = [mapping[k] for k in (x.strip().upper().replace(" ", "_") for x in flatten_scalars(v))
            if k in mapping]
    return max(vals, default=0.0)


def _clean_ts(v, mode: str = "min") -> float | None:
    vals = []
    for item in flatten_scalars(v):
        try:
            t = float(item)
        except (TypeError, ValueError):
            continue
        if _TS_FLOOR < t < _TS_CEIL:
            vals.append(t)
    if not vals:
        return None
    return min(vals) if mode == "min" else max(vals)


def _year_norm(ts: float | None) -> float:
    if ts is None:
        return 0.0
    year = datetime.fromtimestamp(ts, timezone.utc).year
    return min(max((year - 1995) / 35.0, 0.0), 1.0)


def _is_stub(node: dict) -> bool:
    return bool(_meta(node).get("stub")) or not (node.get("name") or node.get("value"))


def _value(node: dict) -> str:
    return _textify(node.get("name") or node.get("value"))


def _labels(node: dict) -> str:
    return _textify(node.get("labels"))


def _indicator_text(node: dict, meta: dict) -> list:
    ioc_types = flatten_scalars(meta.get("ioc_types")) or flatten_scalars(meta.get("main_observable_type"))
    values = [v for v in flatten_scalars(meta.get("ioc_values")) if not _HEX_RE.match(v)]
    parts = [
        "indicator of " + " ".join(t.replace("-", " ") for t in ioc_types) if ioc_types else "indicator",
        " ".join(values[:4]),
        node.get("description"),
        "labels: " + _labels(node) if node.get("labels") else None,
        "observable labels: " + _textify(meta.get("observable_labels")) if meta.get("observable_labels") else None,
        "top level domain " + _textify(meta.get("ioc_tlds")) if meta.get("ioc_tlds") else None,
        "port " + _textify(meta.get("ioc_ports")) if meta.get("ioc_ports") else None,
        "protocol " + _textify(meta.get("ioc_protocols")) if meta.get("ioc_protocols") else None,
        "private internal network address" if _bool_any(meta.get("ioc_private_ip")) else None,
        "hash " + _textify(meta.get("ioc_hash_algos")) if meta.get("ioc_hash_algos") else None,
        _textify(meta.get("kill_chain_stages")),
    ]
    ptype = _textify(meta.get("pattern_type")).lower()
    if ptype and ptype != "stix":
        parts.append(f"{ptype} rule " + _textify(meta.get("pattern"))[:600])
    return parts


def _vulnerability_text(node: dict, meta: dict) -> list:
    products = flatten_scalars(meta.get("cpe_products"))[:12]
    return [
        "vulnerability",
        node.get("name"),
        "weakness " + _textify(meta.get("cwe_ids")) + " " + _textify(meta.get("cwe_names"))
        if meta.get("cwe_ids") else None,
        "affected products " + ", ".join(products) if products else None,
        "severity " + _textify(meta.get("cvss_severity")) if meta.get("cvss_severity") else None,
        "attack vector " + _textify(meta.get("cvss_attack_vector")).lower() if meta.get("cvss_attack_vector") else None,
        "actively exploited in the wild" if _bool_any(meta.get("kev_listed")) else None,
        "known ransomware use" if _bool_any(meta.get("kev_ransomware_use")) else None,
        "public exploit available" if _bool_any(meta.get("exploit_available")) else None,
        _textify(meta.get("exploit_types")),
        node.get("description"),
    ]


def _observable_text(t: str, node: dict, meta: dict) -> list:
    value = _value(node)
    word = {
        "IPv4Addr": "ip address", "IPv6Addr": "ipv6 address", "DomainName": "domain name",
        "Hostname": "hostname", "Url": "url", "EmailAddr": "email address",
        "StixFile": "file", "AutonomousSystem": "autonomous system",
        "X509Certificate": "x509 certificate", "CryptocurrencyWallet": "cryptocurrency wallet",
        "NetworkTraffic": "network traffic", "MacAddr": "mac address",
    }.get(t, t)
    if t == "StixFile" and _HEX_RE.match(value or ""):
        value = ""
    return [
        word, value,
        "top level domain " + _textify(meta.get("tld")) if meta.get("tld") else None,
        "private internal network address" if _bool_any(meta.get("is_private_ip")) else None,
        node.get("description"),
        "labels: " + _labels(node) if node.get("labels") else None,
    ]


def extract_text(node: dict, cutoff_ts: float | str | None = None) -> str:
    if _is_stub(node):
        return ""
    t = node.get("type", "")
    meta = _meta(node, cutoff_ts)
    labels = "labels: " + _labels(node) if node.get("labels") else None

    if t == "Malware":
        parts = ["malware", node.get("name"), _textify(meta.get("aliases")),
                 _textify(meta.get("malware_types")), _textify(meta.get("kill_chain_stages")),
                 labels, node.get("description")]
    elif t == "Tool":
        parts = ["tool", node.get("name"), _textify(meta.get("tool_types")),
                 _textify(meta.get("aliases")), labels, node.get("description")]
    elif t == "Attack-Pattern":
        parts = ["attack pattern", _textify(meta.get("mitre_id")), node.get("name"),
                 "tactics " + _textify(meta.get("mitre_tactics")) if meta.get("mitre_tactics") else None,
                 "kill chain " + _textify(meta.get("kill_chain_stages")) if meta.get("kill_chain_stages") else None,
                 "platforms " + _textify(meta.get("mitre_platforms")) if meta.get("mitre_platforms") else None,
                 node.get("description")]
    elif t == "Vulnerability":
        parts = _vulnerability_text(node, meta)
    elif t == "Indicator":
        parts = _indicator_text(node, meta)
    elif t == "AlertSignature":
        parts = ["alert signature", node.get("name"), _textify(meta.get("seed_key")),
                 _textify(meta.get("cwe"))]
    elif t in ("Intrusion-Set", "Campaign", "Threat-Actor"):
        parts = [t.lower().replace("-", " "), node.get("name"), _textify(meta.get("aliases")),
                 _textify(meta.get("primary_motivation")), _textify(meta.get("threat_actor_types")),
                 _textify(meta.get("objective")), labels, node.get("description")]
    elif t == "Incident":
        parts = ["incident", node.get("name"),
                 "type " + _textify(meta.get("incident_type")) if meta.get("incident_type") else None,
                 "severity " + _textify(meta.get("severity")) if meta.get("severity") else None,
                 "objective " + _textify(meta.get("objective")) if meta.get("objective") else None,
                 _textify(meta.get("aliases")), labels, node.get("description")]
    elif t == "Infrastructure":
        parts = ["infrastructure", node.get("name"), _textify(meta.get("infrastructure_types")),
                 labels, node.get("description")]
    elif t == "Software":
        parts = ["software", _textify(meta.get("vendor")), node.get("name"),
                 _textify(meta.get("version")), _textify(meta.get("cpe"))]
    elif t in OBSERVABLES:
        parts = _observable_text(t, node, meta)
    else:
        parts = [t.lower().replace("-", " "), node.get("name"), labels, node.get("description")]

    return " ".join(p for p in (_textify(x) for x in parts) if p).strip()


def text_quality(node: dict, cutoff_ts: float | str | None = None) -> float:
    if _is_stub(node):
        return 0.0
    meta = _meta(node, cutoff_ts)
    rich = bool(
        (_textify(node.get("description")).strip() and len(_textify(node.get("description"))) > 20)
        or node.get("labels") or meta.get("observable_labels") or meta.get("cwe_ids")
        or meta.get("cpe_products") or meta.get("aliases") or meta.get("kill_chain_stages")
        or meta.get("ioc_ports") or meta.get("mitre_id")
    )
    return 1.0 if rich else 0.5


def embedding_usable(node: dict, cutoff_ts: float | str | None = None) -> tuple[bool, str]:
    q = text_quality(node, cutoff_ts)
    if q == 0.0:
        return False, "no_payload"
    if q == 1.0:
        return True, "rich_text"
    t = node.get("type", "")
    if t in LEXICAL_IDENTIFIER_TYPES and len(_value(node)) >= 3:
        return True, "lexical_identifier"
    if _bool_any(_meta(node, cutoff_ts).get("is_private_ip")) or _bool_any(_meta(node, cutoff_ts).get("ioc_private_ip")):
        return False, "private_ip_identifier_only"
    return False, "identifier_only"


def _single_category(v, aliases: dict[str, str] | None = None) -> str | None:
    vals = flatten_scalars(v)
    if not vals:
        return None
    x = vals[0].strip().upper().replace(" ", "_")
    return (aliases or {}).get(x, x)


def _set_onehot(s: np.ndarray, start: int, categories: tuple[str, ...], value: str | None) -> None:
    target = value if value in categories[:-1] else categories[-1]
    s[start + categories.index(target)] = 1.0


def structured_features(node: dict, cutoff_ts: float | str | None = None) -> np.ndarray:
    s = np.zeros(STRUCT_DIM, dtype=np.float32)
    meta = _meta(node, cutoff_ts)
    t = node.get("type", "")

    _set_onehot(s, 0, ("LOW", "HIGH", "MISSING"),
                _single_category(meta.get("cvss_attack_complexity")))
    _set_onehot(s, 3, ("NONE", "LOW", "HIGH", "MISSING"),
                _single_category(meta.get("cvss_privileges_required")))
    _set_onehot(s, 7, ("NONE", "REQUIRED", "PASSIVE", "ACTIVE", "MISSING"),
                _single_category(meta.get("cvss_user_interaction"), {"R": "REQUIRED", "N": "NONE"}))
    _set_onehot(s, 12, ("UNCHANGED", "CHANGED", "MISSING"),
                _single_category(meta.get("cvss_scope")))
    _set_onehot(s, 15, ("NETWORK", "ADJACENT", "LOCAL", "PHYSICAL", "MISSING"),
                _single_category(meta.get("cvss_attack_vector"), {"ADJACENT_NETWORK": "ADJACENT"}))

    for base, field in ((20, "cvss_confidentiality"), (22, "cvss_integrity"),
                        (24, "cvss_availability")):
        raw = flatten_scalars(meta.get(field))
        if raw:
            s[base] = _best_ordinal(raw, _IMPACT_ORD)
        else:
            s[base + 1] = 1.0

    s[26] = 1.0 if (meta.get("cpe_products") or meta.get("cpe") or
                     (t == "Software" and meta.get("vendor"))) else 0.0
    ioc_types = set(flatten_scalars(meta.get("ioc_types"))) | set(flatten_scalars(meta.get("observable_types")))
    ioc_types |= {t}
    s[27] = 1.0 if ioc_types & NETWORK_IOC else 0.0
    s[28] = 1.0 if ioc_types & FILE_IOC or meta.get("ioc_hash_algos") else 0.0
    s[29] = text_quality(node, cutoff_ts)
    desc = _textify(node.get("description"))
    s[30] = 1.0 if len(desc.strip()) > 20 else 0.0

    conf = _num(node.get("confidence"))
    if conf is not None:
        s[31] = min(max(conf / 100.0, 0.0), 1.0); s[32] = 1.0
    s[33] = 1.0 if _bool_any(meta.get("kev_listed")) else 0.0
    s[34] = 1.0 if _bool_any(meta.get("exploit_available")) else 0.0

    cvss = _num(meta.get("cvss_score"))
    if cvss is not None:
        s[35] = min(max(cvss / 10.0, 0.0), 1.0); s[36] = 1.0

    epss = _num(meta.get("epss_score"))
    epss_p = _num(meta.get("epss_percentile"))
    if epss is not None:
        s[37] = min(max(epss, 0.0), 1.0)
    if epss_p is not None:
        s[38] = min(max(epss_p, 0.0), 1.0)
    if epss is not None or epss_p is not None:
        s[39] = 1.0

    s[40] = 1.0 if _bool_any(meta.get("kev_ransomware_use")) else 0.0
    ec = _num(meta.get("exploit_count"))
    if ec is not None:
        s[41] = min(math.log1p(max(ec, 0.0)) / math.log1p(50), 1.0); s[42] = 1.0

    score = _num(meta.get("score"))
    if score is not None:
        s[43] = min(max(score / 100.0, 0.0), 1.0); s[44] = 1.0

    vf = _clean_ts(meta.get("valid_from_ts"), "min")
    vu = _clean_ts(meta.get("valid_until_ts"), "max")
    if vf is not None and vu is not None and vu > vf:
        s[45] = min(math.log1p((vu - vf) / 86400.0) / math.log1p(3650), 1.0); s[46] = 1.0

    first = [_clean_ts(meta.get(k), "min") for k in
             ("published_ts", "nvd_published_ts", "valid_from_ts", "first_seen_ts",
              "stix_created_ts", "first_reported_ts")]
    first = [x for x in first if x is not None]
    if first:
        s[47] = _year_norm(min(first)); s[48] = 1.0
    last = [_clean_ts(meta.get(k), "max") for k in ("last_seen_ts", "valid_until_ts")]
    last = [x for x in last if x is not None]
    if last:
        s[49] = _year_norm(max(last)); s[50] = 1.0

    s[51] = 1.0 if (_bool_any(meta.get("is_private_ip")) or _bool_any(meta.get("ioc_private_ip"))) else 0.0
    s[52] = 1.0 if _is_stub(node) else 0.0
    return s


def build_type_onehot(node: dict, strict: bool | None = None) -> np.ndarray:
    vec = np.zeros(TYPE_DIM, dtype=np.float32)
    ntype = node.get("type", "")
    idx = NODE_TYPE_INDEX.get(ntype)
    if idx is None:
        should_raise = STRICT_NODE_TYPES if strict is None else strict
        if should_raise:
            raise ValueError(
                f"Unknown node type {ntype!r} for feature schema {FEATURE_SCHEMA_VERSION}; "
                "add it to NODE_TYPE_LIST or set CTI_STRICT_NODE_TYPES=0 explicitly."
            )
        logger.warning("Unknown node type %r -> zero type vector", ntype)
        return vec
    vec[idx] = 1.0
    return vec


def _text_cache_key(text: str) -> str:
    normalized = " ".join((text or "").split())
    payload = f"{FEATURE_SCHEMA_VERSION}\0{MODEL_NAME}\0{MAX_TOKENS}\0{normalized}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_connect():
    if not TEXT_CACHE_PATH:
        return None
    path = Path(TEXT_CACHE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS text_embeddings "
        "(cache_key TEXT PRIMARY KEY, dim INTEGER NOT NULL, vector BLOB NOT NULL)"
    )
    return conn


def _cache_get_many(conn, keys: list[str]) -> dict[str, np.ndarray]:
    if conn is None or not keys:
        return {}
    out: dict[str, np.ndarray] = {}
    for start in range(0, len(keys), 500):
        chunk = keys[start:start + 500]
        q = ",".join("?" for _ in chunk)
        for key, dim, blob in conn.execute(
            f"SELECT cache_key, dim, vector FROM text_embeddings WHERE cache_key IN ({q})", chunk
        ):
            arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            if dim == BERT_DIM and arr.size == BERT_DIM:
                out[key] = arr
    return out


def _cache_put_many(conn, items: list[tuple[str, np.ndarray]]) -> None:
    if conn is None or not items:
        return
    rows = [(k, BERT_DIM, np.asarray(v, dtype=np.float16).tobytes()) for k, v in items]
    conn.executemany(
        "INSERT OR REPLACE INTO text_embeddings(cache_key, dim, vector) VALUES (?, ?, ?)", rows
    )
    conn.commit()


def embed_texts_batch(texts: list[str], batch_size: int = 128) -> np.ndarray:
    import torch

    out = np.zeros((len(texts), BERT_DIM), dtype=np.float32)
    todo = [(i, t, _text_cache_key(t)) for i, t in enumerate(texts) if t and t.strip()]
    if not todo:
        return out

    conn = _cache_connect()
    try:
        cached = _cache_get_many(conn, [k for _, _, k in todo])
        remaining = []
        for i, text, key in todo:
            vec = cached.get(key)
            if vec is not None:
                out[i] = vec
            else:
                remaining.append((i, text, key))
        if not remaining:
            return out

        model, tokenizer, device = _load_model()
        remaining.sort(key=lambda x: len(x[1]))
        use_amp = device.type == "cuda"
        cache_rows: list[tuple[str, np.ndarray]] = []
        with torch.no_grad():
            for start in range(0, len(remaining), batch_size):
                batch = remaining[start:start + batch_size]
                idx = [x[0] for x in batch]
                txts = [x[1] for x in batch]
                keys = [x[2] for x in batch]
                inputs = tokenizer(txts, truncation=True, padding=True,
                                   max_length=MAX_TOKENS, return_tensors="pt").to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    hidden = model(**inputs).last_hidden_state
                hidden = hidden.float()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                arr = pooled.cpu().numpy().astype(np.float32, copy=False)
                out[idx] = arr
                cache_rows.extend((k, arr[j]) for j, k in enumerate(keys))
                if conn is not None and len(cache_rows) >= 2048:
                    _cache_put_many(conn, cache_rows)
                    cache_rows.clear()
        _cache_put_many(conn, cache_rows)
        return out
    finally:
        if conn is not None:
            conn.close()


def feature_fingerprint(node: dict, cutoff_ts: float | str | None = None) -> str:
    payload = {
        "schema": FEATURE_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "text": extract_text(node, cutoff_ts),
        "structured": structured_features(node, cutoff_ts).tolist(),
        "type": node.get("type"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_structural_lookup(nodes_by_type, edges=None, *, include_topology: bool = False):
    if include_topology:
        raise ValueError("topology node features are disabled by design")
    return {}


def build_node_features_batch(
    nodes: list[dict],
    batch_size: int = 128,
    structural_lookup: Optional[dict] = None,
    cutoff_ts: float | str | None = None,
    strict_types: bool | None = None,
) -> np.ndarray:
    n = len(nodes)
    text_emb = embed_texts_batch([extract_text(nd, cutoff_ts) for nd in nodes], batch_size)
    struct_emb = np.zeros((n, STRUCT_DIM), dtype=np.float32)
    type_emb = np.zeros((n, TYPE_DIM), dtype=np.float32)
    for i, nd in enumerate(nodes):
        struct_emb[i] = structured_features(nd, cutoff_ts)
        type_emb[i] = build_type_onehot(nd, strict=strict_types)
    return np.concatenate([text_emb, struct_emb, type_emb], axis=1)


def build_node_features_single(
    node: dict,
    structural_lookup: Optional[dict] = None,
    cutoff_ts: float | str | None = None,
    strict_types: bool | None = None,
) -> np.ndarray:
    return build_node_features_batch(
        [node], batch_size=1, cutoff_ts=cutoff_ts, strict_types=strict_types
    )


STRUCT_SLOT_NAMES = [
    "cvss_ac_low",
    "cvss_ac_high",
    "cvss_ac_missing",
    "cvss_pr_none",
    "cvss_pr_low",
    "cvss_pr_high",
    "cvss_pr_missing",
    "cvss_ui_none",
    "cvss_ui_required",
    "cvss_ui_passive",
    "cvss_ui_active",
    "cvss_ui_missing",
    "cvss_scope_unchanged",
    "cvss_scope_changed",
    "cvss_scope_missing",
    "cvss_av_network",
    "cvss_av_adjacent",
    "cvss_av_local",
    "cvss_av_physical",
    "cvss_av_missing",
    "cvss_conf_impact",
    "cvss_conf_missing",
    "cvss_integ_impact",
    "cvss_integ_missing",
    "cvss_avail_impact",
    "cvss_avail_missing",
    "vendor_product_known",
    "ioc_network",
    "ioc_file",
    "text_quality",
    "has_description",
    "confidence_norm",
    "has_confidence",
    "kev_flag",
    "exploit_available",
    "cvss_score_norm",
    "has_cvss_score",
    "epss_score",
    "epss_percentile",
    "has_epss",
    "kev_ransomware",
    "exploit_count_norm",
    "has_exploit_count",
    "score_norm",
    "has_score",
    "validity_window",
    "has_validity_window",
    "first_known_year",
    "has_first_known_time",
    "last_seen_year",
    "has_last_seen_time",
    "is_private_ip",
    "is_stub",
]
assert len(STRUCT_SLOT_NAMES) == STRUCT_DIM


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(
        description="Build features_by_type/*.npy + *.ids.json from graph_nodes.json."
    )
    ap.add_argument("--nodes", default="data/graph_nodes.json", help="path to graph_nodes.json")
    ap.add_argument("--out",   default="data/features_by_type", help="output directory")
    ap.add_argument("--batch", type=int, default=128, help="CTI-BERT batch size")
    ap.add_argument("--types", nargs="*", help="only rebuild these node types (all if omitted)")
    args = ap.parse_args()

    import json
    from pathlib import Path

    nodes_path = Path(args.nodes)
    out_dir    = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {nodes_path} …")
    nodes_by_type: dict = json.loads(nodes_path.read_text())

    requested = set(args.types) if args.types else set(nodes_by_type)
    skipped: list[str] = []

    for t, nodes_dict in sorted(nodes_by_type.items()):
        if t not in requested:
            continue
        ids   = list(nodes_dict.keys())
        nodes = list(nodes_dict.values())
        if not nodes:
            skipped.append(t); continue

        t0 = time.time()
        print(f"  [{t}] {len(nodes):,} nodes …", flush=True)
        try:
            feats = build_node_features_batch(nodes, batch_size=args.batch)
        except Exception as exc:
            print(f"    ⚠️  {t} failed: {exc} — skipped")
            skipped.append(t)
            continue

        np.save(out_dir / f"{t}.npy", feats)
        (out_dir / f"{t}.ids.json").write_text(json.dumps(ids))
        print(f"    saved {feats.shape}  ({time.time()-t0:.1f}s)")

    if skipped:
        print(f"\n⚠️  Skipped: {', '.join(skipped)}")
    print(f"\n✅  Feature schema: {FEATURE_SCHEMA_VERSION}  dim={TOTAL_DIM}")
