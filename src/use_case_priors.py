#!/usr/bin/env python3

import re

SIGNATURE_SEEDS: dict[str, dict] = {
    "sqli": {
        "name": "SQL Injection",
        "match": [
            r"sql\s*injection",
            r"\bsqli\b",
            r"union\s+select",
            r"or\s+1\s*=\s*1",
        ],
        "attack_patterns": ["T1190"],
        "cwe": ["CWE-89"],
    },
    "udp_scan": {
        "name": "UDP Port Scan",
        "match": [
            r"udp\s*scan",
            r"udp\s*port\s*scan",
        ],
        "attack_patterns": ["T1046", "T1595.001"],
        "cwe": [],
    },
    "tcp_scan": {
        "name": "TCP Port Scan",
        "match": [
            r"tcp\s*scan",
            r"tcp\s*port\s*scan",
            r"port\s*scan",
            r"syn\s*scan",
        ],
        "attack_patterns": ["T1046", "T1595.001", "T1595.002"],
        "cwe": [],
    },
}

_COMPILED: dict[str, list[re.Pattern]] = {
    key: [re.compile(p, re.IGNORECASE) for p in cfg["match"]]
    for key, cfg in SIGNATURE_SEEDS.items()
}


def match(text: str) -> list[str]:
    if not text:
        return []
    hits = []
    for key, patterns in _COMPILED.items():
        if any(p.search(text) for p in patterns):
            hits.append(key)
    return hits


def signature_node_id(key: str) -> str:
    return f"signature--{key}"
