#!/usr/bin/env python3

from __future__ import annotations

import ipaddress
import re


TYPE_NORM: dict[str, str] = {
    "malware": "Malware",
    "attack-pattern": "Attack-Pattern",
    "attackpattern": "Attack-Pattern",
    "intrusion-set": "Intrusion-Set",
    "intrusionset": "Intrusion-Set",
    "campaign": "Campaign",
    "tool": "Tool",
    "vulnerability": "Vulnerability",
    "indicator": "Indicator",
    "report": "Report",
    "course-of-action": "Course-Of-Action",
    "courseofaction": "Course-Of-Action",
    "infrastructure": "Infrastructure",
    "threat-actor": "Threat-Actor",
    "threat-actor-group": "Threat-Actor",
    "threatactor": "Threat-Actor",
    "software": "Software",
    "identity": "Identity",
    "organization": "Organization",
    "sector": "Sector",
    "country": "Country",
    "city": "City",
    "note": "Note",
    "incident": "Incident",
    "data-component": "Data-Component",
    "data-source": "Data-Source",
    "observed-data": "Observed-Data",
    "observeddata": "Observed-Data",
    "alertsignature": "AlertSignature",
    "ipv4-addr": "IPv4Addr", "ipv4addr": "IPv4Addr",
    "ipv6-addr": "IPv6Addr", "ipv6addr": "IPv6Addr",
    "domain-name": "DomainName", "domainname": "DomainName",
    "url": "Url",
    "hostname": "Hostname",
    "email-addr": "EmailAddr", "emailaddr": "EmailAddr",
    "stixfile": "StixFile", "file": "StixFile",
    "x509-certificate": "X509Certificate", "x509certificate": "X509Certificate",
    "network-traffic": "NetworkTraffic", "networktraffic": "NetworkTraffic",
    "autonomous-system": "AutonomousSystem", "autonomoussystem": "AutonomousSystem",
    "mac-addr": "MacAddr", "macaddr": "MacAddr",
    "cryptocurrency-wallet": "CryptocurrencyWallet",
    "cryptocurrencywallet": "CryptocurrencyWallet",
    "user-account": "UserAccount", "useraccount": "UserAccount",
    "ip": "IPv4Addr", "ipv4": "IPv4Addr", "ipv6": "IPv6Addr",
    "domain": "DomainName", "fqdn": "DomainName",
    "hash": "StixFile", "md5": "StixFile", "sha1": "StixFile",
    "sha256": "StixFile", "filename": "StixFile",
    "asn": "AutonomousSystem",
}


def norm_type(raw: str | None) -> str:
    if not raw:
        return "Unknown"
    return TYPE_NORM.get(str(raw).lower(), raw)


OBSERVABLE_TYPES = frozenset({
    "IPv4Addr", "IPv6Addr", "DomainName", "Hostname", "Url", "EmailAddr",
    "StixFile", "NetworkTraffic", "AutonomousSystem", "X509Certificate",
    "MacAddr", "CryptocurrencyWallet", "UserAccount",
})


LP_RELATIONS: frozenset[tuple[str, str, str]] = frozenset({
    ("Indicator", "indicates", "Malware"),
    ("Indicator", "indicates", "Intrusion-Set"),
    ("Indicator", "indicates", "Attack-Pattern"),
    ("Malware", "uses", "Attack-Pattern"),
    ("Malware", "targets", "Vulnerability"),
    ("Malware", "targets", "Sector"),
    ("Malware", "targets", "Country"),
    ("Tool", "uses", "Attack-Pattern"),
    ("Campaign", "uses", "Attack-Pattern"),
    ("Campaign", "attributed-to", "Intrusion-Set"),
    ("Attack-Pattern", "targets", "Vulnerability"),
    ("Intrusion-Set", "uses", "Malware"),
    ("Intrusion-Set", "uses", "Attack-Pattern"),
    ("Intrusion-Set", "uses", "Tool"),
    ("Intrusion-Set", "targets", "Vulnerability"),
    ("Intrusion-Set", "targets", "Sector"),
    ("Intrusion-Set", "targets", "Country"),
    ("Course-Of-Action", "mitigates", "Attack-Pattern"),
    ("Course-Of-Action", "mitigates", "Vulnerability"),
    ("AlertSignature", "indicates", "Attack-Pattern"),
})

MP_ONLY_RELATIONS: frozenset[tuple[str, str, str]] = frozenset({
    ("Indicator", "based-on", "IPv4Addr"),
    ("Indicator", "based-on", "IPv6Addr"),
    ("Indicator", "based-on", "DomainName"),
    ("Indicator", "based-on", "Hostname"),
    ("Indicator", "based-on", "Url"),
    ("Indicator", "based-on", "StixFile"),
    ("Indicator", "based-on", "EmailAddr"),
    ("Indicator", "based-on", "CryptocurrencyWallet"),
    ("StixFile", "related-to", "Indicator"),
    ("DomainName", "resolves-to", "IPv4Addr"),
    ("Hostname", "resolves-to", "IPv4Addr"),
    ("IPv4Addr", "belongs-to", "AutonomousSystem"),
    ("IPv4Addr", "related-to", "DomainName"),
    ("IPv4Addr", "related-to", "Hostname"),
    ("IPv4Addr", "related-to", "Vulnerability"),
    ("IPv4Addr", "located-at", "Country"),
    ("Software", "has", "Vulnerability"),
    ("Attack-Pattern", "subtechnique-of", "Attack-Pattern"),
    ("Intrusion-Set", "originates-from", "Country"),
    ("Campaign", "attributed-to", "Threat-Actor"),
    ("Malware", "related-to", "Malware"),
    ("Malware", "related-to", "Vulnerability"),
    ("Attack-Pattern", "targets", "Software"),
})

EVIDENCE_TYPES = frozenset({
    "Indicator", "Malware", "Infrastructure", "Tool", "AlertSignature",
}) | OBSERVABLE_TYPES


def reverse_et(et: tuple[str, str, str]) -> tuple[str, str, str]:
    s, r, d = et
    return (d, f"rev_{r}", s)


def et_key(et: tuple[str, str, str]) -> str:
    return "|".join(et)


def et_from_key(key: str) -> tuple[str, str, str]:
    parts = key.split("|")
    if len(parts) != 3:
        raise ValueError(f"bad relation key {key!r}")
    return tuple(parts)


AP_VULN_ALLOWED_TECHNIQUE_IDS: frozenset[str] = frozenset({
    "T1190",
    "T1133",
    "T1203",
    "T1068",
    "T1210",
    "T1211",
    "T1212",
    "T1195",
})

AP_STAGE_AV_INCOMPATIBLE: dict[str, frozenset[str]] = {
    "lateral-movement": frozenset({"LOCAL", "PHYSICAL"}),
    "initial-access": frozenset({"PHYSICAL"}),
}

_MITRE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)


def flatten_scalars(v) -> list[str]:
    out: list[str] = []
    if v is None:
        return out
    if isinstance(v, dict):
        for x in v.values():
            out.extend(flatten_scalars(x))
        return out
    if isinstance(v, (list, tuple, set, frozenset)):
        for x in v:
            out.extend(flatten_scalars(x))
        return out
    s = str(v).strip()
    if s and s.lower() not in {"none", "null", "nan"}:
        out.append(s)
    return out


def meta_values(node: dict, *fields: str) -> list[str]:
    meta = node.get("meta") or {}
    vals: list[str] = []
    for f in fields:
        vals.extend(flatten_scalars(node.get(f)))
        if isinstance(meta, dict):
            vals.extend(flatten_scalars(meta.get(f)))
    return vals


def base_mitre_ids(node: dict) -> set[str]:
    ids: set[str] = set()
    for raw in meta_values(node, "mitre_id", "x_mitre_id", "external_id", "name"):
        for m in _MITRE_RE.findall(raw.upper()):
            ids.add(m.split(".")[0])
    return ids


def ap_vuln_eligible(ap_node: dict) -> bool:
    return bool(base_mitre_ids(ap_node) & AP_VULN_ALLOWED_TECHNIQUE_IDS)


def cves_in_text(values) -> set[str]:
    out: set[str] = set()
    for s in flatten_scalars(values):
        out.update(m.upper() for m in _CVE_RE.findall(s))
    return out


def is_private_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(str(value).split("/")[0].strip())
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local


STIX_SRO_WHITELIST: frozenset[tuple[str, str, str]] = frozenset({
    ("Indicator", "indicates", "Malware"),
    ("Indicator", "indicates", "Intrusion-Set"),
    ("Indicator", "indicates", "Attack-Pattern"),
    ("Indicator", "indicates", "Tool"),
    ("Indicator", "indicates", "Campaign"),
    ("Malware", "uses", "Attack-Pattern"),
    ("Malware", "targets", "Vulnerability"),
    ("Malware", "targets", "Sector"),
    ("Malware", "targets", "Country"),
    ("Intrusion-Set", "uses", "Malware"),
    ("Intrusion-Set", "uses", "Attack-Pattern"),
    ("Intrusion-Set", "uses", "Tool"),
    ("Intrusion-Set", "targets", "Country"),
    ("Intrusion-Set", "targets", "Sector"),
    ("Intrusion-Set", "targets", "Vulnerability"),
    ("Campaign", "uses", "Attack-Pattern"),
    ("Campaign", "uses", "Malware"),
    ("Campaign", "uses", "Tool"),
    ("Campaign", "attributed-to", "Intrusion-Set"),
    ("Campaign", "targets", "Vulnerability"),
    ("Tool", "uses", "Attack-Pattern"),
    ("Attack-Pattern", "targets", "Vulnerability"),
    ("Course-Of-Action", "mitigates", "Attack-Pattern"),
    ("Course-Of-Action", "mitigates", "Vulnerability"),
})


def is_valid_stix_sro(src_type: str, rel: str, dst_type: str) -> bool:
    if rel.startswith("rev_"):
        return False
    return (src_type, rel, dst_type) in STIX_SRO_WHITELIST


STIX_TYPE_MAP: dict[str, str] = {
    "Malware": "malware", "Attack-Pattern": "attack-pattern",
    "Intrusion-Set": "intrusion-set", "Campaign": "campaign", "Tool": "tool",
    "Vulnerability": "vulnerability", "Indicator": "indicator", "Report": "report",
    "Course-Of-Action": "course-of-action", "Infrastructure": "infrastructure",
    "Threat-Actor": "threat-actor", "Software": "software",
    "IPv4Addr": "ipv4-addr", "IPv6Addr": "ipv6-addr", "DomainName": "domain-name",
    "Url": "url", "Hostname": "hostname", "EmailAddr": "email-addr",
    "StixFile": "file", "NetworkTraffic": "network-traffic",
    "AutonomousSystem": "autonomous-system", "Observed-Data": "observed-data",
    "X509Certificate": "x509-certificate", "Organization": "identity",
    "Sector": "identity", "Country": "location", "City": "location",
}


def to_stix_type(internal_type: str) -> str:
    return STIX_TYPE_MAP.get(internal_type, internal_type.lower().replace("_", "-"))
