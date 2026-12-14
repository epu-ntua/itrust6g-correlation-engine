#!/usr/bin/env python3

import csv
import gzip
import io
import re
import time
import uuid
from datetime import datetime, timezone

import requests

MAX_RETRIES = 3
RETRY_DELAY = 5
TIMEOUT = 60

CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)

_ID_NAMESPACE = uuid.UUID("6f6e1e2a-8c1a-4b2a-9b0a-1234567890ab")


def _synthetic_id(stix_type: str, value: str) -> str:
    return f"{stix_type}--{uuid.uuid5(_ID_NAMESPACE, f'{stix_type}:{value.lower()}')}"


def _get(url: str, label: str, **kwargs) -> requests.Response:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT, **kwargs)
            r.raise_for_status()
            return r
        except Exception as e:
            print(f"  ⚠️  [{label}] attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
    raise RuntimeError(f"❌ [{label}] failed after {MAX_RETRIES} retries")


def _post(url: str, label: str, **kwargs) -> requests.Response:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(url, timeout=TIMEOUT, **kwargs)
            r.raise_for_status()
            return r
        except Exception as e:
            print(f"  ⚠️  [{label}] attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
    raise RuntimeError(f"❌ [{label}] failed after {MAX_RETRIES} retries")


def parse_ts(v) -> float | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"


def fetch_cisa_kev() -> dict:
    print("\n\U0001f4e5 Fetching CISA KEV...")
    r = _get(KEV_URL, "CISA_KEV")
    data = r.json()

    patches = {}
    for entry in data.get("vulnerabilities", []):
        cve_id = (entry.get("cveID") or "").upper()
        if not CVE_RE.fullmatch(cve_id):
            continue
        patches[cve_id] = {
            "kev_listed": True,
            "kev_date_added": entry.get("dateAdded"),
            "kev_action_due": entry.get("dueDate"),
            "kev_ransomware_use": entry.get("knownRansomwareCampaignUse") == "Known",
            "kev_vulnerability_name": entry.get("vulnerabilityName"),
            "source_kev": True,
        }
    print(f"  ✅ CISA KEV: {len(patches):,} CVEs")
    return patches


EPSS_URL = "https://epss.cyentia.com/epss_scores-current.csv.gz"


def fetch_epss() -> dict:
    print("\n\U0001f4e5 Fetching FIRST.org EPSS...")
    r = _get(EPSS_URL, "EPSS")
    text = gzip.decompress(r.content).decode("utf-8")

    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))

    patches = {}
    for row in reader:
        cve_id = (row.get("cve") or "").upper()
        if not CVE_RE.fullmatch(cve_id):
            continue
        try:
            patches[cve_id] = {
                "epss_score":      float(row["epss"]),
                "epss_percentile": float(row["percentile"]),
                "source_epss":     True,
            }
        except (KeyError, ValueError, TypeError):
            continue
    print(f"  ✅ EPSS: {len(patches):,} CVEs")
    return patches


EXPLOITDB_CSV_URL = "https://gitlab.com/exploit-database/exploitdb/-/raw/main/files_exploits.csv"


def fetch_exploitdb() -> dict:
    print("\n\U0001f4e5 Fetching Exploit-DB index...")
    r = _get(EXPLOITDB_CSV_URL, "EXPLOITDB")
    reader = csv.DictReader(io.StringIO(r.text))

    per_cve: dict[str, dict] = {}
    for row in reader:
        codes = row.get("codes") or ""
        cves = {c.upper() for c in CVE_RE.findall(codes)}
        if not cves:
            continue
        etype = (row.get("type") or "").strip().lower()
        for cve_id in cves:
            bucket = per_cve.setdefault(cve_id, {"count": 0, "types": set()})
            bucket["count"] += 1
            if etype:
                bucket["types"].add(etype)

    patches = {
        cve_id: {
            "exploit_available": True,
            "exploit_count": b["count"],
            "exploit_types": sorted(b["types"]),
            "source_exploitdb": True,
        }
        for cve_id, b in per_cve.items()
    }
    print(f"  ✅ Exploit-DB: {len(patches):,} CVEs with public exploits")
    return patches


MITRE_ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre/cti/master/"
    "enterprise-attack/enterprise-attack.json"
)


def _mitre_id(stix_obj: dict) -> str | None:
    for ref in stix_obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id")
    return None


def fetch_mitre_attack_stix(known_mitre_ids: set) -> tuple:
    print("\n\U0001f4e5 Fetching MITRE ATT&CK STIX corpus...")
    r = _get(MITRE_ATTACK_URL, "MITRE_ATTACK")
    bundle = r.json()
    objects = bundle.get("objects", [])

    ap_patches: dict[str, dict] = {}
    new_aps: list[dict] = []

    for obj in objects:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        mid = _mitre_id(obj)
        if not mid:
            continue

        tactics = [
            kc["phase_name"] for kc in obj.get("kill_chain_phases", [])
            if kc.get("kill_chain_name") == "mitre-attack"
        ]
        patch = {
            "mitre_data_sources": obj.get("x_mitre_data_sources", []),
            "mitre_defense_bypassed": obj.get("x_mitre_defense_bypassed", []),
            "mitre_tactics": tactics,
            "source_mitre_stix": True,
        }

        if mid in known_mitre_ids:
            ap_patches[mid] = patch
        else:
            new_aps.append({
                "id": _synthetic_id("attack-pattern", mid),
                "type": "Attack-Pattern",
                "name": obj.get("name"),
                "description": obj.get("description"),
                "aliases": [],
                "mitre_id": mid,
                "mitre_platforms": obj.get("x_mitre_platforms", []),
                "mitre_permissions_required": obj.get("x_mitre_permissions_required", []),
                "mitre_detection": obj.get("x_mitre_detection"),
                "is_subtechnique": obj.get("x_mitre_is_subtechnique", False),
                "confidence": None,
                "created_ts": parse_ts(obj.get("created")),
                "modified_ts": parse_ts(obj.get("modified")),
                "kill_chain": [{"phase": t, "chain": "mitre-attack"} for t in tactics],
                "labels": [],
                "tlp": None,
                "external_refs": [f"https://attack.mitre.org/techniques/{mid.replace('.', '/')}/"],
                **patch,
            })

    print(f"  ✅ MITRE ATT&CK: {len(ap_patches):,} patched, {len(new_aps):,} new techniques")
    return ap_patches, new_aps


THREATFOX_URL = "https://threatfox-api.abuse.ch/api/v1/"

_THREATFOX_TYPE_MAP = {
    "ip:port": "IPv4Addr",
    "ip": "IPv4Addr",
    "domain": "DomainName",
    "url": "Url",
    "md5_hash": "StixFile",
    "sha1_hash": "StixFile",
    "sha256_hash": "StixFile",
}


def fetch_threatfox_iocs(days: int = 7, api_key: str | None = None) -> list:
    if not api_key:
        print("\n⏭  Skipping ThreatFox — set THREATFOX_API_KEY "
              "(free, https://auth.abuse.ch/) to enable")
        return []

    print(f"\n\U0001f4e5 Fetching ThreatFox IOCs (last {days}d)...")
    r = _post(THREATFOX_URL, "THREATFOX",
              json={"query": "get_iocs", "days": days},
              headers={"Auth-Key": api_key})
    data = r.json()
    if data.get("query_status") != "ok":
        print(f"  ⚠️  ThreatFox query_status={data.get('query_status')!r} — skipping")
        return []

    nodes = []
    for ioc in data.get("data", []):
        ioc_type = ioc.get("ioc_type")
        node_type = _THREATFOX_TYPE_MAP.get(ioc_type)
        if not node_type:
            continue

        value = ioc.get("ioc") or ""
        if node_type == "IPv4Addr" and ":" in value:
            value = value.split(":", 1)[0]

        nodes.append({
            "id": _synthetic_id(node_type.lower(), value),
            "type": node_type,
            "value": value,
            "score": ioc.get("confidence_level"),
            "labels": ioc.get("tags") or [],
            "malware_family": ioc.get("malware_printable"),
            "threat_type": ioc.get("threat_type"),
            "first_seen_ts": parse_ts(ioc.get("first_seen")),
            "last_seen_ts": parse_ts(ioc.get("last_seen")),
            "source": "threatfox",
        })

    print(f"  ✅ ThreatFox: {len(nodes):,} IOCs")
    return nodes


OTX_BASE = "https://otx.alienvault.com/api/v1"

OTX_TAGS = ["sql injection", "port scan", "network scan", "iot", "camera", "nvr"]

_OTX_INDICATOR_TYPE_MAP = {
    "IPv4": "IPv4Addr",
    "IPv6": "IPv6Addr",
    "domain": "DomainName",
    "hostname": "Hostname",
    "URL": "Url",
    "FileHash-MD5": "StixFile",
    "FileHash-SHA1": "StixFile",
    "FileHash-SHA256": "StixFile",
}


def fetch_otx_pulses(api_key: str, tags: list = None, pulses_per_tag: int = 20) -> list:
    tags = tags or OTX_TAGS
    headers = {"X-OTX-API-KEY": api_key}
    nodes = []
    seen_pulse_ids: set[str] = set()

    print(f"\n\U0001f4e5 Fetching AlienVault OTX pulses for tags: {tags}...")
    for tag in tags:
        try:
            r = _get(f"{OTX_BASE}/search/pulses", "OTX_SEARCH",
                     headers=headers, params={"q": tag, "limit": pulses_per_tag})
        except RuntimeError as e:
            print(f"  ⚠️  OTX search failed for tag={tag!r}: {e}")
            continue

        for pulse in r.json().get("results", []):
            pulse_id = pulse.get("id")
            if not pulse_id or pulse_id in seen_pulse_ids:
                continue
            seen_pulse_ids.add(pulse_id)

            try:
                pr = _get(f"{OTX_BASE}/pulses/{pulse_id}/indicators", "OTX_INDICATORS",
                          headers=headers)
            except RuntimeError as e:
                print(f"  ⚠️  OTX indicators failed for pulse={pulse_id}: {e}")
                continue

            malware_families = pulse.get("malware_families", [])
            for ind in pr.json().get("results", []):
                node_type = _OTX_INDICATOR_TYPE_MAP.get(ind.get("type"))
                if not node_type:
                    continue
                value = ind.get("indicator") or ""
                if not value:
                    continue
                nodes.append({
                    "id": _synthetic_id(node_type.lower(), value),
                    "type": node_type,
                    "value": value,
                    "score": None,
                    "labels": pulse.get("tags") or [],
                    "malware_family": malware_families[0] if malware_families else None,
                    "otx_pulse_name": pulse.get("name"),
                    "created_ts": parse_ts(ind.get("created")),
                    "source": "otx",
                })

    print(f"  ✅ OTX: {len(nodes):,} indicators from {len(seen_pulse_ids):,} pulses")
    return nodes


NVD_CVE_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_PAGE_SIZE = 2000
NVD_MAX_CPE = 25
CWE_CSV_URL = "https://cwe.mitre.org/data/csv/1000.csv.zip"


def _nvd_cvss(cve: dict) -> dict:
    metrics = cve.get("metrics") or {}
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40", "cvssMetricV2"):
        bucket = metrics.get(key) or []
        m = next((x for x in bucket if x.get("type") == "Primary"), None) or (bucket[0] if bucket else None)
        if not m:
            continue
        d = m.get("cvssData") or {}
        return {
            "cvss_version": d.get("version"),
            "cvss_vector_string": d.get("vectorString"),
            "cvss_score": d.get("baseScore"),
            "cvss_severity": d.get("baseSeverity") or m.get("baseSeverity"),
            "cvss_attack_vector": d.get("attackVector") or d.get("accessVector"),
            "cvss_attack_complexity": d.get("attackComplexity") or d.get("accessComplexity"),
            "cvss_privileges_required": d.get("privilegesRequired"),
            "cvss_user_interaction": d.get("userInteraction"),
            "cvss_scope": d.get("scope"),
        }
    return {}


def _nvd_cpes(cve: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    cpes: list[str] = []
    vendors: set[str] = set()
    products: set[str] = set()
    parts_seen: set[str] = set()
    for config in cve.get("configurations") or []:
        for node in config.get("nodes") or []:
            for match in node.get("cpeMatch") or []:
                if not match.get("vulnerable", True):
                    continue
                crit = match.get("criteria") or ""
                p = crit.split(":")
                if len(p) < 5:
                    continue
                part, vendor, product = p[2], p[3], p[4]
                if vendor in ("*", "-", "") or product in ("*", "-", ""):
                    continue
                parts_seen.add({"a": "application", "o": "operating_system",
                                "h": "hardware"}.get(part, part))
                vendors.add(vendor.replace("_", " "))
                products.add(f"{vendor.replace('_', ' ')} {product.replace('_', ' ')}")
                if len(cpes) < NVD_MAX_CPE and crit not in cpes:
                    cpes.append(crit)
    return cpes, sorted(vendors), sorted(products), sorted(parts_seen)


def parse_nvd_cve(item: dict) -> tuple[str, dict] | None:
    cve = item.get("cve") or {}
    cve_id = (cve.get("id") or "").upper()
    if not CVE_RE.fullmatch(cve_id):
        return None
    cwes: set[str] = set()
    for w in cve.get("weaknesses") or []:
        for d in w.get("description") or []:
            v = (d.get("value") or "").strip()
            if v.startswith("CWE-"):
                cwes.add(v)
    cpes, vendors, products, parts = _nvd_cpes(cve)
    meta = {
        "nvd_published_ts": parse_ts(cve.get("published")),
        "cwe_ids": sorted(cwes),
        "cpe": cpes,
        "cpe_vendors": vendors,
        "cpe_products": products,
        "cpe_parts": parts,
        "nvd_status": cve.get("vulnStatus"),
    }
    meta.update({k: v for k, v in _nvd_cvss(cve).items() if v is not None})
    return cve_id, meta


def fetch_nvd_cve_meta(cache_path, api_key: str | None = None,
                       checkpoint_every: int = 5) -> dict:
    import json
    from pathlib import Path

    cache_path = Path(cache_path)
    state = {"next_start": 0, "total": None, "cves": {}}
    if cache_path.exists():
        state = json.loads(cache_path.read_text(encoding="utf-8"))
        if state.get("complete"):
            print(f"  ✅ NVD cache complete: {len(state['cves']):,} CVEs ({cache_path})")
            return state["cves"]
        print(f"  ♻️  Resuming NVD sweep at startIndex={state['next_start']:,} "
              f"({len(state['cves']):,} cached)")

    headers = {"apiKey": api_key} if api_key else {}
    pause = 0.8 if api_key else 6.5
    pages = 0

    def _save(complete: bool = False):
        state["complete"] = complete
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(cache_path)

    while True:
        start = state["next_start"]
        r = _get(NVD_CVE_API, "NVD", headers=headers,
                 params={"startIndex": start, "resultsPerPage": NVD_PAGE_SIZE})
        payload = r.json()
        state["total"] = payload.get("totalResults", state["total"])
        items = payload.get("vulnerabilities") or []
        for item in items:
            parsed = parse_nvd_cve(item)
            if parsed:
                state["cves"][parsed[0]] = parsed[1]
        state["next_start"] = start + len(items)
        pages += 1
        print(f"  NVD {state['next_start']:,}/{state['total'] or '?':,} "
              f"({len(state['cves']):,} CVEs)")
        if not items or (state["total"] is not None and state["next_start"] >= state["total"]):
            _save(complete=True)
            break
        if pages % checkpoint_every == 0:
            _save()
        time.sleep(pause)

    print(f"  ✅ NVD: {len(state['cves']):,} CVEs cached → {cache_path}")
    return state["cves"]


def fetch_cwe_names() -> dict[str, str]:
    import zipfile

    r = _get(CWE_CSV_URL, "CWE")
    out: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
            for row in reader:
                cid = (row.get("CWE-ID") or row.get("﻿CWE-ID") or "").strip()
                if cid:
                    out[f"CWE-{cid}"] = (row.get("Name") or "").strip()
    print(f"  ✅ CWE names: {len(out):,}")
    return out
