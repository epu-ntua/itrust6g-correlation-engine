#!/usr/bin/env python3

import os
import json
import re
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import requests

import external_sources
import use_case_priors


OPENCTI_API_URL = os.getenv("OPENCTI_API_URL", "http://localhost:8080/graphql")
OPENCTI_API_TOKEN = os.getenv("OPENCTI_API_TOKEN")

if not OPENCTI_API_TOKEN:
    raise RuntimeError("❌ OPENCTI_API_TOKEN not set")

HEADERS = {
    "Authorization": f"Bearer {OPENCTI_API_TOKEN}",
    "Content-Type":  "application/json",
}

BATCH          = 50
OUT_DIR        = Path(os.getenv("OUT_DIR", "data/v3"))
CHECKPOINT_N   = 50
MAX_RETRIES    = 5
RETRY_DELAY    = 3

OUT_DIR.mkdir(parents=True, exist_ok=True)
NODES_DIR = OUT_DIR / "nodes"
NODES_DIR.mkdir(exist_ok=True)

ENABLE_KEV        = os.getenv("ENABLE_KEV", "1") == "1"
ENABLE_EPSS       = os.getenv("ENABLE_EPSS", "1") == "1"
ENABLE_EXPLOITDB  = os.getenv("ENABLE_EXPLOITDB", "1") == "1"
ENABLE_MITRE_ATTACK = os.getenv("ENABLE_MITRE_ATTACK", "1") == "1"
ENABLE_THREATFOX  = os.getenv("ENABLE_THREATFOX", "1") == "1"
THREATFOX_API_KEY = os.getenv("THREATFOX_API_KEY")
ENABLE_OTX        = os.getenv("ENABLE_OTX", "0") == "1"
OTX_API_KEY       = os.getenv("OTX_API_KEY")

ONLY_TYPES = {t.strip() for t in os.getenv("ONLY_TYPES", "").split(",") if t.strip()}
SKIP_RELATIONSHIPS = os.getenv("SKIP_RELATIONSHIPS", "0") == "1"
SKIP_SIGHTINGS     = os.getenv("SKIP_SIGHTINGS", "0") == "1"
SKIP_REPORTS       = os.getenv("SKIP_REPORTS", "0") == "1"


def gql(query: str, variables: dict, label: str) -> dict:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(
                OPENCTI_API_URL,
                json={"query": query, "variables": variables},
                headers=HEADERS,
                timeout=90,
            )
            r.raise_for_status()
            data = r.json()
            if "errors" in data:
                raise RuntimeError(data["errors"])
            return data["data"]
        except Exception as e:
            print(f"  ⚠️  [{label}] attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
    raise RuntimeError(f"❌ [{label}] failed after {MAX_RETRIES} retries")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_cursor(name: str) -> str | None:
    p = OUT_DIR / f"{name}_cursor.txt"
    return p.read_text().strip() or None if p.exists() else None


def save_cursor(name: str, cursor: str | None):
    (OUT_DIR / f"{name}_cursor.txt").write_text(cursor or "")


def load_nodes(name: str) -> dict:
    p = NODES_DIR / f"{name}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_nodes(name: str, nodes: dict):
    p = NODES_DIR / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(nodes, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_rels() -> list:
    p = OUT_DIR / "relationships.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_rels(rels: list):
    p = OUT_DIR / "relationships.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rels, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


_TS_FLOOR = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
_TS_CEIL = datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp()


def parse_ts(v: str | None) -> float | None:
    if not v:
        return None
    try:
        ts = datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None
    if ts <= _TS_FLOOR or ts >= _TS_CEIL:
        return None
    return ts


def labels_list(node: dict) -> list[str]:
    return [l["value"] for l in node.get("objectLabel", []) if l.get("value")]


def marking_level(node: dict) -> str | None:
    for m in node.get("objectMarking", []):
        if m.get("definition_type") == "tlp":
            return m.get("definition")
    return None


def affected_software(node: dict) -> list[dict]:
    out: list[dict] = []
    for edge in (node.get("softwares") or {}).get("edges", []):
        sw = edge.get("node") or {}
        if not (sw.get("name") or sw.get("vendor") or sw.get("cpe")):
            continue
        out.append({
            "name":   sw.get("name"),
            "vendor": sw.get("vendor"),
            "version": sw.get("version"),
            "cpe":    sw.get("cpe"),
        })
    return out


def kill_chain_list(node: dict) -> list[dict]:
    return [
        {"phase": kc.get("phase_name"), "chain": kc.get("kill_chain_name")}
        for kc in node.get("killChainPhases", [])
    ]


def external_refs(node: dict) -> list[str]:
    out: list[str] = []
    for edge in node.get("externalReferences", {}).get("edges", []):
        ref = edge.get("node") or {}
        value = ref.get("url") or ref.get("external_id")
        if value:
            out.append(value)
    return out


REL_QUERY = """
query Rels($first: Int!, $after: ID) {
  stixCoreRelationships(first: $first, after: $after) {
    edges {
      node {
        standard_id
        relationship_type
        confidence
        created_at
        start_time
        stop_time
        description
        from {
          ... on BasicObject { id standard_id entity_type }
        }
        to {
          ... on BasicObject { id standard_id entity_type }
        }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


SIGHTING_QUERY = """
query Sightings($first: Int!, $after: ID) {
  stixSightingRelationships(first: $first, after: $after) {
    edges {
      node {
        standard_id
        first_seen
        last_seen
        attribute_count
        confidence
        description
        created_at
        from {
          ... on BasicObject { id standard_id entity_type }
        }
        to {
          ... on BasicObject { id standard_id entity_type }
        }
        objectLabel { value }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


MALWARE_QUERY = """
query Malwares($first: Int!, $after: ID) {
  malwares(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        malware_types
        is_family
        confidence
        created
        modified
        created_at
        updated_at
        first_seen
        last_seen
        architecture_execution_envs
        implementation_languages
        capabilities
        killChainPhases { kill_chain_name phase_name }
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


ATTACK_PATTERN_QUERY = """
query AttackPatterns($first: Int!, $after: ID) {
  attackPatterns(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        x_mitre_id
        x_mitre_platforms
        x_mitre_permissions_required
        x_mitre_detection
        confidence
        created
        modified
        created_at
        updated_at
        killChainPhases { kill_chain_name phase_name }
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


VULN_QUERY = """
query Vulns($first: Int!, $after: ID) {
  vulnerabilities(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        confidence
        created
        modified
        created_at
        updated_at
        x_opencti_cvss_base_score
        x_opencti_cvss_base_severity
        x_opencti_cvss_attack_vector
        x_opencti_cvss_attack_complexity
        x_opencti_cvss_privileges_required
        x_opencti_cvss_user_interaction
        x_opencti_cvss_scope
        x_opencti_cvss_vector_string
        x_opencti_cvss_integrity_impact
        x_opencti_cvss_availability_impact
        x_opencti_cvss_confidentiality_impact
        x_opencti_cvss_v4_base_score
        x_opencti_cvss_v4_base_severity
        x_opencti_cvss_v4_attack_vector
        x_opencti_cwe
        x_opencti_cisa_kev
        x_opencti_epss_score
        x_opencti_epss_percentile
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
        softwares { edges { node { ... on Software { standard_id name version vendor cpe } } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


CAMPAIGN_QUERY = """
query Campaigns($first: Int!, $after: ID) {
  campaigns(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        objective
        first_seen
        last_seen
        confidence
        created
        modified
        created_at
        updated_at
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


INTRUSION_SET_QUERY = """
query IntrusionSets($first: Int!, $after: ID) {
  intrusionSets(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        first_seen
        last_seen
        goals
        resource_level
        primary_motivation
        secondary_motivations
        confidence
        created
        modified
        created_at
        updated_at
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


THREAT_ACTOR_QUERY = """
query ThreatActors($first: Int!, $after: ID) {
  threatActorsGroup(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        threat_actor_types
        first_seen
        last_seen
        goals
        sophistication
        resource_level
        primary_motivation
        secondary_motivations
        confidence
        created
        modified
        created_at
        updated_at
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


TOOL_QUERY = """
query Tools($first: Int!, $after: ID) {
  tools(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        tool_types
        tool_version
        confidence
        created
        modified
        created_at
        updated_at
        killChainPhases { kill_chain_name phase_name }
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


INFRA_QUERY = """
query Infra($first: Int!, $after: ID) {
  infrastructures(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        infrastructure_types
        first_seen
        last_seen
        confidence
        created
        modified
        created_at
        updated_at
        killChainPhases { kill_chain_name phase_name }
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


COA_QUERY = """
query CoAs($first: Int!, $after: ID) {
  coursesOfAction(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        confidence
        created
        modified
        created_at
        updated_at
        x_mitre_id
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


INDICATOR_QUERY = """
query Indicators($first: Int!, $after: ID) {
  indicators(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        pattern
        pattern_type
        pattern_version
        valid_from
        valid_until
        x_opencti_score
        x_opencti_detection
        x_opencti_main_observable_type
        confidence
        created
        modified
        created_at
        updated_at
        killChainPhases { kill_chain_name phase_name }
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


INCIDENT_QUERY = """
query Incidents($first: Int!, $after: ID) {
  incidents(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        aliases
        first_seen
        last_seen
        objective
        incident_type
        severity
        confidence
        created
        modified
        created_at
        updated_at
        objectLabel { value }
        objectMarking { definition_type definition }
        externalReferences { edges { node { url external_id } } }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


SECTOR_QUERY = """
query Sectors($first: Int!, $after: ID) {
  sectors(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        confidence
        created_at
        updated_at
        objectLabel { value }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


COUNTRY_QUERY = """
query Countries($first: Int!, $after: ID) {
  countries(first: $first, after: $after) {
    edges {
      node {
        standard_id
        entity_type
        name
        description
        confidence
        created_at
        updated_at
        objectLabel { value }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


OBSERVABLE_TYPES = ["IPv4Addr", "IPv6Addr", "DomainName", "Hostname", "Url",
                     "StixFile", "EmailAddr", "Software", "AutonomousSystem"]

OBSERVABLE_NODE_TOKEN = {
    "IPv4Addr":         "IPv4-Addr",
    "IPv6Addr":         "IPv6-Addr",
    "DomainName":       "Domain-Name",
    "Hostname":         "Hostname",
    "Url":              "Url",
    "StixFile":         "StixFile",
    "EmailAddr":        "Email-Addr",
    "Software":         "Software",
    "AutonomousSystem": "Autonomous-System",
}

OBSERVABLES_QUERY = """
query Observables($first: Int!, $after: ID, $types: [String]) {
  stixCyberObservables(first: $first, after: $after, types: $types) {
    edges {
      node {
        __typename
        standard_id
        entity_type
        created_at
        updated_at
        objectLabel { value }
        objectMarking { definition_type definition }
        ... on IPv4Addr    { value x_opencti_score }
        ... on IPv6Addr    { value x_opencti_score }
        ... on DomainName  { value x_opencti_score }
        ... on Hostname    { value x_opencti_score }
        ... on Url         { value x_opencti_score }
        ... on StixFile    { name size hashes { algorithm hash } x_opencti_score }
        ... on EmailAddr   { value display_name x_opencti_score }
        ... on Software    { name cpe swid languages vendor version x_opencti_score }
        ... on AutonomousSystem { number name x_opencti_score }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


def feat_malware(n: dict) -> dict:
    return {
        "id":                    n["standard_id"],
        "type":                  "Malware",
        "name":                  n.get("name"),
        "description":           n.get("description"),
        "aliases":               n.get("aliases", []),
        "malware_types":         n.get("malware_types", []),
        "is_family":             n.get("is_family", False),
        "confidence":            n.get("confidence"),
        "created_ts":            parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":           parse_ts(n.get("updated_at")),
        "first_seen_ts":         parse_ts(n.get("first_seen")),
        "last_seen_ts":          parse_ts(n.get("last_seen")),
        "arch_envs":             n.get("architecture_execution_envs", []),
        "impl_languages":        n.get("implementation_languages", []),
        "capabilities":          n.get("capabilities", []),
        "kill_chain":            kill_chain_list(n),
        "labels":                labels_list(n),
        "tlp":                   marking_level(n),
        "external_refs":         external_refs(n),
    }


def feat_attack_pattern(n: dict) -> dict:
    return {
        "id":                          n["standard_id"],
        "type":                        "Attack-Pattern",
        "name":                        n.get("name"),
        "description":                 n.get("description"),
        "aliases":                     n.get("aliases", []),
        "mitre_id":                    n.get("x_mitre_id"),
        "mitre_platforms":             n.get("x_mitre_platforms", []),
        "mitre_permissions_required":  n.get("x_mitre_permissions_required", []),
        "mitre_detection":             n.get("x_mitre_detection"),
        "is_subtechnique":             "." in (n.get("x_mitre_id") or ""),
        "confidence":                  n.get("confidence"),
        "created_ts":                  parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":                 parse_ts(n.get("updated_at")),
        "kill_chain":                  kill_chain_list(n),
        "labels":                      labels_list(n),
        "tlp":                         marking_level(n),
        "external_refs":               external_refs(n),
    }


def feat_vulnerability(n: dict) -> dict:
    return {
        "id":                  n["standard_id"],
        "type":                "Vulnerability",
        "name":                n.get("name"),
        "description":         n.get("description"),
        "confidence":          n.get("confidence"),
        "created_ts":          parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":         parse_ts(n.get("updated_at")),
        "published_ts":        parse_ts(n.get("created")),
        "stix_modified_ts":    parse_ts(n.get("modified")),
        "cvss_score":          n.get("x_opencti_cvss_base_score"),
        "cvss_severity":       n.get("x_opencti_cvss_base_severity"),
        "cvss_attack_vector":  n.get("x_opencti_cvss_attack_vector"),
        "cvss_attack_complexity":    n.get("x_opencti_cvss_attack_complexity"),
        "cvss_privileges_required":  n.get("x_opencti_cvss_privileges_required"),
        "cvss_user_interaction":     n.get("x_opencti_cvss_user_interaction"),
        "cvss_scope":          n.get("x_opencti_cvss_scope"),
        "cvss_vector_string":  n.get("x_opencti_cvss_vector_string"),
        "cvss_integrity":      n.get("x_opencti_cvss_integrity_impact"),
        "cvss_availability":   n.get("x_opencti_cvss_availability_impact"),
        "cvss_confidentiality":n.get("x_opencti_cvss_confidentiality_impact"),
        "cvss_v4_score":       n.get("x_opencti_cvss_v4_base_score"),
        "cvss_v4_severity":    n.get("x_opencti_cvss_v4_base_severity"),
        "cvss_v4_attack_vector": n.get("x_opencti_cvss_v4_attack_vector"),
        "cwe":                 n.get("x_opencti_cwe"),
        "kev_listed":          bool(n.get("x_opencti_cisa_kev")),
        "epss_score":          n.get("x_opencti_epss_score"),
        "epss_percentile":     n.get("x_opencti_epss_percentile"),
        "affected_software":   affected_software(n),
        "labels":              labels_list(n),
        "tlp":                 marking_level(n),
        "external_refs":       external_refs(n),
    }


def feat_campaign(n: dict) -> dict:
    return {
        "id":            n["standard_id"],
        "type":          "Campaign",
        "name":          n.get("name"),
        "description":   n.get("description"),
        "aliases":       n.get("aliases", []),
        "objective":     n.get("objective"),
        "first_seen_ts": parse_ts(n.get("first_seen")),
        "last_seen_ts":  parse_ts(n.get("last_seen")),
        "confidence":    n.get("confidence"),
        "created_ts":    parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":   parse_ts(n.get("updated_at")),
        "labels":        labels_list(n),
        "tlp":           marking_level(n),
        "external_refs": external_refs(n),
    }


def feat_intrusion_set(n: dict) -> dict:
    return {
        "id":                    n["standard_id"],
        "type":                  "Intrusion-Set",
        "name":                  n.get("name"),
        "description":           n.get("description"),
        "aliases":               n.get("aliases", []),
        "first_seen_ts":         parse_ts(n.get("first_seen")),
        "last_seen_ts":          parse_ts(n.get("last_seen")),
        "goals":                 n.get("goals", []),
        "resource_level":        n.get("resource_level"),
        "primary_motivation":    n.get("primary_motivation"),
        "secondary_motivations": n.get("secondary_motivations", []),
        "confidence":            n.get("confidence"),
        "created_ts":            parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":           parse_ts(n.get("updated_at")),
        "labels":                labels_list(n),
        "tlp":                   marking_level(n),
        "external_refs":         external_refs(n),
    }


def feat_threat_actor(n: dict) -> dict:
    return {
        "id":                    n["standard_id"],
        "type":                  "Threat-Actor",
        "name":                  n.get("name"),
        "description":           n.get("description"),
        "aliases":               n.get("aliases", []),
        "threat_actor_types":    n.get("threat_actor_types", []),
        "first_seen_ts":         parse_ts(n.get("first_seen")),
        "last_seen_ts":          parse_ts(n.get("last_seen")),
        "goals":                 n.get("goals", []),
        "sophistication":        n.get("sophistication"),
        "resource_level":        n.get("resource_level"),
        "primary_motivation":    n.get("primary_motivation"),
        "secondary_motivations": n.get("secondary_motivations", []),
        "confidence":            n.get("confidence"),
        "created_ts":            parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":           parse_ts(n.get("updated_at")),
        "labels":                labels_list(n),
        "tlp":                   marking_level(n),
        "external_refs":         external_refs(n),
    }


def feat_tool(n: dict) -> dict:
    return {
        "id":            n["standard_id"],
        "type":          "Tool",
        "name":          n.get("name"),
        "description":   n.get("description"),
        "aliases":       n.get("aliases", []),
        "tool_types":    n.get("tool_types", []),
        "tool_version":  n.get("tool_version"),
        "confidence":    n.get("confidence"),
        "created_ts":    parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":   parse_ts(n.get("updated_at")),
        "kill_chain":    kill_chain_list(n),
        "labels":        labels_list(n),
        "tlp":           marking_level(n),
        "external_refs": external_refs(n),
    }


def feat_infrastructure(n: dict) -> dict:
    return {
        "id":                   n["standard_id"],
        "type":                 "Infrastructure",
        "name":                 n.get("name"),
        "description":          n.get("description"),
        "aliases":              n.get("aliases", []),
        "infrastructure_types": n.get("infrastructure_types", []),
        "first_seen_ts":        parse_ts(n.get("first_seen")),
        "last_seen_ts":         parse_ts(n.get("last_seen")),
        "confidence":           n.get("confidence"),
        "created_ts":           parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":          parse_ts(n.get("updated_at")),
        "kill_chain":           kill_chain_list(n),
        "labels":               labels_list(n),
        "tlp":                  marking_level(n),
        "external_refs":        external_refs(n),
    }


def feat_coa(n: dict) -> dict:
    return {
        "id":            n["standard_id"],
        "type":          "Course-Of-Action",
        "name":          n.get("name"),
        "description":   n.get("description"),
        "mitre_id":      n.get("x_mitre_id"),
        "confidence":    n.get("confidence"),
        "created_ts":    parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":   parse_ts(n.get("updated_at")),
        "labels":        labels_list(n),
        "tlp":           marking_level(n),
        "external_refs": external_refs(n),
    }


def feat_indicator(n: dict) -> dict:
    return {
        "id":                   n["standard_id"],
        "type":                 "Indicator",
        "name":                 n.get("name"),
        "description":          n.get("description"),
        "pattern":              n.get("pattern"),
        "pattern_type":         n.get("pattern_type"),
        "pattern_version":      n.get("pattern_version"),
        "valid_from_ts":        parse_ts(n.get("valid_from")),
        "valid_until_ts":       parse_ts(n.get("valid_until")),
        "score":                n.get("x_opencti_score"),
        "detection":            n.get("x_opencti_detection"),
        "main_observable_type": n.get("x_opencti_main_observable_type"),
        "confidence":           n.get("confidence"),
        "created_ts":           parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":          parse_ts(n.get("updated_at")),
        "kill_chain":           kill_chain_list(n),
        "labels":               labels_list(n),
        "tlp":                  marking_level(n),
        "external_refs":        external_refs(n),
    }


def feat_incident(n: dict) -> dict:
    return {
        "id":            n["standard_id"],
        "type":          "Incident",
        "name":          n.get("name"),
        "description":   n.get("description"),
        "aliases":       n.get("aliases", []),
        "first_seen_ts": parse_ts(n.get("first_seen")),
        "last_seen_ts":  parse_ts(n.get("last_seen")),
        "objective":     n.get("objective"),
        "incident_type": n.get("incident_type"),
        "severity":      n.get("severity"),
        "confidence":    n.get("confidence"),
        "created_ts":    parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts":   parse_ts(n.get("updated_at")),
        "labels":        labels_list(n),
        "tlp":           marking_level(n),
        "external_refs": external_refs(n),
    }


def feat_software(n: dict) -> dict:
    return {
        "id":          n["standard_id"],
        "type":        "Software",
        "name":        n.get("name"),
        "cpe":         n.get("cpe"),
        "swid":        n.get("swid"),
        "languages":   n.get("languages", []),
        "vendor":      n.get("vendor"),
        "version":     n.get("version"),
        "confidence":  n.get("confidence"),
        "created_ts":  parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "modified_ts": parse_ts(n.get("updated_at")),
        "labels":      labels_list(n),
        "tlp":         marking_level(n),
    }


def feat_sector(n: dict) -> dict:
    return {
        "id":          n["standard_id"],
        "type":        "Sector",
        "name":        n.get("name"),
        "description": n.get("description"),
        "confidence":  n.get("confidence"),
        "created_ts":  parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "labels":      labels_list(n),
    }


def feat_country(n: dict) -> dict:
    return {
        "id":          n["standard_id"],
        "type":        "Country",
        "name":        n.get("name"),
        "description": n.get("description"),
        "confidence":  n.get("confidence"),
        "created_ts":  parse_ts(n.get("created_at")),
        "stix_created_ts": parse_ts(n.get("created")),
        "labels":      labels_list(n),
    }


def feat_ipv4(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "IPv4Addr",
        "value":  n.get("value"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_ipv6(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "IPv6Addr",
        "value":  n.get("value"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_autonomous_system(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "AutonomousSystem",
        "value":  n.get("number"),
        "name":   n.get("name"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_domain(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "DomainName",
        "value":  n.get("value"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_hostname(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "Hostname",
        "value":  n.get("value"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_url(n: dict) -> dict:
    return {
        "id":     n["standard_id"],
        "type":   "Url",
        "value":  n.get("value"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_stixfile(n: dict) -> dict:
    hashes = {h["algorithm"]: h["hash"] for h in n.get("hashes", [])}
    return {
        "id":     n["standard_id"],
        "type":   "StixFile",
        "name":   n.get("name"),
        "size":   n.get("size"),
        "md5":    hashes.get("MD5"),
        "sha1":   hashes.get("SHA-1"),
        "sha256": hashes.get("SHA-256"),
        "score":  n.get("x_opencti_score"),
        "labels": labels_list(n),
    }


def feat_email(n: dict) -> dict:
    return {
        "id":           n["standard_id"],
        "type":         "EmailAddr",
        "value":        n.get("value"),
        "display_name": n.get("display_name"),
        "score":        n.get("x_opencti_score"),
        "labels":       labels_list(n),
    }


REPORT_LIST_QUERY = """
query Reports($first: Int!, $after: ID) {
  reports(first: $first, after: $after, orderBy: created_at, orderMode: desc) {
    edges {
      node {
        standard_id
        name
        description
        published
        created
        created_at
        report_types
        confidence
        objectLabel { value }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""

REPORT_OBJECTS_QUERY = """
query ReportObjects($id: String!, $first: Int!, $after: ID) {
  report(id: $id) {
    objects(first: $first, after: $after) {
      edges { node { ... on BasicObject { standard_id entity_type } } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

_CVE_STUB_NAME = re.compile(r"^CVE-\d{4}-\d+", re.I)


def _report_object_refs(report_id: str) -> list[dict]:
    refs: list[dict] = []
    cursor = None
    while True:
        data = gql(REPORT_OBJECTS_QUERY,
                   {"id": report_id, "first": 200, "after": cursor},
                   f"report-objects {report_id[:24]}")
        container = (data.get("report") or {}).get("objects") or {}
        for edge in container.get("edges", []):
            node = edge.get("node") or {}
            sid = node.get("standard_id")
            if sid:
                refs.append({"id": sid, "type": node.get("entity_type")})
        info = container.get("pageInfo") or {}
        if not info.get("hasNextPage"):
            break
        cursor = info.get("endCursor")
    return refs


def extract_reports() -> list[dict]:
    print("\n📥 Extracting Reports (incident ground truth)...")
    out: list[dict] = []
    cursor = load_cursor("Reports")
    page = 0
    scanned = 0
    stubs = 0

    while True:
        data = gql(REPORT_LIST_QUERY, {"first": 500, "after": cursor}, "reports")
        conn = data["reports"]
        for edge in conn["edges"]:
            n = edge["node"]
            scanned += 1
            name = str(n.get("name") or "")
            if _CVE_STUB_NAME.match(name):
                stubs += 1
                continue
            out.append({
                "id":            n["standard_id"],
                "name":          name,
                "description":   n.get("description"),
                "published_ts":  parse_ts(n.get("published")),
                "stix_created_ts": parse_ts(n.get("created")),
                "created_ts":    parse_ts(n.get("created_at")),
                "report_types":  n.get("report_types") or [],
                "confidence":    n.get("confidence"),
                "labels":        labels_list(n),
            })

        page += 1
        info = conn["pageInfo"]
        if page % CHECKPOINT_N == 0:
            save_cursor("Reports", info.get("endCursor"))
            print(f"    page {page}: scanned {scanned:,} | kept {len(out):,} | stubs {stubs:,}")
        if not info.get("hasNextPage"):
            break
        cursor = info["endCursor"]

    print(f"  Scanned {scanned:,} reports — {stubs:,} CVE stubs skipped, "
          f"{len(out):,} genuine reports kept")
    print("  Fetching object refs for genuine reports...")
    for i, rep in enumerate(out, 1):
        try:
            rep["object_refs"] = _report_object_refs(rep["id"])
        except Exception as e:
            print(f"    ⚠️  {rep['name'][:40]}: {e}")
            rep["object_refs"] = []
        rep["object_count"] = len(rep["object_refs"])
        if i % 10 == 0 or i == len(out):
            print(f"    {i}/{len(out)} reports resolved")

    path = OUT_DIR / "reports.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    save_cursor("Reports", "")
    usable = sum(1 for r in out if r.get("object_count", 0) >= 5)
    print(f"  ✅ Reports: {len(out):,} saved ({usable:,} with >=5 objects) -> {path}")
    return out


def extract_nodes(
    name: str,
    query: str,
    response_key: str,
    feat_fn,
) -> dict:
    print(f"\n📥 Extracting {name}...")
    nodes = load_nodes(name)
    cursor = load_cursor(name)
    page = 0
    new_count = 0

    while True:
        page += 1
        data = gql(query, {"first": BATCH, "after": cursor}, name)
        block = data[response_key]

        for e in block["edges"]:
            n = e["node"]
            sid = n.get("standard_id")
            if sid and sid not in nodes:
                nodes[sid] = feat_fn(n)
                new_count += 1

        cursor = block["pageInfo"]["endCursor"]

        if page % CHECKPOINT_N == 0:
            print(f"  💾 Checkpoint page {page}, {len(nodes):,} nodes")
            save_nodes(name, nodes)
            save_cursor(name, cursor)

        if not block["pageInfo"]["hasNextPage"]:
            break

    save_nodes(name, nodes)
    save_cursor(name, None)
    print(f"  ✅ {name}: {len(nodes):,} total ({new_count} new)")
    return nodes


_OBSERVABLE_FEAT_FN = {
    "IPv4Addr":         feat_ipv4,
    "IPv6Addr":         feat_ipv6,
    "DomainName":       feat_domain,
    "Hostname":         feat_hostname,
    "Url":              feat_url,
    "StixFile":         feat_stixfile,
    "EmailAddr":        feat_email,
    "Software":         feat_software,
    "AutonomousSystem": feat_autonomous_system,
}


def extract_observables(types: list | None = None) -> dict[str, dict]:
    types = types or OBSERVABLE_TYPES
    filter_tokens = [OBSERVABLE_NODE_TOKEN.get(t, t) for t in types]
    label = "Observables(" + ",".join(types) + ")"
    cursor_key = "Observables_" + "_".join(sorted(types))
    print(f"\n📥 Extracting {label}...")

    buckets = {t: load_nodes(t) for t in types}
    cursor = load_cursor(cursor_key)
    page = 0
    new_counts = {t: 0 for t in types}

    while True:
        page += 1
        data = gql(OBSERVABLES_QUERY,
                   {"first": BATCH, "after": cursor, "types": filter_tokens}, label)
        block = data["stixCyberObservables"]

        for e in block["edges"]:
            n = e["node"]
            typename = n.get("__typename")
            feat_fn = _OBSERVABLE_FEAT_FN.get(typename)
            sid = n.get("standard_id")
            if not feat_fn or not sid or typename not in buckets:
                continue
            if sid not in buckets[typename]:
                buckets[typename][sid] = feat_fn(n)
                new_counts[typename] += 1

        cursor = block["pageInfo"]["endCursor"]

        if page % CHECKPOINT_N == 0:
            counts = ", ".join(f"{t}={len(b):,}" for t, b in buckets.items())
            print(f"  💾 Checkpoint page {page}, {counts}")
            for t, bucket in buckets.items():
                save_nodes(t, bucket)
            save_cursor(cursor_key, cursor)

        if not block["pageInfo"]["hasNextPage"]:
            break

    for t, bucket in buckets.items():
        save_nodes(t, bucket)
    save_cursor(cursor_key, None)

    for t, bucket in buckets.items():
        print(f"  ✅ {t}: {len(bucket):,} total ({new_counts[t]} new)")
    return buckets


def extract_relationships() -> list:
    print(f"\n📥 Extracting Relationships...")
    rels = load_rels()
    existing_ids = {r["id"] for r in rels}
    cursor = load_cursor("relationships")
    page = 0
    buffer = []
    new_count = 0

    while True:
        page += 1
        data = gql(REL_QUERY, {"first": BATCH, "after": cursor}, "relationships")
        block = data["stixCoreRelationships"]

        for e in block["edges"]:
            r = e["node"]
            sid = r.get("standard_id")
            if not sid or sid in existing_ids:
                cursor = block["pageInfo"]["endCursor"]
                continue

            from_n = r.get("from") or {}
            to_n   = r.get("to")   or {}
            from_id   = from_n.get("standard_id")
            to_id     = to_n.get("standard_id")
            from_type = from_n.get("entity_type")
            to_type   = to_n.get("entity_type")

            if not from_id or not to_id:
                continue

            buffer.append({
                "id":          sid,
                "type":        r["relationship_type"],
                "src":         from_id,
                "src_type":    from_type,
                "dst":         to_id,
                "dst_type":    to_type,
                "confidence":  r.get("confidence"),
                "start_ts":    parse_ts(r.get("start_time")),
                "stop_ts":     parse_ts(r.get("stop_time")),
                "created_ts":  parse_ts(r.get("created_at")),
                "description": r.get("description"),
            })
            existing_ids.add(sid)
            new_count += 1

        cursor = block["pageInfo"]["endCursor"]

        if page % CHECKPOINT_N == 0:
            print(f"  💾 Checkpoint page {page}, {len(rels) + len(buffer):,} rels")
            rels.extend(buffer)
            buffer.clear()
            save_rels(rels)
            save_cursor("relationships", cursor)

        if not block["pageInfo"]["hasNextPage"]:
            break

    rels.extend(buffer)
    save_rels(rels)
    save_cursor("relationships", None)
    print(f"  ✅ Relationships: {len(rels):,} total ({new_count} new)")
    return rels


def extract_sightings() -> list:
    print(f"\n📥 Extracting Sightings...")
    p = OUT_DIR / "sightings.json"
    sightings = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    existing_ids = {s["id"] for s in sightings}
    cursor = load_cursor("sightings")
    page = 0
    buffer = []
    new_count = 0

    while True:
        page += 1
        data = gql(SIGHTING_QUERY, {"first": BATCH, "after": cursor}, "sightings")
        block = data["stixSightingRelationships"]

        for e in block["edges"]:
            s = e["node"]
            sid = s.get("standard_id")
            if not sid or sid in existing_ids:
                continue

            from_n = s.get("from") or {}
            to_n   = s.get("to")   or {}

            buffer.append({
                "id":             sid,
                "type":           "sighting",
                "sighting_of_id": from_n.get("standard_id"),
                "sighting_of_type": from_n.get("entity_type"),
                "where_sighted_id": to_n.get("standard_id"),
                "where_sighted_type": to_n.get("entity_type"),
                "first_seen_ts":  parse_ts(s.get("first_seen")),
                "last_seen_ts":   parse_ts(s.get("last_seen")),
                "count":          s.get("attribute_count", 1),
                "confidence":     s.get("confidence"),
                "description":    s.get("description"),
                "created_ts":     parse_ts(s.get("created_at")),
                "labels":         labels_list(s),
            })
            existing_ids.add(sid)
            new_count += 1

        cursor = block["pageInfo"]["endCursor"]

        if page % CHECKPOINT_N == 0:
            print(f"  💾 Checkpoint page {page}, {len(sightings) + len(buffer):,} sightings")
            sightings.extend(buffer)
            buffer.clear()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(sightings, indent=2), encoding="utf-8")
            tmp.replace(p)
            save_cursor("sightings", cursor)

        if not block["pageInfo"]["hasNextPage"]:
            break

    sightings.extend(buffer)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sightings, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    save_cursor("sightings", None)
    print(f"  ✅ Sightings: {len(sightings):,} total ({new_count} new)")
    return sightings


def _merge_new_nodes(all_nodes: dict, node_list: list) -> dict:
    by_type: dict[str, list] = {}
    for n in node_list:
        by_type.setdefault(n["type"], []).append(n)

    added: dict[str, int] = {}
    for ntype, new_nodes in by_type.items():
        bucket = all_nodes.setdefault(ntype, load_nodes(ntype))
        before = len(bucket)
        for n in new_nodes:
            bucket[n["id"]] = n
        added[ntype] = len(bucket) - before
        save_nodes(ntype, bucket)
    return added


def enrich_from_external_sources(all_nodes: dict) -> dict:
    ext_stats = {
        "kev_patched": 0, "epss_patched": 0, "exploitdb_patched": 0,
        "mitre_attack_patched": 0, "mitre_attack_new": 0,
        "threatfox_iocs": 0, "otx_iocs": 0,
    }

    vulns = all_nodes.get("Vulnerability", {})
    if vulns:
        by_cve = {
            (n.get("name") or "").upper(): sid
            for sid, n in vulns.items() if n.get("name")
        }

        if ENABLE_KEV:
            try:
                for cve_id, patch in external_sources.fetch_cisa_kev().items():
                    sid = by_cve.get(cve_id)
                    if sid:
                        vulns[sid].update(patch)
                        ext_stats["kev_patched"] += 1
                save_nodes("Vulnerability", vulns)
            except Exception as e:
                print(f"  ⚠️  CISA KEV enrichment failed: {e} — skipping")

        if ENABLE_EPSS:
            try:
                for cve_id, patch in external_sources.fetch_epss().items():
                    sid = by_cve.get(cve_id)
                    if sid:
                        vulns[sid].update(patch)
                        ext_stats["epss_patched"] += 1
                save_nodes("Vulnerability", vulns)
            except Exception as e:
                print(f"  ⚠️  EPSS enrichment failed: {e} — skipping")

        if ENABLE_EXPLOITDB:
            try:
                for cve_id, patch in external_sources.fetch_exploitdb().items():
                    sid = by_cve.get(cve_id)
                    if sid:
                        vulns[sid].update(patch)
                        ext_stats["exploitdb_patched"] += 1
                save_nodes("Vulnerability", vulns)
            except Exception as e:
                print(f"  ⚠️  Exploit-DB enrichment failed: {e} — skipping")

    aps = all_nodes.get("AttackPattern", {})
    if ENABLE_MITRE_ATTACK:
        try:
            mid_to_sid = {
                n["mitre_id"]: sid for sid, n in aps.items() if n.get("mitre_id")
            }
            ap_patches, new_aps = external_sources.fetch_mitre_attack_stix(
                known_mitre_ids=set(mid_to_sid.keys())
            )
            for mid, patch in ap_patches.items():
                sid = mid_to_sid.get(mid)
                if sid:
                    aps[sid].update(patch)
                    ext_stats["mitre_attack_patched"] += 1
            for new_ap in new_aps:
                aps[new_ap["id"]] = new_ap
            ext_stats["mitre_attack_new"] = len(new_aps)
            all_nodes["AttackPattern"] = aps
            save_nodes("AttackPattern", aps)
        except Exception as e:
            print(f"  ⚠️  MITRE ATT&CK enrichment failed: {e} — skipping")

    if ENABLE_THREATFOX:
        try:
            iocs = external_sources.fetch_threatfox_iocs(api_key=THREATFOX_API_KEY)
            added = _merge_new_nodes(all_nodes, iocs)
            ext_stats["threatfox_iocs"] = sum(added.values())
        except Exception as e:
            print(f"  ⚠️  ThreatFox enrichment failed: {e} — skipping")

    if ENABLE_OTX and OTX_API_KEY:
        try:
            iocs = external_sources.fetch_otx_pulses(OTX_API_KEY)
            added = _merge_new_nodes(all_nodes, iocs)
            ext_stats["otx_iocs"] = sum(added.values())
        except Exception as e:
            print(f"  ⚠️  OTX enrichment failed: {e} — skipping")
    elif ENABLE_OTX and not OTX_API_KEY:
        print("  ⚠️  ENABLE_OTX=1 but OTX_API_KEY not set — skipping OTX")

    return ext_stats


def build_alert_signatures(all_nodes: dict, rels: list) -> tuple:
    aps = all_nodes.get("AttackPattern", {})
    mid_to_sid = {n["mitre_id"]: sid for sid, n in aps.items() if n.get("mitre_id")}

    sig_nodes: dict[str, dict] = {}
    existing_rel_ids = {r["id"] for r in rels}
    new_edges = 0

    for key, cfg in use_case_priors.SIGNATURE_SEEDS.items():
        sid = use_case_priors.signature_node_id(key)
        sig_nodes[sid] = {
            "id": sid,
            "type": "AlertSignature",
            "name": cfg["name"],
            "seed_key": key,
            "cwe": cfg.get("cwe", []),
            "match_patterns": cfg.get("match", []),
            "source": "use_case_priors",
        }

        for mid in cfg.get("attack_patterns", []):
            target_sid = mid_to_sid.get(mid)
            if not target_sid:
                print(f"  ⚠️  AlertSignature {key!r}: {mid} not found in extracted "
                      f"Attack-Patterns — run with ENABLE_MITRE_ATTACK=1 to fill gaps")
                continue
            rel_id = f"relationship--seed-{key}-indicates-{mid}"
            if rel_id in existing_rel_ids:
                continue
            rels.append({
                "id":          rel_id,
                "type":        "indicates",
                "src":         sid,
                "src_type":    "AlertSignature",
                "dst":         target_sid,
                "dst_type":    "Attack-Pattern",
                "confidence":  100,
                "start_ts":    None,
                "stop_ts":     None,
                "created_ts":  time.time(),
                "description": f"Seed prior: {cfg['name']} maps to {mid}",
            })
            existing_rel_ids.add(rel_id)
            new_edges += 1

    save_nodes("AlertSignature", sig_nodes)
    print(f"  ✅ AlertSignature: {len(sig_nodes)} signatures, {new_edges} seed edges")
    return len(sig_nodes), new_edges


def main():
    start = time.time()
    print(f"🚀 OpenCTI Extraction v3 — {utc_now()}")
    print(f"   Output: {OUT_DIR.resolve()}")

    stats = {}

    node_tasks = [
        ("Malware",          MALWARE_QUERY,        "malwares",          feat_malware),
        ("AttackPattern",    ATTACK_PATTERN_QUERY, "attackPatterns",    feat_attack_pattern),
        ("Vulnerability",    VULN_QUERY,           "vulnerabilities",   feat_vulnerability),
        ("Campaign",         CAMPAIGN_QUERY,       "campaigns",         feat_campaign),
        ("IntrusionSet",     INTRUSION_SET_QUERY,  "intrusionSets",     feat_intrusion_set),
        ("ThreatActor",      THREAT_ACTOR_QUERY,   "threatActorsGroup", feat_threat_actor),
        ("Tool",             TOOL_QUERY,           "tools",             feat_tool),
        ("Infrastructure",   INFRA_QUERY,          "infrastructures",   feat_infrastructure),
        ("CourseOfAction",   COA_QUERY,            "coursesOfAction",   feat_coa),
        ("Indicator",        INDICATOR_QUERY,      "indicators",        feat_indicator),
        ("Incident",         INCIDENT_QUERY,       "incidents",         feat_incident),
        ("Sector",           SECTOR_QUERY,         "sectors",           feat_sector),
        ("Country",          COUNTRY_QUERY,        "countries",         feat_country),
    ]

    all_nodes: dict[str, dict] = {}

    if ONLY_TYPES:
        print(f"\n🎯 ONLY_TYPES set — re-fetching {sorted(ONLY_TYPES)}, "
              f"reusing existing files for the rest")

    for name, query, key, fn in node_tasks:
        if ONLY_TYPES and name not in ONLY_TYPES:
            nodes = load_nodes(name)
            all_nodes[name] = nodes
            stats[name] = len(nodes)
            print(f"  ⏭  {name}: {len(nodes):,} (reused from disk)")
            continue
        try:
            nodes = extract_nodes(name, query, key, fn)
            all_nodes[name] = nodes
            stats[name] = len(nodes)
        except Exception as e:
            print(f"  ⚠️  {name} failed: {e} — skipping")
            all_nodes[name] = {}
            stats[name] = 0

    if SKIP_REPORTS:
        print("\n⏭  Reports skipped (SKIP_REPORTS=1)")
        stats["Reports"] = 0
    elif ONLY_TYPES and "Reports" not in ONLY_TYPES:
        print("\n⏭  Reports skipped (ONLY_TYPES set)")
        stats["Reports"] = 0
    else:
        try:
            stats["Reports"] = len(extract_reports())
        except Exception as e:
            print(f"  ⚠️  Reports failed: {e} — skipping")
            stats["Reports"] = 0

    observable_targets = [t for t in OBSERVABLE_TYPES if not ONLY_TYPES or t in ONLY_TYPES]
    if not observable_targets:
        for t in OBSERVABLE_TYPES:
            nodes = load_nodes(t)
            all_nodes[t] = nodes
            stats[t] = len(nodes)
            print(f"  ⏭  {t}: {len(nodes):,} (reused from disk)")
    else:
        try:
            observable_buckets = extract_observables(observable_targets)
            for t, nodes in observable_buckets.items():
                all_nodes[t] = nodes
                stats[t] = len(nodes)
            for t in OBSERVABLE_TYPES:
                if t not in observable_buckets:
                    nodes = load_nodes(t)
                    all_nodes[t] = nodes
                    stats[t] = len(nodes)
        except Exception as e:
            print(f"  ⚠️  Observables failed: {e} — skipping")
            for t in observable_targets:
                all_nodes[t] = load_nodes(t)
                stats[t] = len(all_nodes[t])

    if SKIP_RELATIONSHIPS:
        rels = load_rels()
        stats["relationships"] = len(rels)
        print(f"\n⏭  Relationships: {len(rels):,} (reused from disk, SKIP_RELATIONSHIPS=1)")
    else:
        try:
            rels = extract_relationships()
            stats["relationships"] = len(rels)
        except Exception as e:
            print(f"  ⚠️  Relationships failed: {e} — keeping last checkpoint, "
                  f"re-run to resume")
            rels = load_rels()
            stats["relationships"] = len(rels)

    if SKIP_SIGHTINGS:
        p = OUT_DIR / "sightings.json"
        sightings = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        stats["sightings"] = len(sightings)
        print(f"⏭  Sightings: {len(sightings):,} (reused from disk, SKIP_SIGHTINGS=1)")
    else:
        try:
            sightings = extract_sightings()
            stats["sightings"] = len(sightings)
        except Exception as e:
            print(f"  ⚠️  Sightings failed: {e}")
            stats["sightings"] = 0

    ext_stats = enrich_from_external_sources(all_nodes)
    stats.update(ext_stats)

    sig_node_count, sig_edge_count = build_alert_signatures(all_nodes, rels)
    stats["AlertSignature"] = sig_node_count
    stats["relationships"] += sig_edge_count
    if sig_edge_count:
        save_rels(rels)

    non_node_keys = ("relationships", "sightings",
                      "kev_patched", "epss_patched", "exploitdb_patched",
                      "mitre_attack_patched", "mitre_attack_new",
                      "threatfox_iocs", "otx_iocs")
    elapsed = time.time() - start
    manifest = {
        "extracted_at": utc_now(),
        "elapsed_seconds": round(elapsed, 1),
        "opencti_url": OPENCTI_API_URL,
        "counts": stats,
        "total_nodes": sum(v for k, v in stats.items() if k not in non_node_keys),
        "total_edges": stats.get("relationships", 0) + stats.get("sightings", 0),
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n{'='*50}")
    print(f"✅ Extraction complete in {elapsed/60:.1f} minutes")
    print(f"   Nodes:         {manifest['total_nodes']:,}")
    print(f"   Relationships: {stats.get('relationships', 0):,}")
    print(f"   Sightings:     {stats.get('sightings', 0):,}")
    print(f"   Output:        {OUT_DIR.resolve()}")
    for k, v in stats.items():
        print(f"   {k:<20} {v:>8,}")


if __name__ == "__main__":
    main()
