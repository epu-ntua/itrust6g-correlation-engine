#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

TS_FLOOR = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
TS_CEIL = datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp()

NODE_TIME_FIELDS: dict[str, tuple[str, ...]] = {
    "Vulnerability":    ("published_ts", "stix_created_ts"),
    "Indicator":        ("valid_from_ts", "stix_created_ts"),
    "Attack-Pattern":   ("stix_created_ts",),
    "Malware":          ("first_seen_ts", "stix_created_ts"),
    "Intrusion-Set":    ("first_seen_ts", "stix_created_ts"),
    "Campaign":         ("first_seen_ts", "stix_created_ts"),
    "Threat-Actor":     ("first_seen_ts", "stix_created_ts"),
    "Tool":             ("stix_created_ts",),
    "Course-Of-Action": ("stix_created_ts",),
    "AlertSignature":   ("stix_created_ts",),
}

DEFAULT_TIME_FIELDS: tuple[str, ...] = ("stix_created_ts",)

HIGH_CONFIDENCE_TYPES = frozenset({"Vulnerability", "Indicator", "Attack-Pattern"})


@dataclass(frozen=True)
class TimeResolution:
    ts: float | None
    source: str
    confident: bool

    def __bool__(self) -> bool:
        return self.ts is not None


MISSING = TimeResolution(None, "none", False)


def clean_ts(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        vals = [clean_ts(v) for v in value]
        vals = [v for v in vals if v is not None]
        return min(vals) if vals else None
    if isinstance(value, dict):
        return None
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    if ts <= TS_FLOOR or ts >= TS_CEIL:
        return None
    return ts


def _meta(node: dict) -> dict:
    meta = node.get("meta") or node.get("metadata") or {}
    return meta if isinstance(meta, dict) else {}


def node_event_time(node: dict) -> TimeResolution:
    if not node:
        return MISSING
    ntype = node.get("type") or "Unknown"
    meta = _meta(node)
    fields = NODE_TIME_FIELDS.get(ntype, DEFAULT_TIME_FIELDS)

    for field in fields:
        ts = clean_ts(meta.get(field))
        if ts is None:
            ts = clean_ts(node.get(field))
        if ts is not None:
            return TimeResolution(ts, f"{ntype}.{field}", ntype in HIGH_CONFIDENCE_TYPES)

    return MISSING


def build_node_time_index(nodes_by_type: dict[str, dict]) -> dict[str, TimeResolution]:
    index: dict[str, TimeResolution] = {}
    for ntype, nodes in nodes_by_type.items():
        for nid, node in nodes.items():
            if not isinstance(node, dict):
                continue
            if node.get("type") is None:
                node = {**node, "type": ntype}
            index[nid] = node_event_time(node)
    return index


class ReportMembership:

    def __init__(self, reports: list[dict], id_alias: dict[str, str] | None = None):
        alias = id_alias or {}
        self._by_node: dict[str, dict[int, float]] = {}
        self.published: list[float | None] = []
        for ridx, rep in enumerate(reports or []):
            ts = clean_ts(rep.get("published_ts"))
            if ts is None:
                ts = clean_ts(rep.get("stix_created_ts"))
            self.published.append(ts)
            if ts is None:
                continue
            for obj in rep.get("object_refs") or rep.get("objects") or []:
                oid = obj.get("id") if isinstance(obj, dict) else obj
                if not oid:
                    continue
                oid = alias.get(oid, oid)
                self._by_node.setdefault(oid, {})[ridx] = ts

    def first_report_ts(self, node_id: str) -> float | None:
        reps = self._by_node.get(node_id)
        return min(reps.values()) if reps else None

    def report_count(self, node_id: str) -> int:
        return len(self._by_node.get(node_id) or ())

    def reports_of(self, node_id: str) -> frozenset[int]:
        return frozenset(self._by_node.get(node_id) or ())

    def first_co_report_ts(self, a: str, b: str) -> float | None:
        ra = self._by_node.get(a)
        rb = self._by_node.get(b)
        if not ra or not rb:
            return None
        if len(ra) > len(rb):
            ra, rb = rb, ra
        common = [ts for ridx, ts in ra.items() if ridx in rb]
        return min(common) if common else None


def edge_event_time(
    edge: dict,
    node_times: dict[str, TimeResolution],
    reports: ReportMembership | None = None,
) -> TimeResolution:
    if "event_ts_source" in edge:
        ts = clean_ts(edge.get("event_ts"))
        if ts is None:
            return MISSING
        return TimeResolution(ts, str(edge["event_ts_source"]),
                              bool(edge.get("event_ts_confident")))

    edge_meta = _meta(edge)
    for key in ("start_time_ts", "start_ts", "first_seen_ts"):
        own = clean_ts(edge.get(key))
        if own is None:
            own = clean_ts(edge_meta.get(key))
        if own is not None:
            return TimeResolution(own, "start_time", True)

    if reports is not None:
        co = reports.first_co_report_ts(edge.get("src"), edge.get("dst"))
        if co is not None:
            return TimeResolution(co, "co_report", True)

    src = node_times.get(edge.get("src")) or MISSING
    dst = node_times.get(edge.get("dst")) or MISSING
    candidates = [r for r in (src, dst) if r.ts is not None]
    if not candidates:
        return MISSING

    latest = max(candidates, key=lambda r: r.ts)
    confident = all(r.confident for r in candidates)
    return TimeResolution(latest.ts, "endpoint_max", confident)


def iso(ts: float | None) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def summarize(resolutions: list[TimeResolution]) -> dict:
    total = len(resolutions)
    timed = [r for r in resolutions if r.ts is not None]
    confident = [r for r in timed if r.confident]
    by_source: dict[str, int] = {}
    for r in resolutions:
        by_source[r.source] = by_source.get(r.source, 0) + 1

    ts_vals = sorted(r.ts for r in timed)
    out = {
        "edges": total,
        "timed": len(timed),
        "timed_frac": round(len(timed) / total, 4) if total else 0.0,
        "confident": len(confident),
        "confident_frac": round(len(confident) / total, 4) if total else 0.0,
        "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
    }
    if ts_vals:
        out["earliest"] = iso(ts_vals[0])
        out["median"] = iso(ts_vals[len(ts_vals) // 2])
        out["latest"] = iso(ts_vals[-1])
        out["distinct_days"] = len({iso(t) for t in ts_vals})
    return out
