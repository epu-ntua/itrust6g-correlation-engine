#!/usr/bin/env python3

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import cti_time as T

SCHEMA = "cti_splits_v2"

DEFAULT_MIN_TIMED_FRAC = 0.30

DEFAULT_MIN_DISTINCT_DAYS = 30

DEFAULT_MIN_EVAL_EDGES = 50

TEMPORAL_STRATEGIES = frozenset({"temporal", "temporal_global", "temporal_relation"})


@dataclass
class RelationSplit:
    relation: tuple[str, str, str]
    strategy: str
    train: list[tuple[str, str]] = field(default_factory=list)
    val: list[tuple[str, str]] = field(default_factory=list)
    test: list[tuple[str, str]] = field(default_factory=list)
    train_end_ts: float | None = None
    val_end_ts: float | None = None
    coverage: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.val), len(self.test)

    @property
    def is_temporal(self) -> bool:
        return self.strategy in TEMPORAL_STRATEGIES


def compute_global_cutoffs(
    timed_by_relation: dict[tuple, list[float]],
    *,
    val_frac: float,
    test_frac: float,
) -> tuple[float, float] | None:
    pts: list[tuple[float, float]] = []
    for ts_list in timed_by_relation.values():
        if not ts_list:
            continue
        w = 1.0 / len(ts_list)
        pts.extend((t, w) for t in ts_list)
    if not pts:
        return None
    pts.sort()
    total = sum(w for _, w in pts)
    q_train = total * (1.0 - val_frac - test_frac)
    q_val = total * (1.0 - test_frac)
    acc = 0.0
    t_train = t_val = None
    for t, w in pts:
        acc += w
        if t_train is None and acc >= q_train:
            t_train = t
        if t_val is None and acc >= q_val:
            t_val = t
            break
    if t_train is None or t_val is None or t_val <= t_train:
        return None
    return t_train, t_val


def compute_relation_split(
    relation: tuple[str, str, str],
    edges: list[dict],
    node_times: dict[str, T.TimeResolution],
    *,
    val_frac: float,
    test_frac: float,
    min_timed_frac: float = DEFAULT_MIN_TIMED_FRAC,
    min_distinct_days: int = DEFAULT_MIN_DISTINCT_DAYS,
    min_eval_edges: int = DEFAULT_MIN_EVAL_EDGES,
    global_cutoffs: tuple[float, float] | None = None,
    reports: T.ReportMembership | None = None,
    seed: int = 42,
) -> RelationSplit:
    resolutions = [T.edge_event_time(e, node_times, reports) for e in edges]
    coverage = T.summarize(resolutions)

    timed: list[tuple[float, tuple[str, str]]] = []
    untimed: list[tuple[str, str]] = []
    for e, r in zip(edges, resolutions):
        pair = (e["src"], e["dst"])
        if r.ts is None:
            untimed.append(pair)
        else:
            timed.append((r.ts, pair))

    notes: list[str] = []
    distinct_days = coverage.get("distinct_days", 0)
    timed_frac = coverage.get("timed_frac", 0.0)

    usable = (
        timed_frac >= min_timed_frac
        and distinct_days >= min_distinct_days
        and len(timed) >= 10
    )

    if not usable:
        if timed_frac < min_timed_frac:
            notes.append(
                f"timed_frac={timed_frac:.3f} below min {min_timed_frac}"
            )
        if distinct_days < min_distinct_days:
            notes.append(
                f"distinct_days={distinct_days} below min {min_distinct_days} "
                f"(times cluster on bulk-import dates)"
            )
        rng = random.Random(seed)
        allpairs = [p for _, p in timed] + untimed
        rng.shuffle(allpairs)
        n = len(allpairs)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        return RelationSplit(
            relation=relation,
            strategy="random_no_time_signal",
            test=allpairs[:n_test],
            val=allpairs[n_test:n_test + n_val],
            train=allpairs[n_test + n_val:],
            coverage=coverage,
            notes=notes,
        )

    if untimed:
        notes.append(f"{len(untimed):,} untimed edges assigned to train only")

    if global_cutoffs is not None:
        t_train, t_val = global_cutoffs
        g_train = [(ts, p) for ts, p in timed if ts <= t_train]
        g_val = [(ts, p) for ts, p in timed if t_train < ts <= t_val]
        g_test = [(ts, p) for ts, p in timed if ts > t_val]
        if len(g_val) >= min_eval_edges and len(g_test) >= min_eval_edges and g_train:
            return RelationSplit(
                relation=relation,
                strategy="temporal_global",
                train=[p for _, p in g_train] + untimed,
                val=[p for _, p in g_val],
                test=[p for _, p in g_test],
                train_end_ts=t_train,
                val_end_ts=t_val,
                coverage=coverage,
                notes=notes,
            )
        notes.append(
            f"global clock leaves val={len(g_val)} test={len(g_test)} "
            f"(< {min_eval_edges}); using this relation's own quantiles"
        )

    timed.sort(key=lambda x: x[0])
    n = len(timed)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test

    train_part = timed[:n_train]
    val_part = timed[n_train:n_train + n_val]
    test_part = timed[n_train + n_val:]

    if train_part and val_part:
        boundary = train_part[-1][0]
        while val_part and val_part[0][0] == boundary:
            train_part.append(val_part.pop(0))
    if val_part and test_part:
        boundary = val_part[-1][0]
        while test_part and test_part[0][0] == boundary:
            val_part.append(test_part.pop(0))
    elif train_part and test_part and not val_part:
        boundary = train_part[-1][0]
        while test_part and test_part[0][0] == boundary:
            train_part.append(test_part.pop(0))

    return RelationSplit(
        relation=relation,
        strategy="temporal_relation",
        train=[p for _, p in train_part] + untimed,
        val=[p for _, p in val_part],
        test=[p for _, p in test_part],
        train_end_ts=train_part[-1][0] if train_part else None,
        val_end_ts=val_part[-1][0] if val_part else None,
        coverage=coverage,
        notes=notes,
    )


def compute_splits(
    edges: list[dict],
    nodes_by_type: dict[str, dict],
    relations: set[tuple[str, str, str]],
    *,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    min_timed_frac: float = DEFAULT_MIN_TIMED_FRAC,
    min_distinct_days: int = DEFAULT_MIN_DISTINCT_DAYS,
    min_eval_edges: int = DEFAULT_MIN_EVAL_EDGES,
    reports: T.ReportMembership | None = None,
    use_global_clock: bool = True,
    seed: int = 42,
) -> tuple[dict[tuple[str, str, str], RelationSplit], tuple[float, float] | None]:
    node_times = T.build_node_time_index(nodes_by_type)

    by_relation: dict[tuple, list[dict]] = {}
    for e in edges:
        trip = (e.get("src_type"), e.get("type"), e.get("dst_type"))
        if trip in relations:
            by_relation.setdefault(trip, []).append(e)

    cutoffs = None
    if use_global_clock:
        timed_by_rel: dict[tuple, list[float]] = {}
        for trip, rel_edges in by_relation.items():
            res = [T.edge_event_time(e, node_times, reports) for e in rel_edges]
            summary = T.summarize(res)
            if (summary.get("timed_frac", 0.0) >= min_timed_frac
                    and summary.get("distinct_days", 0) >= min_distinct_days):
                timed_by_rel[trip] = [r.ts for r in res if r.ts is not None]
        cutoffs = compute_global_cutoffs(
            timed_by_rel, val_frac=val_frac, test_frac=test_frac
        )

    out: dict[tuple, RelationSplit] = {}
    for trip in sorted(relations):
        rel_edges = by_relation.get(trip, [])
        if not rel_edges:
            continue
        out[trip] = compute_relation_split(
            trip, rel_edges, node_times,
            val_frac=val_frac, test_frac=test_frac,
            min_timed_frac=min_timed_frac,
            min_distinct_days=min_distinct_days,
            min_eval_edges=min_eval_edges,
            global_cutoffs=cutoffs,
            reports=reports,
            seed=seed,
        )
    return out, cutoffs


def assert_no_leakage(splits: dict[tuple, RelationSplit]) -> None:
    for trip, sp in splits.items():
        tr, va, te = set(sp.train), set(sp.val), set(sp.test)
        overlaps = [
            ("train", "val", tr & va),
            ("train", "test", tr & te),
            ("val", "test", va & te),
        ]
        for a, b, inter in overlaps:
            if inter:
                raise AssertionError(
                    f"{trip}: {len(inter)} edges leak between {a} and {b} "
                    f"(e.g. {next(iter(inter))})"
                )


def save_splits(
    splits: dict[tuple, RelationSplit],
    out_dir: Path,
    global_cutoffs: tuple[float, float] | None = None,
    extra: dict | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "global_cutoffs": (
            {"train_end_ts": global_cutoffs[0], "val_end_ts": global_cutoffs[1],
             "train_end": T.iso(global_cutoffs[0]), "val_end": T.iso(global_cutoffs[1])}
            if global_cutoffs else None
        ),
        "relations": {},
        **(extra or {}),
    }
    for trip, sp in sorted(splits.items()):
        slug = "__".join(trip).replace("/", "-")
        payload = asdict(sp)
        payload["relation"] = list(trip)
        (out_dir / f"{slug}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        manifest["relations"][slug] = {
            "relation": list(trip),
            "strategy": sp.strategy,
            "sizes": {"train": len(sp.train), "val": len(sp.val), "test": len(sp.test)},
            "train_end": T.iso(sp.train_end_ts),
            "val_end": T.iso(sp.val_end_ts),
            "coverage": sp.coverage,
            "notes": sp.notes,
        }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_manifest(out_dir: Path) -> dict:
    p = out_dir / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_global_cutoffs(out_dir: Path) -> tuple[float, float] | None:
    gc = load_manifest(out_dir).get("global_cutoffs")
    if not gc:
        return None
    return float(gc["train_end_ts"]), float(gc["val_end_ts"])


def load_splits(out_dir: Path) -> dict[tuple, RelationSplit]:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise RuntimeError(
            f"split manifest schema {manifest.get('schema')!r} != {SCHEMA!r}; "
            f"delete {out_dir} to regenerate"
        )
    out: dict[tuple, RelationSplit] = {}
    for slug in manifest.get("relations", {}):
        payload = json.loads((out_dir / f"{slug}.json").read_text(encoding="utf-8"))
        trip = tuple(payload["relation"])
        out[trip] = RelationSplit(
            relation=trip,
            strategy=payload["strategy"],
            train=[tuple(p) for p in payload["train"]],
            val=[tuple(p) for p in payload["val"]],
            test=[tuple(p) for p in payload["test"]],
            train_end_ts=payload.get("train_end_ts"),
            val_end_ts=payload.get("val_end_ts"),
            coverage=payload.get("coverage") or {},
            notes=payload.get("notes") or [],
        )
    return out


def report(splits: dict[tuple, RelationSplit]) -> None:
    print(f"\n{'relation':<52} {'strategy':<24} {'train':>8} {'val':>7} {'test':>7}  window")
    print("-" * 122)
    temporal = non_temporal = 0
    for trip, sp in sorted(splits.items()):
        tr, va, te = sp.sizes
        if sp.is_temporal:
            temporal += 1
            window = f"<= {T.iso(sp.train_end_ts)} | <= {T.iso(sp.val_end_ts)} | later"
            if sp.strategy == "temporal_relation":
                window += "  (own clock)"
        else:
            non_temporal += 1
            window = "RANDOM - no temporal claim"
        name = f"{trip[0]} -{trip[1]}-> {trip[2]}"
        print(f"{name:<52} {sp.strategy:<24} {tr:>8,} {va:>7,} {te:>7,}  {window}")
        for note in sp.notes:
            print(f"{'':<52} note: {note}")
    print("-" * 122)
    print(f"{temporal} relation(s) split temporally, {non_temporal} randomly "
          f"(random ones must not be reported as temporal generalisation)")
