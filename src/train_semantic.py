#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import LinkNeighborLoader

import cti_splits
import lp_eval as E
from cti_schema import LP_RELATIONS, MP_ONLY_RELATIONS, et_key, flatten_scalars
from feature_builder_semantic import BERT_DIM, FEATURE_SCHEMA_VERSION, TOTAL_DIM
from lp_common import (
    AP_VULN, CALIBRATION_PATH, DATA_DIR, EDGES_PATH, ENCODER_PATH, EVAL_DIR, META_PATH,
    MODEL_DIR, PREDICTOR_PATH, REPORT_INDEX_PATH, SPLITS_DIR, Encoder, RotatE,
    all_edge_types, ap_vuln_av_compatible, candidate_mask, complete_ei, dump_json,
    edge_index_dict_from, full_graph_embeddings, is_temporally_valid_edge,
    is_valid_dst_node, load_json, load_kb_graph, materialize_lazy, relation_index,
    x_dict_torch,
)


def _env(name, default, cast=float):
    v = os.getenv(name)
    return cast(v) if v not in (None, "") else default


SMOKE = os.getenv("LP_SMOKE", "0") == "1"
SEED = _env("SEED", 42, int)
HIDDEN_DIM = _env("HIDDEN_DIM", 256, int)
OUT_DIM = _env("OUT_DIM", 64, int)
DROP_P = _env("DROP_P", 0.2)
GAMMA = _env("ROTATE_GAMMA", 8.0)
LR = _env("LR", 5e-4)
WEIGHT_DECAY = _env("WEIGHT_DECAY", 1e-4)
MAX_EPOCHS = _env("MAX_EPOCHS", 2 if SMOKE else 60, int)
PATIENCE = _env("PATIENCE", 5, int)
MIN_DELTA = 1e-3
BATCH_SIZE = _env("BATCH_SIZE", 256, int)
NUM_NEIGHBORS = [20, 10]
TRAIN_MP_FRACTION = _env("TRAIN_MP_FRACTION", 0.7)
SRC_ISOLATION_P = _env("SRC_ISOLATION_P", 0.25)
MAX_SUP_PER_REL = _env("MAX_SUP_PER_REL", 2000 if SMOKE else 30000, int)

NEG_RANDOM = _env("NEG_RANDOM", 2, int)
NEG_POPULAR = _env("NEG_POPULAR", 1, int)
NEG_SEMANTIC = _env("NEG_SEMANTIC", 1, int)
SEMANTIC_NEG_WEIGHT = _env("SEMANTIC_NEG_WEIGHT", 0.5)
POP_ALPHA = 0.75
SEM_KNN = 30

VAL_FRAC = 0.15
TEST_FRAC = 0.15
VAL_QUERY_CAP = _env("VAL_QUERY_CAP", 300 if SMOKE else 1500, int)
TEST_QUERY_CAP = _env("TEST_QUERY_CAP", 500 if SMOKE else 5000, int)

MIN_TRAIN_POS = _env("MIN_TRAIN_POS", 300, int)
MIN_EVAL_POS = _env("MIN_EVAL_POS", 50, int)
GATE_MRR_MARGIN = _env("GATE_MRR_MARGIN", 0.05)
CAL_TOPK = _env("CAL_TOPK", 20, int)
MIN_EMIT = _env("MIN_EMIT", 20, int)
TARGET_PRECISIONS = {"high_precision": _env("TARGET_PRECISION", 0.95),
                     "exploratory": _env("EXPLORATORY_PRECISION", 0.80)}
STRICT_TEMPORAL_CONTEXT = os.getenv("STRICT_TEMPORAL_CONTEXT", "1") == "1"
STRICT_TEMPORAL_REPORTS = os.getenv("STRICT_TEMPORAL_REPORTS", "1") == "1"
STRICT_TEMPORAL_CANDIDATES = os.getenv("STRICT_TEMPORAL_CANDIDATES", "1") == "1"
ALLOW_LEGACY_SUPERVISION = os.getenv("ALLOW_LEGACY_SUPERVISION", "0") == "1"

TRAIN_DEVICE = torch.device(os.getenv("TRAIN_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
FULL_GRAPH_DEVICE = os.getenv("FULL_GRAPH_DEVICE", "cpu")
VERIFIED_NEG_PATH = DATA_DIR / "verified_negatives.json"
LP_SUPERVISION_PATH = DATA_DIR / "lp_supervision_edges.json"
FEATURE_MANIFEST_PATH = DATA_DIR / "features_by_type" / "features_manifest.json"
INDUCTIVE_HOLDOUT_PATH = SPLITS_DIR / "inductive_holdout.json"
NAMED_HEADS = {AP_VULN: ["T1190", "T1211", "T1068"]}

torch.manual_seed(SEED)
np.random.seed(SEED)


def log(msg=""):
    print(msg, flush=True)


def load_graph():
    g, _ = load_kb_graph()
    if AP_VULN in g.edges:
        s, d, ts, cf = g.edges[AP_VULN]
        ids = g.node_ids["Attack-Pattern"]
        info = g.node_info["Attack-Pattern"]
        keep = np.array([bool(info[ids[i]].get("ap_vuln_eligible")) for i in s], dtype=bool)
        log(f"  AP→Vulnerability technique allowlist keeps {keep.sum():,}/{len(keep):,} edges")
        g.edges[AP_VULN] = (s[keep], d[keep], ts[keep], cf[keep])
    if AP_VULN in g.edges:
        s, d, ts, cf = g.edges[AP_VULN]
        ap_ids = g.node_ids["Attack-Pattern"]
        ap_info = g.node_info["Attack-Pattern"]
        vuln_ids = g.node_ids["Vulnerability"]
        vuln_info = g.node_info["Vulnerability"]
        keep = np.array([
            ap_vuln_av_compatible(ap_info[ap_ids[si]], vuln_info[vuln_ids[di]])
            for si, di in zip(s, d)
        ], dtype=bool)
        log(f"  AP→Vulnerability attack-vector filter keeps {keep.sum():,}/{len(keep):,} edges")
        g.edges[AP_VULN] = (s[keep], d[keep], ts[keep], cf[keep])

    for et in list(g.edges):
        if et not in LP_RELATIONS:
            continue
        src_t, _, dst_t = et
        src_ids = g.node_ids.get(src_t, [])
        dst_ids = g.node_ids.get(dst_t, [])
        src_info = g.node_info.get(src_t, {})
        dst_info = g.node_info.get(dst_t, {})
        s, d, ts, cf = g.edges[et]
        keep = np.array([
            is_valid_dst_node(dst_t, dst_info.get(dst_ids[di], {})) and
            is_temporally_valid_edge(src_t, src_info.get(src_ids[si], {}),
                                     dst_t, dst_info.get(dst_ids[di], {}))
            for si, di in zip(s, d)
        ], dtype=bool)
        n_dropped = int((~keep).sum())
        if n_dropped:
            log(f"  temporal/validity filter {et}: dropped {n_dropped:,}/{len(keep):,} edges")
            g.edges[et] = (s[keep], d[keep], ts[keep], cf[keep])

    return g


def _hash_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def graph_fingerprint(g) -> str:
    h = hashlib.sha256()
    h.update(FEATURE_SCHEMA_VERSION.encode())
    h.update(str(TOTAL_DIM).encode())
    h.update(_hash_file(Path(EDGES_PATH)).encode())
    h.update(_hash_file(LP_SUPERVISION_PATH).encode())
    h.update(_hash_file(FEATURE_MANIFEST_PATH).encode())
    h.update(json.dumps({
        "seed": SEED, "val_frac": VAL_FRAC, "test_frac": TEST_FRAC,
        "min_eval_pos": MIN_EVAL_POS,
        "strict_context": STRICT_TEMPORAL_CONTEXT,
        "strict_reports": STRICT_TEMPORAL_REPORTS,
        "strict_candidates": STRICT_TEMPORAL_CANDIDATES,
    }, sort_keys=True).encode())
    for et in sorted(g.edges):
        s, d, ts, cf = g.edges[et]
        h.update(repr(et).encode())
        h.update(np.asarray(s, dtype=np.int64).tobytes())
        h.update(np.asarray(d, dtype=np.int64).tobytes())
        h.update(np.asarray(ts, dtype=np.float64).tobytes())
        h.update(np.asarray(cf, dtype=np.bool_).tobytes())
    return h.hexdigest()[:24]


def _supervision_rows_from_graph(g) -> list[dict]:
    rows = []
    for et, (s, d, ts, cf) in g.edges.items():
        if et not in LP_RELATIONS:
            continue
        sids, dids = g.node_ids[et[0]], g.node_ids[et[2]]
        for a, b, t, c in zip(s, d, ts, cf):
            rows.append({
                "src": sids[a], "dst": dids[b], "src_type": et[0],
                "type": et[1], "dst_type": et[2],
                "event_ts": None if np.isnan(t) else float(t),
                "event_ts_source": "graph_builder",
                "event_ts_confident": bool(c),
            })
    return rows


def load_supervision_rows(g) -> list[dict]:
    if not LP_SUPERVISION_PATH.exists():
        if not ALLOW_LEGACY_SUPERVISION:
            raise RuntimeError(
                f"Missing {LP_SUPERVISION_PATH}. Run build_graph_inductive.py first. "
                "Set ALLOW_LEGACY_SUPERVISION=1 only to reproduce the old behaviour."
            )
        log("  ⚠️  lp_supervision_edges.json missing — using legacy LP_RELATIONS from graph")
        return _supervision_rows_from_graph(g)

    valid: dict[tuple, set[tuple[str, str]]] = defaultdict(set)
    for et, (s, d, _, _) in g.edges.items():
        if et not in LP_RELATIONS:
            continue
        sids, dids = g.node_ids[et[0]], g.node_ids[et[2]]
        valid[et].update((sids[a], dids[b]) for a, b in zip(s, d))

    out = []
    dropped = 0
    for r in load_json(LP_SUPERVISION_PATH):
        if r.get("supervision_eligible") is False:
            continue
        et = (r.get("src_type"), r.get("type"), r.get("dst_type"))
        src, dst = r.get("src"), r.get("dst")
        if et not in LP_RELATIONS or not src or not dst or (src, dst) not in valid.get(et, set()):
            dropped += 1
            continue
        out.append({
            "src": src, "dst": dst, "src_type": et[0], "type": et[1],
            "dst_type": et[2], "event_ts": r.get("event_ts"),
            "event_ts_source": r.get("event_ts_source") or "graph_builder",
            "event_ts_confident": bool(r.get("event_ts_confident")),
        })
    log(f"  authoritative LP supervision: {len(out):,} edges" +
        (f" ({dropped:,} excluded by current graph filters)" if dropped else ""))
    if not out:
        raise RuntimeError("authoritative supervision set is empty")
    return out


def get_splits(g, resplit: bool):
    fp = graph_fingerprint(g)
    manifest = cti_splits.load_manifest(SPLITS_DIR)
    if not resplit and manifest.get("graph_fingerprint") == fp:
        splits = cti_splits.load_splits(SPLITS_DIR)
        cutoffs = cti_splits.load_global_cutoffs(SPLITS_DIR)
        log(f"🔒 Reusing persisted splits ({SPLITS_DIR}, fingerprint {fp})")
        return splits, cutoffs

    log("🔒 Computing temporal splits from authoritative supervision edges...")
    lp_edge_dicts = load_supervision_rows(g)
    rels = {(r["src_type"], r["type"], r["dst_type"]) for r in lp_edge_dicts}
    splits, cutoffs = cti_splits.compute_splits(
        lp_edge_dicts, {}, rels, val_frac=VAL_FRAC, test_frac=TEST_FRAC,
        min_eval_edges=MIN_EVAL_POS, seed=SEED)
    cti_splits.assert_no_leakage(splits)
    cti_splits.save_splits(splits, SPLITS_DIR, cutoffs, extra={
        "graph_fingerprint": fp,
        "supervision_file": str(LP_SUPERVISION_PATH),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    })
    return splits, cutoffs


def split_to_idx(g, et, pairs) -> np.ndarray:
    si, di = g.id_to_idx[et[0]], g.id_to_idx[et[2]]
    out = [(si[a], di[b]) for a, b in pairs if a in si and b in di]
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def build_inductive_holdout(g, tr, va, te) -> dict[str, np.ndarray]:
    train_nodes: dict[str, set[int]] = defaultdict(set)
    eval_nodes: dict[str, set[int]] = defaultdict(set)
    for et, arr in tr.items():
        if len(arr):
            train_nodes[et[0]].update(map(int, arr[:, 0]))
            train_nodes[et[2]].update(map(int, arr[:, 1]))
    for pool in (va, te):
        for et, arr in pool.items():
            if len(arr):
                eval_nodes[et[0]].update(map(int, arr[:, 0]))
                eval_nodes[et[2]].update(map(int, arr[:, 1]))

    masks = {}
    audit = {"definition": "eval endpoint absent from all train LP edges; all train context removed",
             "node_types": {}}
    for t in g.x:
        ids = sorted(eval_nodes.get(t, set()) - train_nodes.get(t, set()))
        m = np.zeros(g.num_nodes(t), dtype=bool)
        if ids:
            m[np.asarray(ids, dtype=np.int64)] = True
        masks[t] = m
        audit["node_types"][t] = {
            "count": len(ids),
            "ids": [g.node_ids[t][i] for i in ids],
        }
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    dump_json(audit, INDUCTIVE_HOLDOUT_PATH)
    log(f"  inductive holdout: {sum(int(m.sum()) for m in masks.values()):,} natural unseen entities")
    return masks


def _remove_holdout_incident(et, arr: np.ndarray, holdout: dict[str, np.ndarray]) -> np.ndarray:
    if len(arr) == 0:
        return arr
    keep = ~holdout[et[0]][arr[:, 0]] & ~holdout[et[2]][arr[:, 1]]
    return arr[keep]


def assert_inductive_isolation(mp_edges, holdout):
    leaks = []
    for et, arr in mp_edges.items():
        if len(arr) and (holdout[et[0]][arr[:, 0]].any() or holdout[et[2]][arr[:, 1]].any()):
            leaks.append(et)
    if leaks:
        raise RuntimeError(f"inductive leakage: held-out entities still occur in MP edges: {leaks[:5]}")


def _field(info: dict, key: str):
    if key in info:
        return info.get(key)
    meta = info.get("meta") or info.get("metadata") or {}
    return meta.get(key) if isinstance(meta, dict) else None


def _finite_ts(v) -> float | None:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def build_node_availability(g) -> dict[str, np.ndarray]:
    avail = {t: np.full(g.num_nodes(t), np.inf, dtype=np.float64) for t in g.x}
    keys = ("published_ts", "nvd_published_ts", "valid_from_ts", "first_seen_ts",
            "stix_created_ts", "first_reported_ts")
    for t, ids in g.node_ids.items():
        info_by_id = g.node_info.get(t, {})
        for i, nid in enumerate(ids):
            vals = [_finite_ts(_field(info_by_id.get(nid, {}), k)) for k in keys]
            vals = [x for x in vals if x is not None]
            if vals:
                avail[t][i] = min(vals)
    for et, (s, d, ts, _) in g.edges.items():
        finite = np.isfinite(ts)
        if finite.any():
            np.minimum.at(avail[et[0]], s[finite], ts[finite])
            np.minimum.at(avail[et[2]], d[finite], ts[finite])
    return avail


def candidate_mask_at(g, et, cutoff, availability, *, exclude_holdout=None) -> np.ndarray:
    m = candidate_mask(g, et[2]).copy()
    if STRICT_TEMPORAL_CANDIDATES and cutoff is not None:
        a = availability[et[2]]
        m &= np.isfinite(a) & (a <= float(cutoff))
    if exclude_holdout is not None:
        m &= ~exclude_holdout[et[2]]
    return m


def max_event_ts(g) -> float | None:
    vals = []
    for _, (_, _, ts, _) in g.edges.items():
        x = ts[np.isfinite(ts)]
        if len(x):
            vals.append(float(x.max()))
    return max(vals) if vals else None


class NegativeSampler:

    def __init__(self, g, et, cand_mask, known_train, train_pos, node_reports, verified):
        self.et = et
        self.cand = np.flatnonzero(cand_mask)
        if len(self.cand) == 0:
            raise RuntimeError(f"{et}: no temporally valid training candidates")
        self.known = known_train
        self.node_reports = node_reports
        deg = np.bincount(train_pos[:, 1], minlength=g.num_nodes(et[2])).astype(np.float64)
        p = (deg[self.cand] + 1.0) ** POP_ALPHA
        self.pop_p = p / p.sum()
        self.sem_nn = self._semantic_neighbours(g, et, np.unique(train_pos[:, 1]))
        v = verified.get(et, np.zeros((0, 2), dtype=np.int64))
        if len(v):
            train_src = set(map(int, np.unique(train_pos[:, 0])))
            cand_set = set(map(int, self.cand))
            keep = [int(s) in train_src and int(d) in cand_set and int(d) not in self.known.get(int(s), ())
                    for s, d in v]
            v = v[np.asarray(keep, dtype=bool)]
        self.verified = v

    def _semantic_neighbours(self, g, et, targets) -> dict[int, np.ndarray]:
        if NEG_SEMANTIC <= 0 or len(targets) == 0 or et[2] not in g.x:
            return {}
        X = g.x[et[2]][:, :BERT_DIM]
        cand_cpu = F.normalize(torch.from_numpy(X[self.cand]).float(), dim=1)
        dev = TRAIN_DEVICE if TRAIN_DEVICE.type == "cuda" else torch.device("cpu")
        try:
            return self._knn(X, cand_cpu, targets, dev)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self._knn(X, cand_cpu, targets, torch.device("cpu"))

    def _knn(self, X, cand_cpu, targets, dev) -> dict[int, np.ndarray]:
        cand = cand_cpu.to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)
        out: dict[int, np.ndarray] = {}
        k = min(SEM_KNN + 1, len(self.cand))
        for st in range(0, len(targets), 1024):
            chunk = targets[st:st + 1024]
            q = F.normalize(torch.from_numpy(X[chunk]).float(), dim=1).to(dev, dtype=cand.dtype)
            top = torch.topk(q @ cand.T, k, dim=1).indices.cpu().numpy()
            for t, row in zip(chunk, top):
                nn = self.cand[row]
                out[int(t)] = nn[nn != t][:SEM_KNN]
        return out

    def _plausible(self, s_t, s, d_t, d) -> bool:
        a = self.node_reports.get(s_t, {}).get(int(s))
        if not a:
            return False
        b = self.node_reports.get(d_t, {}).get(int(d))
        return bool(b) and not a.isdisjoint(b)

    def sample(self, pos: np.ndarray, rng: np.random.Generator):
        s_t, _, d_t = self.et
        n = len(pos)
        nc = len(self.cand)
        draws = {
            "random": self.cand[rng.integers(nc, size=(n, max(NEG_RANDOM, 1) * 3))],
            "popular": self.cand[rng.choice(nc, size=(n, max(NEG_POPULAR, 1) * 3), p=self.pop_p)],
        }
        sem = np.empty((n, max(NEG_SEMANTIC, 1) * 3), dtype=np.int64)
        for i, d_true in enumerate(pos[:, 1]):
            nn = self.sem_nn.get(int(d_true))
            sem[i] = (nn[rng.integers(len(nn), size=sem.shape[1])] if nn is not None and len(nn)
                      else self.cand[rng.integers(nc, size=sem.shape[1])])
        draws["semantic"] = sem
        plan = [("random", NEG_RANDOM, 1.0), ("popular", NEG_POPULAR, 1.0),
                ("semantic", NEG_SEMANTIC, SEMANTIC_NEG_WEIGHT)]
        srcs, dsts, w = [], [], []
        for i, s in enumerate(pos[:, 0]):
            known = self.known.get(int(s), ())
            for kind, n_k, weight in plan:
                taken = 0
                for d in draws[kind][i]:
                    if taken >= n_k:
                        break
                    d = int(d)
                    if d in known or self._plausible(s_t, s, d_t, d):
                        continue
                    srcs.append(int(s)); dsts.append(d); w.append(weight)
                    taken += 1
        if len(self.verified):
            take_n = min(len(self.verified), max(n, 1))
            take = rng.choice(len(self.verified), take_n, replace=False)
            vv = self.verified[take]
            srcs.extend(vv[:, 0].tolist()); dsts.extend(vv[:, 1].tolist())
            w.extend([1.0] * len(vv))
        return np.asarray(srcs, dtype=np.int64), np.asarray(dsts, dtype=np.int64), np.asarray(w, dtype=np.float32)

    def popular_batch(self, n, rng):
        return self.cand[rng.choice(len(self.cand), size=n, p=self.pop_p)]


def load_verified_negatives(g) -> dict[tuple, np.ndarray]:
    if not VERIFIED_NEG_PATH.exists():
        return {}
    out: dict[tuple, list] = defaultdict(list)
    for r in load_json(VERIFIED_NEG_PATH):
        et = (r.get("src_type"), r.get("type"), r.get("dst_type"))
        a, b = g.idx(et[0], r.get("src")), g.idx(et[2], r.get("dst"))
        if a is not None and b is not None:
            out[et].append((a, b))
    log(f"  verified negatives: {sum(len(v) for v in out.values()):,}")
    return {et: np.asarray(v, dtype=np.int64) for et, v in out.items()}


def load_node_reports(g, cutoff_ts=None) -> dict[str, dict[int, frozenset]]:
    if not REPORT_INDEX_PATH.exists():
        return {}
    by_node: dict[str, set] = defaultdict(set)
    kept_reports = 0
    for ridx, rep in enumerate(load_json(REPORT_INDEX_PATH)):
        pts = _finite_ts(rep.get("published_ts"))
        if cutoff_ts is not None and STRICT_TEMPORAL_REPORTS:
            if pts is None or pts > float(cutoff_ts):
                continue
        kept_reports += 1
        for oid in rep.get("objects") or []:
            by_node[oid].add(ridx)
    out: dict[str, dict[int, frozenset]] = defaultdict(dict)
    for t, m in g.id_to_idx.items():
        for nid, i in m.items():
            r = by_node.get(nid)
            if r:
                out[t][i] = frozenset(r)
    log(f"  report co-occurrence index: {kept_reports:,} reports available by cutoff")
    return out


def build_hetero(_g, mp_edges: dict[tuple, np.ndarray], x_t: dict[str, torch.Tensor]) -> HeteroData:
    data = HeteroData()
    for t, x in x_t.items():
        data[t].x = x
        data[t].num_nodes = x.shape[0]
    for et, ei in edge_index_dict_from({k: (v[:, 0], v[:, 1]) for k, v in mp_edges.items()}).items():
        if et[0] in x_t and et[2] in x_t:
            data[et].edge_index = ei
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplit", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    log(f"🧠 Train device: {TRAIN_DEVICE} | full-graph device: {FULL_GRAPH_DEVICE} | smoke={SMOKE}")

    g = load_graph()
    if not g.x:
        raise RuntimeError("no features loaded — run data_builder.py")
    splits, cutoffs = get_splits(g, args.resplit)
    cti_splits.report(splits)
    train_end = cutoffs[0] if cutoffs else None

    tr, va, te = {}, {}, {}
    for et, sp in splits.items():
        if et[0] not in g.x or et[2] not in g.x:
            continue
        tr[et], va[et], te[et] = (split_to_idx(g, et, sp.train), split_to_idx(g, et, sp.val),
                                  split_to_idx(g, et, sp.test))

    holdout = build_inductive_holdout(g, tr, va, te)

    status: dict[tuple, dict] = {}
    trainable = []
    for et in sorted(tr):
        n_tr, n_va, n_te = len(tr[et]), len(va[et]), len(te[et])
        ind_va = int(np.sum(holdout[et[0]][va[et][:, 0]] | holdout[et[2]][va[et][:, 1]])) if n_va else 0
        ind_te = int(np.sum(holdout[et[0]][te[et][:, 0]] | holdout[et[2]][te[et][:, 1]])) if n_te else 0
        st = {"n_train": n_tr, "n_val": n_va, "n_test": n_te,
              "n_val_inductive": ind_va, "n_test_inductive": ind_te,
              "split_strategy": splits[et].strategy}
        if n_tr < MIN_TRAIN_POS:
            st.update(trained=False, enabled=False, reason=f"underpowered: {n_tr} train < {MIN_TRAIN_POS}")
        else:
            st["trained"] = True
            trainable.append(et)
        status[et] = st
    if not trainable:
        raise RuntimeError("no relation has enough training positives")
    rel_to_idx = relation_index(LP_RELATIONS)

    context: dict[tuple, np.ndarray] = {}
    for et, (s, d, ts, _) in g.edges.items():
        if et not in MP_ONLY_RELATIONS or et[0] not in g.x or et[2] not in g.x:
            continue
        if train_end is None:
            keep = np.ones(len(s), dtype=bool)
        elif STRICT_TEMPORAL_CONTEXT:
            keep = np.isfinite(ts) & (ts <= train_end)
        else:
            keep = np.isnan(ts) | (ts <= train_end)
        arr = np.stack([s[keep], d[keep]], 1).astype(np.int64, copy=False)
        arr = _remove_holdout_incident(et, arr, holdout)
        context[et] = arr
    log(f"  context edges available by train cutoff: {sum(len(v) for v in context.values()):,}")

    eval_mp = {**context, **{et: v for et, v in tr.items() if len(v)}}
    assert_inductive_isolation(eval_mp, holdout)
    encoder_ets = all_edge_types(eval_mp.keys())
    node_types = sorted(g.x.keys())
    x_t = x_dict_torch(g)
    eval_ei = edge_index_dict_from({k: (v[:, 0], v[:, 1]) for k, v in eval_mp.items()})

    train_known: dict[tuple, dict[int, set]] = {}
    val_known: dict[tuple, dict[int, set]] = {}
    test_known: dict[tuple, dict[int, set]] = {}
    for et in tr:
        kt, kv, ks = defaultdict(set), defaultdict(set), defaultdict(set)
        for s, d in tr[et]:
            kt[int(s)].add(int(d)); kv[int(s)].add(int(d)); ks[int(s)].add(int(d))
        for s, d in va[et]:
            kv[int(s)].add(int(d)); ks[int(s)].add(int(d))
        for s, d in te[et]:
            ks[int(s)].add(int(d))
        train_known[et], val_known[et], test_known[et] = kt, kv, ks

    cold = holdout

    availability = build_node_availability(g)
    val_end = cutoffs[1] if cutoffs and len(cutoffs) > 1 else None
    test_end = max_event_ts(g)
    cand_train, cand_val, cand_test = {}, {}, {}
    for et in tr:
        cand_train[et] = candidate_mask_at(g, et, train_end, availability, exclude_holdout=holdout)
        cand_val[et] = candidate_mask_at(g, et, val_end, availability)
        cand_test[et] = candidate_mask_at(g, et, test_end, availability)
        if len(tr[et]): cand_train[et][tr[et][:, 1]] = True
        if len(va[et]): cand_val[et][va[et][:, 1]] = True
        if len(te[et]): cand_test[et][te[et][:, 1]] = True
        cand_train[et] &= ~holdout[et[2]]

    node_reports = load_node_reports(g, train_end)
    verified = load_verified_negatives(g)
    log("  building negative samplers (train-time candidates and labels only)...")
    samplers = {et: NegativeSampler(g, et, cand_train[et], train_known[et], tr[et], node_reports, verified)
                for et in trainable}

    encoder = Encoder(encoder_ets, node_types, HIDDEN_DIM, OUT_DIM, DROP_P)
    materialize_lazy(encoder, x_t, eval_ei)
    encoder.to(TRAIN_DEVICE)
    predictor = RotatE(len(rel_to_idx), OUT_DIM, GAMMA).to(TRAIN_DEVICE)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()),
                           lr=LR, weight_decay=WEIGHT_DECAY)

    def src_degree_weight(et, pos):
        c = np.bincount(tr[et][:, 0], minlength=g.num_nodes(et[0]))
        return 1.0 / np.maximum(np.log1p(c[pos[:, 0]]), 1.0)

    def val_mrr(z) -> tuple[float, dict]:
        sc = E.GNNScorer(z, predictor.cpu(), rel_to_idx)
        out = {}
        for et in trainable:
            q = va[et]
            if len(q) < MIN_EVAL_POS:
                continue
            if len(q) > VAL_QUERY_CAP:
                q = q[np.random.default_rng(SEED).choice(len(q), VAL_QUERY_CAP, replace=False)]
            ranks = E.filtered_ranks(sc, et, q, val_known[et], cand_val[et])
            out[et] = float(np.mean(1.0 / ranks))
        predictor.to(TRAIN_DEVICE)
        return (float(np.mean(list(out.values()))) if out else 0.0), out

    log("\n🚂 Training (2-layer HeteroSAGE + RotatE)")
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        encoder.train(); predictor.train()
        t0 = time.time()
        mp_edges, sup = dict(context), {}
        for et, arr in tr.items():
            perm = rng.permutation(len(arr))
            n_mp = int(round(len(arr) * TRAIN_MP_FRACTION)) if et in trainable else len(arr)
            mp_edges[et] = arr[perm[:n_mp]]
            if et in trainable:
                s = arr[perm[n_mp:]]
                if len(s) > MAX_SUP_PER_REL:
                    s = s[rng.choice(len(s), MAX_SUP_PER_REL, replace=False)]
                sup[et] = s
        cpu_mp = build_hetero(g, mp_edges, x_t)

        loaders = {}
        for et, pos in sup.items():
            if len(pos) == 0:
                continue
            ns, nd, nw = samplers[et].sample(pos, rng)
            src = np.concatenate([pos[:, 0], ns]); dst = np.concatenate([pos[:, 1], nd])
            y = np.concatenate([np.ones(len(pos)), np.zeros(len(ns))]).astype(np.float32)
            w = np.concatenate([src_degree_weight(et, pos), nw]).astype(np.float32)
            loaders[et] = (LinkNeighborLoader(
                cpu_mp, num_neighbors={k: NUM_NEIGHBORS for k in cpu_mp.edge_types},
                edge_label_index=(et, torch.from_numpy(np.stack([src, dst]))),
                edge_label=torch.arange(len(src)), neg_sampling_ratio=0.0,
                batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
                torch.from_numpy(y), torch.from_numpy(w))

        iters = {et: iter(l[0]) for et, l in loaders.items()}
        total, nb = 0.0, 0
        while iters:
            for et in list(iters):
                try:
                    batch = next(iters[et])
                except StopIteration:
                    del iters[et]
                    continue
                _, y_all, w_all = loaders[et]
                lab_idx = batch[et].edge_label.long()
                y, w = y_all[lab_idx].to(TRAIN_DEVICE), w_all[lab_idx].to(TRAIN_DEVICE)
                eli = batch[et].edge_label_index
                ei = dict(batch.edge_index_dict)
                if SRC_ISOLATION_P > 0:
                    srcs = torch.unique(eli[0])
                    iso = srcs[torch.rand(len(srcs)) < SRC_ISOLATION_P]
                    if len(iso):
                        for k, v in ei.items():
                            m = torch.ones(v.size(1), dtype=torch.bool)
                            if k[0] == et[0]:
                                m &= ~torch.isin(v[0], iso)
                            if k[2] == et[0]:
                                m &= ~torch.isin(v[1], iso)
                            ei[k] = v[:, m]
                xd = {k: v.to(TRAIN_DEVICE) for k, v in batch.x_dict.items()}
                ed = {k: v.to(TRAIN_DEVICE) for k, v in complete_ei(encoder, ei, xd).items()}
                z = encoder(xd, ed)
                rel = torch.full((eli.size(1),), rel_to_idx[et], dtype=torch.long, device=TRAIN_DEVICE)
                logits = predictor(z[et[0]][eli[0].to(TRAIN_DEVICE)], z[et[2]][eli[1].to(TRAIN_DEVICE)], rel)
                loss = F.binary_cross_entropy_with_logits(logits, y, weight=w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 5.0)
                opt.step()
                total += loss.item(); nb += 1

        del loaders, iters, cpu_mp
        gc.collect()
        z = full_graph_embeddings(encoder, x_t, eval_ei, device=FULL_GRAPH_DEVICE)
        macro, per = val_mrr(z)
        del z
        history.append({"epoch": epoch, "train_loss": total / max(nb, 1), "val_macro_mrr": macro,
                        "val_mrr": {et_key(k): v for k, v in per.items()}})
        log(f"Epoch {epoch:03d} | loss={total/max(nb,1):.4f} | val macro-MRR={macro:.4f} | "
            f"{time.time()-t0:.0f}s")
        if macro > best + MIN_DELTA:
            best, best_epoch, bad = macro, epoch, 0
            best_state = {"encoder": copy.deepcopy(encoder.state_dict()),
                          "predictor": copy.deepcopy(predictor.state_dict())}
            log("  ✓ new best")
        else:
            bad += 1
            if bad >= PATIENCE:
                log("  early stopping")
                break
    encoder.load_state_dict(best_state["encoder"]); predictor.load_state_dict(best_state["predictor"])
    encoder.cpu().eval(); predictor.cpu().eval()

    log("\n📏 Final evaluation on the training snapshot (MP = train + context)")
    z = full_graph_embeddings(encoder, x_t, eval_ei, device=FULL_GRAPH_DEVICE)
    gnn = E.GNNScorer(z, predictor, rel_to_idx)
    gnn_noreL = E.GNNScorer(z, predictor, rel_to_idx, identity_relation=True, name="gnn_identity_relation")
    train_deg = {et: np.bincount(tr[et][:, 1], minlength=g.num_nodes(et[2])) for et in tr}
    pop = E.PopularityScorer(train_deg)
    bert = E.BertSimScorer({t: x[:, :BERT_DIM] for t, x in g.x.items()})
    log("  training shallow RotatE baseline (no GNN)...")
    shallow_z, shallow_pred = E.train_shallow_rotate(
        {et: tr[et] for et in trainable}, {t: g.num_nodes(t) for t in g.x}, rel_to_idx,
        train_known, cand_train, dim=OUT_DIM, epochs=3 if SMOKE else 30,
        device="cuda" if torch.cuda.is_available() else "cpu", seed=SEED)
    shallow = E.ShallowRotatEScorer(shallow_z, shallow_pred, rel_to_idx)
    scorers = [gnn, pop, bert, shallow]

    def cap(q, n, seed):
        return q if len(q) <= n else q[np.random.default_rng(seed).choice(len(q), n, replace=False)]

    metrics: dict = {"relations": {}}
    calibrators: dict[tuple, dict | None] = {}
    for et in trainable:
        st = status[et]
        log(f"  {et}")
        rel_m = {"val": {}, "test": {}}
        for split_name, q_all in (("val", va[et]), ("test", te[et])):
            limit = VAL_QUERY_CAP if split_name == "val" else TEST_QUERY_CAP
            q = cap(q_all, limit, SEED + (1 if split_name == "val" else 2))
            known = val_known[et] if split_name == "val" else test_known[et]
            cmask = cand_val[et] if split_name == "val" else cand_test[et]
            for sc in scorers:
                rel_m[split_name][sc.name] = E.evaluate_relation(
                    sc, et, q, known, cmask, cold[et[0]], cold[et[2]])
        rel_m["test"]["gnn_identity_relation"] = E.evaluate_relation(
            gnn_noreL, et, cap(te[et], TEST_QUERY_CAP, SEED + 2), test_known[et], cand_test[et],
            cold[et[0]], cold[et[2]])

        tq = cap(te[et], 2000, SEED + 2)
        src_pool = np.unique(tr[et][:, 0])
        sample_src = src_pool[np.random.default_rng(SEED).choice(len(src_pool), min(200, len(src_pool)), replace=False)] \
            if len(src_pool) else src_pool
        bias = {}
        for sc in scorers:
            bias[sc.name] = {
                "degree": E.degree_bias(sc, et, sample_src, train_deg[et], cand_test[et]),
                "head_swap": E.head_swap(sc, et, tq, src_pool, cand_test[et], test_known[et]),
            }
        if et in NAMED_HEADS:
            heads = {}
            for mid in NAMED_HEADS[et]:
                heads[mid] = next((g.id_to_idx[et[0]][nid] for nid, inf in g.node_info[et[0]].items()
                                   if mid in [x.upper() for x in flatten_scalars(inf.get("mitre_id"))]), None)
            bias["named_heads"] = {sc.name: E.named_heads(sc, et, heads, cand_test[et]) for sc in (gnn, bert)}
        rel_m["bias"] = bias

        val_pos = defaultdict(set)
        for s, d in va[et]:
            val_pos[int(s)].add(int(d))
        test_pos = defaultdict(set)
        for s, d in te[et]:
            test_pos[int(s)].add(int(d))
        val_pool = E.topk_pool(gnn, et, val_pos, train_known[et], cand_val[et], k=CAL_TOPK)
        test_excl = {s: train_known[et].get(s, set()) | val_pos.get(s, set()) for s in test_pos}
        test_pool = E.topk_pool(gnn, et, test_pos, test_excl, cand_test[et], k=CAL_TOPK)
        cal = E.fit_calibrator(val_pool["scores"], val_pool["labels"])
        calibrators[et] = cal
        cal_m = {"calibrator": None if cal is None else {k: v for k, v in cal.items() if k not in ("x", "y")}}
        thresholds = {}
        if cal is not None:
            pv = E.apply_calibrator(cal, val_pool["scores"])
            pt = E.apply_calibrator(cal, test_pool["scores"])
            cal_m["val"] = E.calibration_report(pv, val_pool["labels"])
            cal_m["test"] = E.calibration_report(pt, test_pool["labels"])
            for mode, target in TARGET_PRECISIONS.items():
                sel = E.select_threshold(pv, val_pool["labels"], val_pool["n_pos_total"], target, MIN_EMIT)
                if sel.get("threshold") is not None:
                    m = pt >= sel["threshold"]
                    sel["test_precision"] = float(test_pool["labels"][m].mean()) if m.any() else None
                    sel["test_emitted"] = int(m.sum())
                    sel["test_recall"] = float(test_pool["labels"][m].sum() / max(test_pool["n_pos_total"], 1))
                thresholds[mode] = sel
        cal_m["thresholds"] = thresholds
        rel_m["calibration"] = cal_m

        v = rel_m["val"]
        g_mrr = v["gnn"]["all"].get("mrr", 0.0)
        base_best = max(v[s.name]["all"].get("mrr", 0.0) for s in scorers[1:])
        reasons = []
        if st["n_val"] < MIN_EVAL_POS or st["n_test"] < MIN_EVAL_POS:
            reasons.append(f"unevaluable: val={st['n_val']} test={st['n_test']} < {MIN_EVAL_POS}")
        if g_mrr < base_best * (1.0 + GATE_MRR_MARGIN):
            reasons.append(f"gnn val MRR {g_mrr:.4f} does not beat best baseline {base_best:.4f} "
                           f"by {GATE_MRR_MARGIN:.0%}")
        if cal is None:
            reasons.append("too few validation positives in top-k pool to calibrate")
        modes = {mode: (not reasons and thresholds.get(mode, {}).get("threshold") is not None)
                 for mode in TARGET_PRECISIONS}
        if not reasons and not modes["high_precision"]:
            reasons.append(f"no operating point at precision {TARGET_PRECISIONS['high_precision']}")
        st.update(enabled=modes["high_precision"], enabled_modes=modes,
                  reason="; ".join(reasons) if reasons else "passed",
                  val_mrr_gnn=g_mrr, val_mrr_best_baseline=base_best,
                  test_mrr_gnn=rel_m["test"]["gnn"]["all"].get("mrr"))
        metrics["relations"][et_key(et)] = rel_m
        log(f"    val MRR gnn={g_mrr:.4f} best-baseline={base_best:.4f} | "
            f"test MRR gnn={st['test_mrr_gnn'] or 0:.4f} | modes={modes} | {st['reason']}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), ENCODER_PATH)
    torch.save(predictor.state_dict(), PREDICTOR_PATH)
    calibration = {"format_version": 1, "cal_topk": CAL_TOPK, "target_precisions": TARGET_PRECISIONS,
                   "relations": {}}
    for et in trainable:
        rm = metrics["relations"][et_key(et)]
        calibration["relations"][et_key(et)] = {
            "calibrator": calibrators.get(et),
            "thresholds": {m: t.get("threshold") for m, t in rm["calibration"]["thresholds"].items()},
        }
    dump_json(calibration, CALIBRATION_PATH)
    meta = {
        "format_version": 6,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_dim": TOTAL_DIM,
        "encoder_edge_types": [list(et) for et in encoder_ets],
        "node_types": node_types,
        "rel_to_idx": {et_key(k): v for k, v in rel_to_idx.items()},
        "hyperparams": {"hidden_dim": HIDDEN_DIM, "out_dim": OUT_DIM, "dropout": DROP_P,
                        "gamma": GAMMA, "lr": LR, "weight_decay": WEIGHT_DECAY,
                        "batch_size": BATCH_SIZE, "num_neighbors": NUM_NEIGHBORS,
                        "train_mp_fraction": TRAIN_MP_FRACTION, "src_isolation_p": SRC_ISOLATION_P,
                        "negatives": {"random": NEG_RANDOM, "popular": NEG_POPULAR,
                                      "semantic": NEG_SEMANTIC, "semantic_weight": SEMANTIC_NEG_WEIGHT,
                                      "co_reported_pairs_excluded": True,
                                      "verified_file": str(VERIFIED_NEG_PATH.name)}},
        "splits": {"dir": str(SPLITS_DIR.relative_to(DATA_DIR.parent)),
                   "graph_fingerprint": graph_fingerprint(g),
                   "supervision_file": str(LP_SUPERVISION_PATH.name),
                   "train_end_ts": cutoffs[0] if cutoffs else None,
                   "val_end_ts": cutoffs[1] if cutoffs else None,
                   "test_end_ts": test_end,
                   "inductive_definition": "eval endpoint absent from all train LP edges; train context incident to it removed",
                   "inductive_holdout_file": str(INDUCTIVE_HOLDOUT_PATH.name),
                   "inductive_holdout_nodes": int(sum(m.sum() for m in holdout.values())),
                   "strict_temporal_context": STRICT_TEMPORAL_CONTEXT,
                   "strict_temporal_reports": STRICT_TEMPORAL_REPORTS,
                   "strict_temporal_candidates": STRICT_TEMPORAL_CANDIDATES},
        "best_epoch": best_epoch, "best_val_macro_mrr": best, "history": history,
        "relation_status": {et_key(k): v for k, v in status.items()},
        "smoke": SMOKE,
    }
    dump_json(meta, META_PATH)
    metrics["relation_status"] = meta["relation_status"]
    metrics["history"] = history
    dump_json(metrics, EVAL_DIR / "lp_metrics.json")
    write_report(metrics, meta, EVAL_DIR / "lp_report.md")
    log(f"\n💾 Model → {MODEL_DIR}\n📊 Metrics → {EVAL_DIR/'lp_metrics.json'} / lp_report.md")
    log(f"✅ Done in {(time.time()-t_start)/60:.1f} min")


def _f(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def write_report(metrics: dict, meta: dict, path: Path):
    L = ["# Link-prediction evaluation", "",
         f"Split cut-offs: train ≤ {meta['splits'].get('train_end_ts')}, "
         f"val ≤ {meta['splits'].get('val_end_ts')} (epoch seconds). Best epoch {meta['best_epoch']}.", "",
         "## Relation status", "",
         "| relation | split | train/val/test | inductive val/test | served | reason |",
         "|---|---|---|---|---|---|"]
    for k, st in sorted(meta["relation_status"].items()):
        L.append(f"| {k} | {st.get('split_strategy')} | {st['n_train']}/{st['n_val']}/{st['n_test']} | "
                 f"{st.get('n_val_inductive', 0)}/{st.get('n_test_inductive', 0)} | "
                 f"{'yes' if st.get('enabled') else 'no'} | {st.get('reason')} |")
    L += ["", "## Test ranking (filtered), GNN vs baselines", "",
          "| relation | scorer | MRR | H@1 | H@3 | H@10 | MRR kb-known | MRR inductive (n) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, rm in sorted(metrics["relations"].items()):
        for name, m in rm["test"].items():
            a, kb, ind = m["all"], m.get("kb_known", {}), m.get("inductive", {})
            L.append(f"| {k} | {name} | {_f(a.get('mrr'))} | {_f(a.get('hits@1'))} | {_f(a.get('hits@3'))} | "
                     f"{_f(a.get('hits@10'))} | {_f(kb.get('mrr'))} | {_f(ind.get('mrr'))} ({ind.get('n', 0)}) |")
    L += ["", "## Bias / sensitivity (test)", "",
          "| relation | scorer | ρ(score, degree) | top-10 Jaccard true vs swapped head | MRR true head | MRR swapped |",
          "|---|---|---|---|---|---|"]
    for k, rm in sorted(metrics["relations"].items()):
        for name, b in rm["bias"].items():
            if name == "named_heads":
                continue
            d, h = b.get("degree", {}), b.get("head_swap", {})
            L.append(f"| {k} | {name} | {_f(d.get('spearman_mean_score_vs_degree'), 3)} | "
                     f"{_f(h.get('topk_jaccard_orig_vs_swapped'), 3)} | {_f(h.get('mrr_true_head'))} | "
                     f"{_f(h.get('mrr_swapped_head'))} |")
        if "named_heads" in rm["bias"]:
            L.append(f"\nNamed heads {k}: `{json.dumps(rm['bias']['named_heads'])}`\n")
    L += ["", "## Calibration & operating points (GNN)", "",
          "| relation | method | val ECE | test ECE | test Brier | mode | threshold | val prec | test prec | test recall |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, rm in sorted(metrics["relations"].items()):
        c = rm["calibration"]
        meth = (c.get("calibrator") or {}).get("method", "none")
        for mode, t in (c.get("thresholds") or {"—": {}}).items():
            L.append(f"| {k} | {meth} | {_f(c.get('val', {}).get('ece'), 3)} | {_f(c.get('test', {}).get('ece'), 3)} | "
                     f"{_f(c.get('test', {}).get('brier'), 3)} | {mode} | {_f(t.get('threshold'), 3)} | "
                     f"{_f(t.get('precision'), 3)} | {_f(t.get('test_precision'), 3)} | {_f(t.get('test_recall'), 3)} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
