#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import use_case_priors
from cti_schema import (
    EVIDENCE_TYPES, OBSERVABLE_TYPES, cves_in_text, et_from_key, et_key, flatten_scalars,
    is_valid_stix_sro, norm_type, to_stix_type,
)
from feature_builder_semantic import BERT_DIM, TOTAL_DIM
from lp_common import (
    AP_VULN, DATA_DIR, Encoder, RotatE, ap_vuln_av_compatible, inductive_embeddings,
    is_temporally_valid_edge, is_valid_dst_node, load_json,
)

DEFAULT_GRAPH_PATH = DATA_DIR / "inference_graph.json"
DEFAULT_OUT_PATH = DATA_DIR / "enriched_bundle.json"
DEFAULT_CACHE = DATA_DIR / "inference_cache" / "full"

INFERENCE_MODE = os.getenv("INFERENCE_MODE", "high_precision").strip().lower()
INFERENCE_FORCE_ENABLE = os.getenv("INFERENCE_FORCE_ENABLE", "0") == "1"
TOP_K = int(os.getenv("INFERENCE_TOP_K", "2"))
MAX_PER_RELATION = int(os.getenv("INFERENCE_MAX_PER_RELATION", "1"))
MAX_TOTAL_PREDICTIONS = int(os.getenv("INFERENCE_MAX_TOTAL", "2"))
_SKIP_COA_AP = os.getenv("INFERENCE_INCLUDE_COA_AP", "0") != "1"
INVESTIGATION_TOP_K = 5
EXPANSION_MAX_FANOUT = 200
REVERSE_RELATIONS = frozenset({
    ("Malware", "uses", "Attack-Pattern"), ("Intrusion-Set", "uses", "Attack-Pattern"),
    ("Tool", "uses", "Attack-Pattern"), ("Campaign", "uses", "Attack-Pattern"),
    ("Intrusion-Set", "uses", "Malware"),
})
BEHAVIOURAL_RELS = frozenset({"indicates", "uses", "targets", "related-to"})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._+-]{3,}")
_PRODUCT_STOPWORDS = {
    "software", "application", "service", "server", "client", "system", "device",
    "network", "product", "platform", "version", "versions", "http", "https", "login",
    "authentication", "windows", "linux", "android", "apple", "microsoft", "google",
    "apache", "database", "traffic", "security", "event", "detected", "source",
    "destination", "report", "attack", "anomaly", "netflow", "recommended",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class CorrelationEngine:
    def __init__(self, cache_dir: Path = DEFAULT_CACHE, mode: str = INFERENCE_MODE,
                 scorer: str = "gnn", record_scores: bool = False):
        cache_dir = Path(cache_dir)
        if not (cache_dir / "kb_state.pt").exists():
            raise FileNotFoundError(
                f"No inference cache at {cache_dir}. Run train_semantic.py then "
                f"export_inference_cache.py.")
        self.mode = mode if mode in ("high_precision", "exploratory") else "high_precision"
        self.scorer = scorer
        self.record_scores = record_scores
        self.meta = load_json(cache_dir / "model_meta.json")
        self.calibration = load_json(cache_dir / "calibration.json")
        state = torch.load(cache_dir / "kb_state.pt", map_location="cpu", weights_only=False)
        with open(cache_dir / "kb_nodes.pkl", "rb") as f:
            nodes = pickle.load(f)
        self.node_ids: dict[str, list[str]] = nodes["node_ids"]
        self.node_info: dict[str, dict[str, dict]] = nodes["node_info"]
        self.id_to_idx = {t: {nid: i for i, nid in enumerate(ids)} for t, ids in self.node_ids.items()}
        self.z: dict[str, torch.Tensor] = state["z"]
        self.h1: dict[str, torch.Tensor] = state["h1"]
        self.dst_degree = {et_from_key(k): v for k, v in state["dst_degree"].items()}
        self.features = {p.stem: np.load(p, mmap_mode="r") for p in (cache_dir / "features").glob("*.npy")}

        hp = self.meta["hyperparams"]
        ets = [tuple(e) for e in self.meta["encoder_edge_types"]]
        self.encoder = Encoder(ets, self.meta["node_types"], hp["hidden_dim"], hp["out_dim"], hp["dropout"])
        self._materialize(ets)
        self.encoder.load_state_dict(torch.load(cache_dir / "encoder.pt", map_location="cpu"), strict=True)
        self.encoder.eval()
        self.rel_to_idx = {et_from_key(k): v for k, v in self.meta["rel_to_idx"].items()}
        self.predictor = RotatE(len(self.rel_to_idx), hp["out_dim"], hp["gamma"])
        self.predictor.load_state_dict(torch.load(cache_dir / "predictor.pt", map_location="cpu"))
        self.predictor.eval()
        self.status = {et_from_key(k): v for k, v in self.meta["relation_status"].items()}

        self.known: dict[tuple, dict[int, set]] = {}
        self.known_rev: dict[tuple, dict[int, set]] = {}
        for k, arr in state["known_edges"].items():
            et = et_from_key(k)
            fwd, rev = defaultdict(set), defaultdict(set)
            for s, d in arr:
                fwd[int(s)].add(int(d)); rev[int(d)].add(int(s))
            self.known[et], self.known_rev[et] = fwd, rev
        self._csr: dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]] = defaultdict(list)
        self.mp_degree = {t: np.zeros(len(ids), dtype=np.int64) for t, ids in self.node_ids.items()}
        for k, arr in state["mp_edges"].items():
            et = et_from_key(k)
            arr = np.asarray(arr, dtype=np.int64)
            for a_col, b_col, t_a, t_b, rel in ((0, 1, et[0], et[2], et[1]),
                                                (1, 0, et[2], et[0], "rev_" + et[1])):
                order = np.argsort(arr[:, a_col], kind="stable")
                self._csr[t_a].append((rel, t_b, arr[order, a_col], arr[order, b_col]))
                np.add.at(self.mp_degree[t_a], arr[:, a_col], 1)
        self._build_indexes()

    def neighbours(self, t: str, i: int) -> list[tuple[str, str, int]]:
        out = []
        for rel, t_b, keys, vals in self._csr.get(t, ()):
            lo, hi = np.searchsorted(keys, i, "left"), np.searchsorted(keys, i, "right")
            out.extend((rel, t_b, int(v)) for v in vals[lo:hi])
        return out

    def _materialize(self, ets):
        tiny_x = {t: torch.zeros((1, TOTAL_DIM)) for t in self.meta["node_types"]}
        tiny_e = {et: torch.zeros((2, 1), dtype=torch.long) for et in ets
                  if et[0] in tiny_x and et[2] in tiny_x}
        with torch.no_grad():
            self.encoder(tiny_x, tiny_e)

    def _build_indexes(self):
        self.name_index: dict[str, dict[str, int]] = defaultdict(dict)
        self.product_index: dict[str, set[int]] = defaultdict(set)
        self.cve_index: dict[str, int] = {}
        for t, infos in self.node_info.items():
            idx = self.id_to_idx[t]
            for nid, info in infos.items():
                i = idx[nid]
                for nm in flatten_scalars(info.get("name")):
                    self.name_index[t].setdefault(nm.lower(), i)
                for al in info.get("aliases") or []:
                    self.name_index[t].setdefault(al, i)
                for v in info.get("ioc_values") or []:
                    self.name_index[t].setdefault(v, i)
                if t == "Vulnerability":
                    for nm in flatten_scalars(info.get("name")):
                        if nm.upper().startswith("CVE-"):
                            self.cve_index[nm.upper()] = i
                    for p in info.get("products") or []:
                        for tok in self._tokens(p):
                            self.product_index[tok].add(i)
        self.product_index = {k: v for k, v in self.product_index.items() if len(v) <= 500}

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {t for t in _TOKEN_RE.findall(str(text).lower())
                if t not in _PRODUCT_STOPWORDS and not t.isdigit()}


    def threshold(self, et) -> float | None:
        if INFERENCE_FORCE_ENABLE:
            return 0.0
        rc = (self.calibration.get("relations") or {}).get(et_key(et)) or {}
        return (rc.get("thresholds") or {}).get(self.mode)

    def enabled(self, et) -> bool:
        if INFERENCE_FORCE_ENABLE:
            return bool((self.status.get(et) or {}).get("trained"))
        st = self.status.get(et) or {}
        return bool((st.get("enabled_modes") or {}).get(self.mode))

    def calibrate(self, et, raw: np.ndarray) -> np.ndarray:
        if INFERENCE_FORCE_ENABLE:
            return raw
        from lp_eval import apply_calibrator
        rc = (self.calibration.get("relations") or {}).get(et_key(et)) or {}
        return apply_calibrator(rc.get("calibrator"), raw)

    def raw_scores(self, et, z_src: torch.Tensor, dst_idx: list[int],
                   src_bert: np.ndarray | None = None) -> np.ndarray:
        d_t = et[2]
        if self.scorer == "popularity":
            deg = self.dst_degree.get(et)
            return np.log1p(deg[dst_idx].astype(np.float32)) if deg is not None else np.zeros(len(dst_idx))
        if self.scorer == "ctibert_similarity":
            if src_bert is None:
                return np.zeros(len(dst_idx))
            dst = np.asarray(self.features[d_t][dst_idx][:, :BERT_DIM], dtype=np.float32)
            a = src_bert / max(np.linalg.norm(src_bert), 1e-9)
            return dst @ a / np.clip(np.linalg.norm(dst, axis=1), 1e-9, None)
        with torch.no_grad():
            s = self.predictor.score_matrix(z_src.unsqueeze(0), self.z[d_t][dst_idx], self.rel_to_idx[et])
        return s[0].numpy()


    def infer(self, inference_graph: dict, force_new_ids: set | None = None) -> tuple[list[dict], dict]:
        force_new_ids = force_new_ids or set()
        diag: dict = {"mode": self.mode, "scorer": self.scorer, "abstentions": [],
                      "rejections": defaultdict(int), "investigation_candidates": [],
                      "relations_disabled": {}, "scored": []}
        self._src_bert: dict[str, np.ndarray] = {}
        raw_nodes = inference_graph.get("nodes", []) or []
        report_nodes = {n["id"]: n for n in raw_nodes
                        if n.get("inference_role", "report_node") == "report_node" and n.get("id")}
        if not report_nodes:
            diag["status"] = "no_report_nodes"
            return [], diag
        for n in report_nodes.values():
            n["type"] = norm_type(n.get("type"))

        resolved: dict[str, tuple[str, int]] = {}
        new_nodes: dict[str, dict] = {}
        for rid, n in report_nodes.items():
            t = n["type"]
            i = None if rid in force_new_ids else self.id_to_idx.get(t, {}).get(rid)
            if i is None and rid not in force_new_ids:
                for nm in flatten_scalars([n.get("name"), n.get("value")]):
                    i = self.name_index.get(t, {}).get(nm.lower())
                    if i is not None:
                        break
            if i is not None:
                resolved[rid] = (t, i)
            elif t in self.meta["node_types"]:
                new_nodes[rid] = self._builder_node(n)
        diag["resolved_in_kb"] = len(resolved)
        diag["new_nodes"] = len(new_nodes)

        emb: dict[str, torch.Tensor] = {rid: self.z[t][i] for rid, (t, i) in resolved.items()
                                        if t in self.z}
        for rid, (t, i) in resolved.items():
            if t in self.features:
                self._src_bert[rid] = np.asarray(self.features[t][i][:BERT_DIM], dtype=np.float32)
        emb.update(self._embed_new(new_nodes, resolved, inference_graph, diag))

        text = self._report_text(inference_graph, report_nodes)
        evidence = self._evidence(report_nodes, resolved, text, diag)
        def _kb_id(x):
            if x in resolved:
                t, i = resolved[x]
                return self.node_ids[t][i]
            return x
        observed = set()
        for e in inference_graph.get("edges", []) or []:
            s_, r_, d_ = e.get("src"), e.get("type"), e.get("dst")
            observed.add((s_, r_, d_))
            observed.add((s_, r_, _kb_id(d_)))
            observed.add((_kb_id(s_), r_, d_))

        predictions: list[dict] = []
        for et in sorted(self.rel_to_idx):
            st = self.status.get(et) or {}
            if not st.get("trained"):
                continue
            if _SKIP_COA_AP and et == ("Course-Of-Action", "mitigates", "Attack-Pattern"):
                continue
            if not self.enabled(et):
                diag["relations_disabled"][et_key(et)] = st.get("reason")
            thr = self.threshold(et)
            for rid, n in report_nodes.items():
                if n["type"] != et[0] or rid not in emb:
                    continue
                if et == AP_VULN and not self._ap_eligible(rid, resolved, n):
                    diag["rejections"]["ap_not_exploit_technique"] += 1
                    continue
                cands = self._candidates(et, rid, resolved, report_nodes, evidence, text)
                if not cands:
                    continue
                predictions.extend(self._score_anchor(et, rid, n, resolved, emb[rid], cands,
                                                      observed, thr, diag))

        self._investigation(report_nodes, resolved, evidence, observed, predictions, diag,
                            self._active_nodes(inference_graph, report_nodes, resolved, evidence))

        predictions.sort(key=lambda p: (p["score"], p["logit"]), reverse=True)
        per_rel, out, seen = defaultdict(int), [], set()
        for p in predictions:
            key = (p["source_id"], p["relationship_type"], p["target_id"])
            et = (p["source_type"], p["relationship_type"], p["target_type"])
            if key in seen or per_rel[et] >= MAX_PER_RELATION:
                continue
            seen.add(key); per_rel[et] += 1; out.append(p)
            if len(out) >= MAX_TOTAL_PREDICTIONS:
                break
        for r, p in enumerate(out, 1):
            p["x_gnn_global_rank"] = r
        diag["rejections"] = dict(diag["rejections"])
        diag["investigation_candidates"] = sorted(
            diag["investigation_candidates"], key=lambda x: -(x["logit"] or 0))[:25]
        diag["emitted"] = len(out)
        return out, diag


    def _builder_node(self, n: dict) -> dict:
        from global_data_builder_new import make_node
        flat = {**(n.get("meta") or {}), **{k: v for k, v in n.items() if k != "meta"}}
        return make_node(n["id"], n["type"], flat)

    def _embed_new(self, new_nodes, resolved, graph, diag) -> dict[str, torch.Tensor]:
        from feature_builder_semantic import build_node_features_batch, embedding_usable
        usable = {}
        for rid, node in new_nodes.items():
            ok, why = embedding_usable(node)
            if ok:
                usable[rid] = node
            else:
                diag["abstentions"].append({"node_id": rid, "type": node["type"],
                                            "name": node.get("name"), "reason": why})
        if not usable:
            return {}
        order = list(usable)
        feats = build_node_features_batch([usable[r] for r in order])
        for r, f in zip(order, feats):
            self._src_bert[r] = f[:BERT_DIM].astype(np.float32)
        by_type: dict[str, list[str]] = defaultdict(list)
        for rid in order:
            by_type[usable[rid]["type"]].append(rid)
        pos = {rid: (usable[rid]["type"], by_type[usable[rid]["type"]].index(rid)) for rid in order}
        new_x = {t: torch.from_numpy(np.stack([feats[order.index(r)] for r in rids]))
                 for t, rids in by_type.items()}
        enc_ets = {tuple(e) for e in self.meta["encoder_edge_types"]}
        edges = []
        for e in graph.get("edges", []) or []:
            s, d, rel = e.get("src"), e.get("dst"), e.get("type")
            if not (s and d and rel) or rel.startswith("rev_"):
                continue
            s_t = norm_type(e.get("src_type")); d_t = norm_type(e.get("dst_type"))
            et = (s_t, rel, d_t)
            if et not in enc_ets:
                continue
            ends = []
            for rid in (s, d):
                if rid in pos:
                    ends.append(("new", pos[rid][1]))
                elif rid in resolved:
                    ends.append(("kb", resolved[rid][1]))
                else:
                    ends.append(None)
            if None in ends or (ends[0][0] == "kb" and ends[1][0] == "kb"):
                continue
            edges.append((et, ends[0][0], ends[0][1], ends[1][0], ends[1][1]))
        z_new = inductive_embeddings(
            self.encoder, new_x, edges,
            kb_x_rows=lambda t, idx: torch.from_numpy(np.asarray(self.features[t][idx], dtype=np.float32)),
            kb_h1_rows=lambda t, idx: self.h1[t][idx].float(),
        )
        out = {}
        for rid in order:
            t, j = pos[rid]
            if t in z_new:
                out[rid] = z_new[t][j]
        diag["inductive_embedded"] = len(out)
        return out

    @staticmethod
    def _report_text(graph, report_nodes) -> str:
        rep = graph.get("report") or {}
        parts = flatten_scalars([rep.get("name"), rep.get("description"), rep.get("labels")])
        for n in report_nodes.values():
            parts.extend(flatten_scalars([n.get("name"), n.get("description"), n.get("labels")]))
        return " ".join(parts)

    def _evidence(self, report_nodes, resolved, text, diag) -> dict:
        seeds: list[tuple[str, int, str]] = []
        for rid, n in report_nodes.items():
            if n["type"] in EVIDENCE_TYPES and rid in resolved:
                t, i = resolved[rid]
                seeds.append((t, i, f"report:{n['type']}:{n.get('name') or rid}"))
        sig_hits = use_case_priors.match(text)
        for key in sig_hits:
            sid = use_case_priors.signature_node_id(key)
            i = self.id_to_idx.get("AlertSignature", {}).get(sid)
            if i is not None:
                seeds.append(("AlertSignature", i, f"alert_signature:{key}"))
        diag["alert_signatures"] = sig_hits

        reach: dict[tuple[str, int], list[str]] = defaultdict(list)
        for t, i, why in seeds:
            reach[(t, i)].append(why)
            nb1 = self.neighbours(t, i)
            if len(nb1) > EXPANSION_MAX_FANOUT:
                continue
            for rel, t2, j in nb1:
                path = f"{why} -{rel}-> {t2}"
                if len(reach[(t2, j)]) < 3:
                    reach[(t2, j)].append(path)
                if t2 not in EVIDENCE_TYPES:
                    continue
                nb2 = self.neighbours(t2, j)
                if len(nb2) > EXPANSION_MAX_FANOUT:
                    continue
                for rel2, t3, k in nb2:
                    if len(reach[(t3, k)]) < 3:
                        reach[(t3, k)].append(f"{path} -{rel2}-> {t3}")
        diag["evidence_seeds"] = len(seeds)
        diag["evidence_reachable"] = len(reach)
        return {"reach": reach, "seeds": seeds}

    def _ap_eligible(self, rid, resolved, n) -> bool:
        if rid in resolved:
            t, i = resolved[rid]
            return bool(self.node_info[t][self.node_ids[t][i]].get("ap_vuln_eligible"))
        from cti_schema import ap_vuln_eligible
        return ap_vuln_eligible(n)

    def _candidates(self, et, rid, resolved, report_nodes, evidence, text) -> dict[int, list[str]]:
        d_t = et[2]
        out: dict[int, list[str]] = defaultdict(list)
        for other, n in report_nodes.items():
            if n["type"] == d_t and other in resolved and other != rid:
                out[resolved[other][1]].append("in_report")
        for (t, i), why in evidence["reach"].items():
            if t == d_t:
                out[i].extend(why[:2])
        if d_t == "Vulnerability":
            for cve in cves_in_text(text):
                i = self.cve_index.get(cve)
                if i is not None:
                    out[i].append(f"explicit_cve:{cve}")
            sw_tokens = set()
            for n in report_nodes.values():
                if n["type"] in ("Software", "Infrastructure"):
                    sw_tokens |= self._tokens(" ".join(flatten_scalars([n.get("name"), n.get("meta")])))
            for tok in sw_tokens:
                for i in self.product_index.get(tok, ()):
                    out[i].append(f"product_match:{tok}")
        if d_t in ("Country", "Sector"):
            low = text.lower()
            for nm, i in self.name_index.get(d_t, {}).items():
                if len(nm) >= 4 and re.search(rf"\b{re.escape(nm)}\b", low):
                    out[i].append(f"named_in_report:{nm}")
        src_t = et[0]
        src_kb_idx = resolved.get(rid, (None, None))[1]
        if src_kb_idx is not None:
            src_id = self.node_ids[src_t][src_kb_idx]
            src_ni = self.node_info.get(src_t, {}).get(src_id, {})
        else:
            src_ni = report_nodes.get(rid, {})
        info = self.node_info.get(d_t, {})
        ids = self.node_ids.get(d_t, [])
        return {
            i: w for i, w in out.items()
            if not info.get(ids[i], {}).get("stub")
            and is_valid_dst_node(d_t, info.get(ids[i], {}))
            and is_temporally_valid_edge(src_t, src_ni, d_t, info.get(ids[i], {}))
        }

    def _score_anchor(self, et, rid, n, resolved, z_src, cands, observed, thr, diag) -> list[dict]:
        d_t = et[2]
        src_kb = resolved.get(rid, (None, None))[1]
        known = self.known.get(et, {}).get(src_kb, set()) if src_kb is not None else set()
        ids = self.node_ids[d_t]
        keep = []
        for i in cands:
            if i in known:
                diag["rejections"]["already_known_in_kb"] += 1
                continue
            if (rid, et[1], ids[i]) in observed:
                diag["rejections"]["already_in_report"] += 1
                continue
            if et == AP_VULN and src_kb is not None:
                ap_info = self.node_info[et[0]][self.node_ids[et[0]][src_kb]]
                if not ap_vuln_av_compatible(ap_info, self.node_info[d_t][ids[i]]):
                    diag["rejections"]["ap_cve_attack_vector_incompatible"] += 1
                    continue
            if not is_valid_dst_node(d_t, self.node_info[d_t][ids[i]]):
                diag["rejections"]["invalid_dst_node"] += 1
                continue
            keep.append(i)
        if not keep:
            return []
        raw = self.raw_scores(et, z_src, keep, self._src_bert.get(rid))
        prob = self.calibrate(et, raw)
        order = np.argsort(-raw)
        emit_ok = self.enabled(et) and thr is not None
        out = []
        for rank, j in enumerate(order, 1):
            i = keep[j]
            p = float(prob[j]) if not np.isnan(prob[j]) else 0.0
            emitted = False
            if rank <= TOP_K:
                if not emit_ok:
                    diag["rejections"]["relation_disabled"] += 1
                elif p < thr:
                    diag["rejections"]["below_relation_threshold"] += 1
                else:
                    emitted = True
                    out.append(self._pred(et, rid, n.get("name"), ids[i], i, p, float(raw[j]), rank,
                                          cands[i], resolved, "forward"))
            if self.record_scores:
                diag["scored"].append({"relation": et_key(et), "src": rid, "dst": ids[i],
                                       "raw": float(raw[j]), "prob": p, "rank": rank,
                                       "emitted": emitted, "enabled": emit_ok,
                                       "threshold": thr})
        return out

    def _active_nodes(self, graph, report_nodes, resolved, evidence) -> set[str]:
        rels_by_node: dict[str, set[str]] = defaultdict(set)
        for e in graph.get("edges", []) or []:
            rels_by_node[e.get("dst")].add(e.get("type"))
            rels_by_node[e.get("src")].add(e.get("type"))
        sig_aps = {(t, i) for (t, i), why in evidence["reach"].items()
                   if t == "Attack-Pattern" and any(w.startswith("alert_signature") for w in why)}
        active = set()
        for rid, n in report_nodes.items():
            if n["type"] not in ("Attack-Pattern", "Malware") or rid not in resolved:
                continue
            rels = rels_by_node.get(rid, set())
            if resolved[rid] in sig_aps or n["type"] == "Malware" or (rels & BEHAVIOURAL_RELS):
                active.add(rid)
        return active

    def _investigation(self, report_nodes, resolved, evidence, observed, predictions, diag,
                       active_ids: set[str]):
        active = [(rid, resolved[rid]) for rid in sorted(active_ids)]
        diag["incident_active_nodes"] = [report_nodes[r].get("name") or r for r in sorted(active_ids)]
        for et in sorted(REVERSE_RELATIONS):
            if et not in self.rel_to_idx or not (self.status.get(et) or {}).get("trained"):
                continue
            thr = self.threshold(et)
            for rid, (t, i) in active:
                if t != et[2]:
                    continue
                with torch.no_grad():
                    s = self.predictor.score_matrix(self.z[et[0]], self.z[t][i:i + 1],
                                                    self.rel_to_idx[et])[:, 0].numpy()
                known = self.known_rev.get(et, {}).get(i, set())
                s = s.copy()
                if known:
                    s[list(known)] = -np.inf
                top = np.argsort(-s)[:INVESTIGATION_TOP_K]
                prob = self.calibrate(et, s[top])
                for rank, (src_i, p) in enumerate(zip(top, prob), 1):
                    src_id = self.node_ids[et[0]][src_i]
                    corroboration = evidence["reach"].get((et[0], int(src_i)), [])
                    item = {
                        "source_id": src_id, "source_type": et[0],
                        "source_name": self.node_info[et[0]][src_id].get("name"),
                        "relationship_type": et[1], "target_id": rid, "target_type": t,
                        "target_name": report_nodes[rid].get("name"),
                        "score": (None if np.isnan(p) or not self.enabled(et) else float(p)),
                        "logit": float(s[src_i]),
                        "rank": rank, "corroborated_by": corroboration[:3],
                    }
                    promotable = (corroboration and self.enabled(et) and thr is not None
                                  and not np.isnan(p) and p >= thr
                                  and (src_id, et[1], rid) not in observed)
                    if promotable:
                        predictions.append(self._pred(et, src_id, item["source_name"], rid, None,
                                                      float(p), float(s[src_i]), rank,
                                                      corroboration, resolved, "reverse_corroborated",
                                                      target_name=item["target_name"],
                                                      anchor_quality="kb"))
                    else:
                        item["status"] = "investigate_only" if not corroboration else "below_threshold"
                        diag["investigation_candidates"].append(item)

    def _pred(self, et, src_id, src_name, dst_id, dst_idx, p, raw, rank, why, resolved,
              direction, target_name=None, anchor_quality=None) -> dict:
        if target_name is None and dst_idx is not None:
            target_name = self.node_info[et[2]][dst_id].get("name")
        return {
            "source_id": src_id, "source_type": et[0], "source_name": src_name,
            "relationship_type": et[1], "target_id": dst_id, "target_type": et[2],
            "target_name": target_name, "score": p, "logit": raw, "rank": rank,
            "x_gnn_direction": direction,
            "x_gnn_anchor_quality": anchor_quality or ("kb" if src_id in resolved else "inductive"),
            "x_gnn_inference_mode": self.mode,
            "x_gnn_incident_grounded": True,
            "x_gnn_context_evidence": list(dict.fromkeys(why))[:5],
        }


def build_enriched_bundle(inference_graph: dict, predictions: list[dict], diag: dict) -> dict:
    now = utc_now()
    objects, existing = [], set()
    rep = inference_graph.get("report", {}) or {}
    rep_id = rep.get("id", f"report--{uuid.uuid4()}")
    objects.append({"type": "report", "spec_version": "2.1", "id": rep_id,
                    "name": rep.get("name", ""), "published": rep.get("published") or now,
                    "created": rep.get("created_at") or now, "modified": now})
    existing.add(rep_id)
    for n in inference_graph.get("nodes", []) or []:
        if n.get("inference_role", "report_node") != "report_node" or n.get("id") in existing:
            continue
        obj = {"type": to_stix_type(norm_type(n.get("type"))), "spec_version": "2.1", "id": n["id"]}
        for k in ("name", "description", "confidence"):
            if n.get(k) is not None:
                obj[k] = n[k]
        objects.append(obj); existing.add(n["id"])
    skip = {"hasItem", "hasType", "hasCategory", "references", "hasEvent", "hasObject"}
    for e in inference_graph.get("edges", []) or []:
        s, d, rel = e.get("src"), e.get("dst"), e.get("type", "")
        if not s or not d or not rel or rel.startswith("rev_") or rel in skip:
            continue
        for oid, ot in ((s, e.get("src_type")), (d, e.get("dst_type"))):
            if oid not in existing and ot:
                objects.append({"type": to_stix_type(norm_type(ot)), "spec_version": "2.1", "id": oid})
                existing.add(oid)
        objects.append({"type": "relationship", "spec_version": "2.1",
                        "id": f"relationship--{uuid.uuid4()}", "relationship_type": rel,
                        "source_ref": s, "target_ref": d, "created": now, "modified": now})
    n_pred = 0
    for p in predictions:
        if not is_valid_stix_sro(p["source_type"], p["relationship_type"], p["target_type"]):
            continue
        for oid, ot, nm in ((p["source_id"], p["source_type"], p.get("source_name")),
                            (p["target_id"], p["target_type"], p.get("target_name"))):
            if oid not in existing:
                stub = {"type": to_stix_type(ot), "spec_version": "2.1", "id": oid, "x_gnn_stub": True}
                if nm:
                    stub["name"] = nm
                objects.append(stub); existing.add(oid)
        objects.append({
            "type": "relationship", "spec_version": "2.1", "id": f"relationship--{uuid.uuid4()}",
            "relationship_type": p["relationship_type"], "source_ref": p["source_id"],
            "target_ref": p["target_id"], "confidence": int(round(min(max(p["score"], 0), 1) * 100)),
            "created": now, "modified": now, "x_gnn_prediction": True,
            "x_gnn_score": p["score"], "x_gnn_logit": p.get("logit"),
            "x_gnn_score_source": "per_relation_calibrated", "x_gnn_rank": p.get("rank"),
            "x_gnn_global_rank": p.get("x_gnn_global_rank"),
            "x_gnn_direction": p.get("x_gnn_direction"),
            "x_gnn_source_name": p.get("source_name"), "x_gnn_target_name": p.get("target_name"),
            "x_gnn_anchor_quality": p.get("x_gnn_anchor_quality"),
            "x_gnn_inference_mode": p.get("x_gnn_inference_mode"),
            "x_gnn_incident_grounded": p.get("x_gnn_incident_grounded", False),
            "x_gnn_context_evidence": p.get("x_gnn_context_evidence", []),
        })
        n_pred += 1
    status = "success" if n_pred else ("abstained" if diag.get("status") != "error" else "error")
    return {"type": "bundle", "spec_version": "2.1", "id": f"bundle--{uuid.uuid4()}",
            "x_gnn_inference": {"status": status, "predictions": n_pred, "timestamp": now,
                                "diagnostics": diag},
            "objects": objects}


def main():
    ap = argparse.ArgumentParser(description="CTI GNN incident correlation")
    ap.add_argument("--graph", default=str(DEFAULT_GRAPH_PATH))
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    ap.add_argument("--mode", choices=("high_precision", "exploratory"), default=INFERENCE_MODE)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = ap.parse_args()
    print(f"📥 {args.graph}  →  📤 {args.out}  | mode={args.mode}")
    graph = load_json(args.graph)
    try:
        engine = CorrelationEngine(Path(args.cache), mode=args.mode)
        preds, diag = engine.infer(graph)
    except Exception as e:
        import traceback
        traceback.print_exc()
        preds, diag = [], {"status": "error", "error": str(e)}
    bundle = build_enriched_bundle(graph, preds, diag)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, default=str)
    print(f"✅ {len(preds)} correlations emitted; "
          f"{len(diag.get('abstentions', []))} abstentions; "
          f"{len(diag.get('investigation_candidates', []))} investigation candidates")
    for p in preds[:20]:
        print(f"   p={p['score']:.3f}  {p.get('source_name')} --[{p['relationship_type']}]--> "
              f"{p.get('target_name')}  evidence={p['x_gnn_context_evidence'][:2]}")
    if diag.get("relations_disabled"):
        print(f"   disabled relations (not served): {len(diag['relations_disabled'])}")


if __name__ == "__main__":
    main()
