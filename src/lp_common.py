#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv

from cti_schema import (
    AP_STAGE_AV_INCOMPATIBLE, LP_RELATIONS, MP_ONLY_RELATIONS, ap_vuln_eligible,
    flatten_scalars, meta_values, reverse_et,
)
from feature_builder_semantic import BERT_DIM, TOTAL_DIM

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("CE_DATA_DIR") or (BASE_DIR / "data"))
NODES_PATH = DATA_DIR / "graph_nodes.json"
EDGES_PATH = DATA_DIR / "graph_edges.json"
FEATS_DIR = DATA_DIR / "features_by_type"
SPLITS_DIR = DATA_DIR / "splits"
REPORT_INDEX_PATH = DATA_DIR / "report_index.json"
MODEL_DIR = DATA_DIR / "model"
EVAL_DIR = DATA_DIR / "eval"

ENCODER_PATH = MODEL_DIR / "encoder.pt"
PREDICTOR_PATH = MODEL_DIR / "predictor.pt"
META_PATH = MODEL_DIR / "model_meta.json"
CALIBRATION_PATH = MODEL_DIR / "calibration.json"

AP_VULN = ("Attack-Pattern", "targets", "Vulnerability")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path, indent: int | None = 2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=str)
    os.replace(tmp, path)


class Encoder(nn.Module):

    def __init__(self, edge_types, node_types, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.conv1 = HeteroConv(
            {et: SAGEConv((-1, -1), hidden_dim) for et in edge_types}, aggr="mean")
        self.conv2 = HeteroConv(
            {et: SAGEConv((-1, -1), out_dim) for et in edge_types}, aggr="mean")
        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in node_types})

    def layer1(self, x_dict, edge_index_dict):
        h = self.conv1(x_dict, edge_index_dict)
        return {
            k: F.dropout(self.norms[k](F.relu(v)) if k in self.norms else F.relu(v),
                         p=self.dropout, training=self.training)
            for k, v in h.items()
        }

    def layer2(self, h_dict, edge_index_dict):
        return self.conv2(h_dict, edge_index_dict)

    def forward(self, x_dict, edge_index_dict):
        return self.layer2(self.layer1(x_dict, edge_index_dict), edge_index_dict)


class RotatE(nn.Module):

    def __init__(self, num_relations: int, out_dim: int, gamma: float = 8.0):
        super().__init__()
        assert out_dim % 2 == 0
        self.gamma = gamma
        self.d_half = out_dim // 2
        self.relation_emb = nn.Embedding(num_relations, self.d_half)
        nn.init.uniform_(self.relation_emb.weight, -np.pi, np.pi)

    def rotate(self, h: torch.Tensor, rel_idx: int | torch.Tensor, identity: bool = False):
        if identity:
            return h[..., :self.d_half], h[..., self.d_half:]
        theta = self.relation_emb.weight[rel_idx] if isinstance(rel_idx, int) else self.relation_emb(rel_idx)
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        h_re, h_im = h[..., :self.d_half], h[..., self.d_half:]
        return h_re * r_re - h_im * r_im, h_re * r_im + h_im * r_re

    def forward(self, z_src, z_dst, rel_idx):
        hr_re, hr_im = self.rotate(z_src, rel_idx)
        t_re, t_im = z_dst[:, :self.d_half], z_dst[:, self.d_half:]
        dist = ((hr_re - t_re).pow(2) + (hr_im - t_im).pow(2)).sum(-1).clamp(min=1e-10).sqrt()
        return self.gamma - dist

    @torch.no_grad()
    def score_matrix(self, z_src: torch.Tensor, z_dst: torch.Tensor, rel_idx: int,
                     identity: bool = False) -> torch.Tensor:
        hr_re, hr_im = self.rotate(z_src, rel_idx, identity=identity)
        t_re, t_im = z_dst[:, :self.d_half], z_dst[:, self.d_half:]
        h2 = (hr_re.pow(2) + hr_im.pow(2)).sum(-1, keepdim=True)
        t2 = (t_re.pow(2) + t_im.pow(2)).sum(-1, keepdim=True).T
        inner = hr_re @ t_re.T + hr_im @ t_im.T
        return self.gamma - (h2 + t2 - 2 * inner).clamp(min=1e-10).sqrt()


@dataclass
class KBGraph:
    node_ids: dict[str, list[str]]
    id_to_idx: dict[str, dict[str, int]]
    x: dict[str, np.ndarray] = field(default_factory=dict)
    edges: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)
    node_info: dict[str, dict[str, dict]] = field(default_factory=dict)

    def num_nodes(self, ntype: str) -> int:
        return len(self.node_ids.get(ntype, ()))

    def idx(self, ntype: str, nid: str) -> int | None:
        return self.id_to_idx.get(ntype, {}).get(nid)


def compact_node_info(node: dict) -> dict:
    meta = node.get("meta") or {}
    info = {"name": node.get("name")}
    if meta.get("stub"):
        info["stub"] = True
    t = node.get("type")
    if t == "Attack-Pattern":
        info["mitre_id"] = meta.get("mitre_id")
        info["stages"] = [s.lower() for s in flatten_scalars(meta.get("kill_chain_stages"))]
        info["ap_vuln_eligible"] = ap_vuln_eligible(node)
    elif t == "Vulnerability":
        av = flatten_scalars(meta.get("cvss_attack_vector"))
        info["attack_vector"] = av[0].upper().replace(" ", "_") if av else None
        info["cwe_ids"] = flatten_scalars(meta.get("cwe_ids"))
        info["products"] = [p.lower() for p in flatten_scalars(meta.get("cpe_products"))][:25]
        info["vendors"] = [v.lower() for v in flatten_scalars(meta.get("cpe_vendors"))][:10]
    elif t in ("Malware", "Intrusion-Set", "Tool", "Campaign"):
        info["aliases"] = [a.lower() for a in flatten_scalars(meta.get("aliases"))][:20]
    elif t == "Indicator":
        info["ioc_values"] = [v.lower() for v in flatten_scalars(meta.get("ioc_values"))][:8]
    return info


def load_kb_graph(nodes_path=NODES_PATH, edges_path=EDGES_PATH, feats_dir=FEATS_DIR,
                  relations: set | None = None, with_features: bool = True,
                  keep_nodes: bool = False) -> tuple[KBGraph, dict | None]:
    print(f"📥 Loading {nodes_path.name} ...")
    nodes_by_type: dict[str, dict] = load_json(nodes_path)
    node_ids = {t: list(nd.keys()) for t, nd in nodes_by_type.items()}
    id_to_idx = {t: {nid: i for i, nid in enumerate(ids)} for t, ids in node_ids.items()}
    node_info = {t: {nid: compact_node_info(n) for nid, n in nd.items()}
                 for t, nd in nodes_by_type.items()}
    g = KBGraph(node_ids=node_ids, id_to_idx=id_to_idx, node_info=node_info)

    if with_features:
        for t, ids in node_ids.items():
            npy = feats_dir / f"{t}.npy"
            ids_path = feats_dir / f"{t}.ids.json"
            if not npy.exists() or not ids_path.exists():
                print(f"  ⚠️  no features for {t} ({len(ids):,} nodes) — type excluded")
                continue
            if load_json(ids_path) != ids:
                raise RuntimeError(f"feature row order for {t} does not match graph_nodes.json; "
                                   f"re-run data_builder.py")
            g.x[t] = np.load(npy).astype(np.float32)

    keep_rel = set(relations) if relations is not None else (set(LP_RELATIONS) | set(MP_ONLY_RELATIONS))
    print(f"📥 Loading {edges_path.name} ...")
    buckets: dict[tuple, tuple[list, list, list, list]] = defaultdict(lambda: ([], [], [], []))
    for e in load_json(edges_path):
        et = (e.get("src_type"), e.get("type"), e.get("dst_type"))
        if et not in keep_rel:
            continue
        si = id_to_idx.get(et[0], {}).get(e.get("src"))
        di = id_to_idx.get(et[2], {}).get(e.get("dst"))
        if si is None or di is None:
            continue
        ts = e.get("event_ts")
        b = buckets[et]
        b[0].append(si)
        b[1].append(di)
        b[2].append(float(ts) if ts is not None else np.nan)
        b[3].append(bool(e.get("event_ts_confident")))
    for et, (s, d, ts, conf) in buckets.items():
        g.edges[et] = (np.asarray(s, dtype=np.int64), np.asarray(d, dtype=np.int64),
                       np.asarray(ts, dtype=np.float64), np.asarray(conf, dtype=bool))
    print(f"   {sum(len(v) for v in node_ids.values()):,} nodes, "
          f"{sum(len(v[0]) for v in g.edges.values()):,} edges in {len(g.edges)} relations")
    return g, (nodes_by_type if keep_nodes else None)


def edge_index_dict_from(edges: dict[tuple, tuple[np.ndarray, np.ndarray]],
                         add_reverse: bool = True) -> dict[tuple, torch.Tensor]:
    out: dict[tuple, torch.Tensor] = {}
    for et, (s, d) in edges.items():
        if len(s) == 0:
            continue
        ei = torch.from_numpy(np.stack([s, d]).astype(np.int64))
        out[et] = ei
        if add_reverse:
            out[reverse_et(et)] = ei.flip(0)
    return out


def all_edge_types(relations) -> list[tuple]:
    ets = set()
    for et in relations:
        ets.add(tuple(et))
        ets.add(reverse_et(tuple(et)))
    return sorted(ets)


def x_dict_torch(g: KBGraph, device="cpu") -> dict[str, torch.Tensor]:
    return {t: torch.from_numpy(x).to(device) for t, x in g.x.items()}


@torch.no_grad()
def full_graph_embeddings(encoder: Encoder, x_dict: dict[str, torch.Tensor],
                          ei_dict: dict[tuple, torch.Tensor], device="cpu",
                          return_h1: bool = False):
    encoder.eval()
    enc_dev = next(encoder.parameters()).device
    encoder.to(device)
    xd = {k: v.to(device) for k, v in x_dict.items()}
    ed = {k: v.to(device) for k, v in complete_ei(encoder, ei_dict, xd).items()}
    h1 = _lowmem_hetero_sage(encoder.conv1, xd, ed)
    h1 = {k: encoder.norms[k](F.relu(v)) if k in encoder.norms else F.relu(v) for k, v in h1.items()}
    z = _lowmem_hetero_sage(encoder.conv2, h1, ed)
    encoder.to(enc_dev)
    z = {k: v.cpu() for k, v in z.items()}
    if return_h1:
        return z, {k: v.cpu() for k, v in h1.items()}
    return z


def _lowmem_hetero_sage(hconv: HeteroConv, x_dict, ei_dict) -> dict[str, torch.Tensor]:
    acc: dict[str, torch.Tensor] = {}
    cnt: dict[str, int] = defaultdict(int)
    for et, conv in hconv.convs.items():
        et = tuple(et)
        if et not in ei_dict or et[0] not in x_dict or et[2] not in x_dict:
            continue
        ei = ei_dict[et]
        xs, xt = x_dict[et[0]], x_dict[et[2]]
        n_dst = xt.shape[0]
        if ei.numel():
            deg = torch.bincount(ei[1], minlength=n_dst).clamp(min=1).to(xs.dtype)
            A = torch.sparse_coo_tensor(ei.flip(0), torch.ones(ei.shape[1], dtype=xs.dtype, device=xs.device),
                                        (n_dst, xs.shape[0])).coalesce()
            agg = torch.sparse.mm(A, xs) / deg.unsqueeze(1)
            del A
        else:
            agg = torch.zeros((n_dst, xs.shape[1]), dtype=xs.dtype, device=xs.device)
        out = conv.lin_l(agg)
        del agg
        if conv.root_weight:
            out = out + conv.lin_r(xt)
        t = et[2]
        if t in acc:
            acc[t] += out
        else:
            acc[t] = out
        cnt[t] += 1
    return {t: v / cnt[t] for t, v in acc.items()}


def complete_ei(encoder: Encoder, ei_dict: dict, x_dict: dict) -> dict:
    out = {}
    for et in encoder.conv1.convs.keys():
        et = tuple(et)
        if et[0] not in x_dict or et[2] not in x_dict:
            continue
        v = ei_dict.get(et)
        out[et] = v if v is not None else torch.zeros((2, 0), dtype=torch.long,
                                                      device=x_dict[et[0]].device)
    return out


def materialize_lazy(encoder: Encoder, x_dict, ei_dict):
    tiny_x = {k: v[:2] for k, v in x_dict.items()}
    tiny_e = {et: torch.zeros((2, 1), dtype=torch.long) for et in ei_dict
              if et[0] in tiny_x and et[2] in tiny_x}
    with torch.no_grad():
        encoder(tiny_x, tiny_e)


@torch.no_grad()
def inductive_embeddings(
    encoder: Encoder,
    new_x: dict[str, torch.Tensor],
    new_edges: list[tuple[tuple, str, int, str, int]],
    kb_x_rows,
    kb_h1_rows,
) -> dict[str, torch.Tensor]:
    encoder.eval()
    kb_needed: dict[str, list[int]] = defaultdict(list)
    kb_pos: dict[tuple[str, int], int] = {}
    for et, sk, si, dk, di in new_edges:
        for kind, t, i in ((sk, et[0], si), (dk, et[2], di)):
            if kind == "kb" and (t, i) not in kb_pos:
                kb_pos[(t, i)] = len(kb_needed[t])
                kb_needed[t].append(i)

    types = set(new_x) | set(kb_needed)
    n_kb = {t: len(kb_needed.get(t, [])) for t in types}

    def local(kind, t, i):
        return kb_pos[(t, i)] if kind == "kb" else n_kb[t] + i

    ei: dict[tuple, list[list[int]]] = defaultdict(lambda: [[], []])
    for et, sk, si, dk, di in new_edges:
        a, b = local(sk, et[0], si), local(dk, et[2], di)
        ei[et][0].append(a); ei[et][1].append(b)
        rev = reverse_et(et)
        ei[rev][0].append(b); ei[rev][1].append(a)
    ei_t = {et: torch.tensor(v, dtype=torch.long) for et, v in ei.items()}

    def stack(t, kb_rows, new_rows, dim):
        parts = []
        if n_kb.get(t):
            parts.append(kb_rows(t, kb_needed[t]).float())
        if new_rows is not None and len(new_rows):
            parts.append(new_rows.float())
        return torch.cat(parts, 0) if parts else torch.zeros((0, dim))

    x_loc = {t: stack(t, kb_x_rows, new_x.get(t), TOTAL_DIM) for t in types}
    for et in encoder.conv1.convs.keys():
        for t in (et[0], et[2]):
            x_loc.setdefault(t, torch.zeros((0, TOTAL_DIM)))
    ei_all = complete_ei(encoder, ei_t, x_loc)
    h1_new = encoder.layer1(x_loc, ei_all)

    hidden = encoder.norms[next(iter(encoder.norms))].normalized_shape[0]
    h_loc = {}
    for t in x_loc:
        kb_part = kb_h1_rows(t, kb_needed[t]).float() if n_kb.get(t) else None
        new_part = h1_new[t][n_kb.get(t, 0):] if t in h1_new else None
        parts = [p for p in (kb_part, new_part) if p is not None and len(p)]
        h_loc[t] = torch.cat(parts, 0) if parts else torch.zeros((0, hidden))
    z = encoder.layer2(h_loc, complete_ei(encoder, ei_t, h_loc))
    return {t: z[t][n_kb.get(t, 0):] for t in new_x if t in z}


def candidate_mask(g: KBGraph, dst_type: str) -> np.ndarray:
    ids = g.node_ids.get(dst_type, [])
    info = g.node_info.get(dst_type, {})
    return np.array([not info.get(nid, {}).get("stub") for nid in ids], dtype=bool)


def source_allowed(g: KBGraph, et: tuple, src_type: str, src_id: str) -> bool:
    if et == AP_VULN:
        return bool(g.node_info.get(src_type, {}).get(src_id, {}).get("ap_vuln_eligible"))
    return True


def ap_vuln_av_compatible(ap_info: dict, vuln_info: dict) -> bool:
    av = (vuln_info or {}).get("attack_vector")
    if not av:
        return True
    for st in (ap_info or {}).get("stages") or []:
        if av in AP_STAGE_AV_INCOMPATIBLE.get(st, frozenset()):
            return False
    return True


TEMPORAL_SLACK_S = 180 * 24 * 3600

_SRC_ACTIVE_FIELDS = ("last_seen_ts", "stop_time_ts", "updated_ts", "created_ts")
_DST_PUBLISHED_FIELDS = ("published_ts", "nvd_published_ts", "created_ts")

_TEMPORALLY_BOUNDED_SRC = frozenset({"Campaign", "Intrusion-Set", "Malware", "Tool"})
_TEMPORALLY_BOUNDED_DST = frozenset({"Vulnerability"})

INVALID_CVE_STATUSES = frozenset({"Rejected", "Disputed"})


def _node_ts(info: dict, fields: tuple[str, ...]) -> float | None:
    meta = info.get("meta") or {}
    for f in fields:
        v = info.get(f) or meta.get(f)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def is_temporally_valid_edge(src_type: str, src_info: dict,
                              dst_type: str, dst_info: dict) -> bool:
    if src_type not in _TEMPORALLY_BOUNDED_SRC or dst_type not in _TEMPORALLY_BOUNDED_DST:
        return True
    dst_pub = _node_ts(dst_info, _DST_PUBLISHED_FIELDS)
    if dst_pub is None:
        return True
    src_last = _node_ts(src_info, _SRC_ACTIVE_FIELDS)
    if src_last is None:
        return True
    return src_last >= dst_pub - TEMPORAL_SLACK_S


def is_valid_dst_node(dst_type: str, dst_info: dict) -> bool:
    if dst_type != "Vulnerability":
        return True
    status = (dst_info.get("meta") or {}).get("nvd_status") or dst_info.get("nvd_status")
    if status and status in INVALID_CVE_STATUSES:
        return False
    return True


def relation_index(relations) -> dict[tuple, int]:
    return {tuple(et): i for i, et in enumerate(sorted(tuple(r) for r in relations))}


def bert_block(x: np.ndarray | torch.Tensor):
    return x[:, :BERT_DIM]


def meta_value_list(node: dict, *fields) -> list[str]:
    return meta_values(node, *fields)
