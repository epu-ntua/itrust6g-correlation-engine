#!/usr/bin/env python3

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from lp_common import RotatE

HITS_AT = (1, 3, 10)


class Scorer:
    name = "base"

    def score(self, et: tuple, src_idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GNNScorer(Scorer):

    def __init__(self, z: dict[str, torch.Tensor], predictor: RotatE,
                 rel_to_idx: dict[tuple, int], identity_relation: bool = False,
                 device="cpu", name: str = "gnn"):
        self.z = z
        self.predictor = predictor
        self.rel_to_idx = rel_to_idx
        self.identity = identity_relation
        self.device = device
        self.name = name

    @torch.no_grad()
    def score(self, et, src_idx):
        s_t, _, d_t = et
        zs = self.z[s_t][torch.as_tensor(src_idx, dtype=torch.long)].to(self.device)
        zd = self.z[d_t].to(self.device)
        pred = self.predictor.to(self.device)
        out = pred.score_matrix(zs, zd, self.rel_to_idx[et], identity=self.identity)
        return out.float().cpu().numpy()


class PopularityScorer(Scorer):
    name = "popularity"

    def __init__(self, train_dst_degree: dict[tuple, np.ndarray]):
        self.deg = train_dst_degree

    def score(self, et, src_idx):
        row = np.log1p(self.deg[et].astype(np.float32))
        return np.broadcast_to(row, (len(src_idx), row.shape[0])).copy()


class BertSimScorer(Scorer):
    name = "ctibert_similarity"

    def __init__(self, bert_by_type: dict[str, np.ndarray]):
        self.b = {}
        for t, x in bert_by_type.items():
            n = np.linalg.norm(x, axis=1, keepdims=True)
            self.b[t] = (x / np.clip(n, 1e-9, None)).astype(np.float32)

    def score(self, et, src_idx):
        s_t, _, d_t = et
        return self.b[s_t][src_idx] @ self.b[d_t].T


class ShallowRotatEScorer(Scorer):
    name = "rotate_no_gnn"

    def __init__(self, emb: dict[str, torch.Tensor], predictor: RotatE, rel_to_idx):
        self.inner = GNNScorer(emb, predictor, rel_to_idx, name=self.name)

    def score(self, et, src_idx):
        return self.inner.score(et, src_idx)


def _group(queries: np.ndarray) -> dict[int, list[int]]:
    g: dict[int, list[int]] = defaultdict(list)
    for s, d in queries:
        g[int(s)].append(int(d))
    return g


def filtered_ranks(scorer: Scorer, et: tuple, queries: np.ndarray,
                   known_by_src: dict[int, set[int]], cand_mask: np.ndarray,
                   batch: int = 256) -> np.ndarray:
    groups = _group(queries)
    srcs = np.fromiter(groups.keys(), dtype=np.int64)
    rank_of: dict[tuple[int, int], float] = {}
    for start in range(0, len(srcs), batch):
        chunk = srcs[start:start + batch]
        S = scorer.score(et, chunk).astype(np.float32)
        S[:, ~cand_mask] = -np.inf
        for i, s in enumerate(chunk):
            row = S[i]
            others = known_by_src.get(int(s), set())
            for d in groups[int(s)]:
                true = row[d]
                if not np.isfinite(true):
                    rank_of[(int(s), d)] = float(cand_mask.sum())
                    continue
                filt = [o for o in others if o != d]
                saved = row[filt].copy() if filt else None
                if filt:
                    row[filt] = -np.inf
                gt = float((row > true).sum())
                eq = float((row == true).sum()) - 1.0
                rank_of[(int(s), d)] = 1.0 + gt + 0.5 * eq
                if filt:
                    row[filt] = saved
    return np.array([rank_of[(int(s), int(d))] for s, d in queries], dtype=np.float64)


def rank_summary(ranks: np.ndarray) -> dict:
    if len(ranks) == 0:
        return {"n": 0}
    out = {"n": int(len(ranks)), "mrr": float(np.mean(1.0 / ranks)),
           "mean_rank": float(np.mean(ranks))}
    for k in HITS_AT:
        out[f"hits@{k}"] = float(np.mean(ranks <= k))
    return out


def evaluate_relation(scorer: Scorer, et: tuple, queries: np.ndarray,
                      known_by_src: dict[int, set[int]], cand_mask: np.ndarray,
                      src_cold: np.ndarray, dst_cold: np.ndarray) -> dict:
    if len(queries) == 0:
        return {"all": {"n": 0}}
    ranks = filtered_ranks(scorer, et, queries, known_by_src, cand_mask)
    cold = src_cold[queries[:, 0]] | dst_cold[queries[:, 1]]
    return {
        "all": rank_summary(ranks),
        "kb_known": rank_summary(ranks[~cold]),
        "inductive": rank_summary(ranks[cold]),
        "inductive_src": rank_summary(ranks[src_cold[queries[:, 0]]]),
    }


def train_shallow_rotate(train_edges: dict[tuple, np.ndarray], num_nodes: dict[str, int],
                         rel_to_idx: dict[tuple, int], known_by_src, cand_masks,
                         dim: int = 64, epochs: int = 30, batch: int = 4096,
                         neg_ratio: int = 4, lr: float = 5e-3, device="cpu", seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    types = sorted({et[0] for et in train_edges} | {et[2] for et in train_edges})
    emb = torch.nn.ModuleDict({
        t: torch.nn.Embedding(num_nodes[t], dim, sparse=True) for t in types
    }).to(device)
    for t in types:
        torch.nn.init.normal_(emb[t].weight, std=0.1)
    pred = RotatE(max(rel_to_idx.values()) + 1, dim).to(device)
    opt_s = torch.optim.SparseAdam(list(emb.parameters()), lr=lr)
    opt_d = torch.optim.Adam(pred.parameters(), lr=lr)
    cand_idx = {et: np.flatnonzero(cand_masks[et]) for et in train_edges}

    for ep in range(epochs):
        total = 0.0
        for et, pos in train_edges.items():
            if len(pos) == 0:
                continue
            perm = rng.permutation(len(pos))
            for st in range(0, len(pos), batch):
                p = pos[perm[st:st + batch]]
                s = np.repeat(p[:, 0], neg_ratio)
                d = rng.choice(cand_idx[et], size=len(s))
                src = np.concatenate([p[:, 0], s])
                dst = np.concatenate([p[:, 1], d])
                y = np.concatenate([np.ones(len(p)), np.zeros(len(s))]).astype(np.float32)
                src_t = torch.as_tensor(src, device=device)
                dst_t = torch.as_tensor(dst, device=device)
                rel = torch.full((len(src),), rel_to_idx[et], device=device, dtype=torch.long)
                logit = pred(emb[et[0]](src_t), emb[et[2]](dst_t), rel)
                loss = F.binary_cross_entropy_with_logits(logit, torch.as_tensor(y, device=device))
                opt_s.zero_grad(); opt_d.zero_grad()
                loss.backward()
                opt_s.step(); opt_d.step()
                total += float(loss)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"    shallow RotatE epoch {ep+1}/{epochs} loss={total:.2f}")
    with torch.no_grad():
        z = {t: emb[t].weight.detach().cpu() for t in types}
    return z, pred.cpu().eval()


def degree_bias(scorer: Scorer, et, src_sample: np.ndarray, dst_degree: np.ndarray,
                cand_mask: np.ndarray) -> dict:
    if len(src_sample) == 0 or cand_mask.sum() < 3:
        return {}
    S = scorer.score(et, src_sample)[:, cand_mask]
    deg = dst_degree[cand_mask]
    if np.all(deg == deg[0]):
        return {"note": "constant degree"}
    mean_rho = spearmanr(S.mean(0), deg).statistic
    per = [spearmanr(r, deg).statistic for r in S[: min(len(S), 50)]]
    per = [p for p in per if p is not None and not math.isnan(p)]
    return {"spearman_mean_score_vs_degree": float(mean_rho),
            "spearman_per_query_mean": float(np.mean(per)) if per else None}


def _topk(row: np.ndarray, k: int) -> set[int]:
    k = min(k, int(np.isfinite(row).sum()))
    if k <= 0:
        return set()
    return set(np.argpartition(-row, k - 1)[:k].tolist())


def head_swap(scorer: Scorer, et, queries: np.ndarray, src_pool: np.ndarray,
              cand_mask: np.ndarray, known_by_src, k: int = 10, n: int = 300,
              seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    if len(queries) == 0 or len(src_pool) < 2:
        return {}
    q = queries[rng.choice(len(queries), size=min(n, len(queries)), replace=False)]
    swapped = np.array([rng.choice(src_pool[src_pool != s]) for s in q[:, 0]])
    S0 = scorer.score(et, q[:, 0]); S1 = scorer.score(et, swapped)
    S0[:, ~cand_mask] = -np.inf; S1[:, ~cand_mask] = -np.inf
    jac, rr0, rr1 = [], [], []
    for i, (s, d) in enumerate(q):
        a, b = _topk(S0[i], k), _topk(S1[i], k)
        jac.append(len(a & b) / max(len(a | b), 1))
        for S, acc in ((S0[i], rr0), (S1[i], rr1)):
            row = S.copy()
            filt = [o for o in known_by_src.get(int(s), ()) if o != d]
            if filt:
                row[filt] = -np.inf
            acc.append(1.0 / (1.0 + (row > row[d]).sum() + 0.5 * ((row == row[d]).sum() - 1)))
    return {"topk_jaccard_orig_vs_swapped": float(np.mean(jac)),
            "mrr_true_head": float(np.mean(rr0)),
            "mrr_swapped_head": float(np.mean(rr1)),
            "k": k, "n": int(len(q))}


def named_heads(scorer: Scorer, et, heads: dict[str, int], cand_mask: np.ndarray,
                k: int = 20) -> dict:
    names = [n for n in heads if heads[n] is not None]
    if len(names) < 2:
        return {"note": f"need >=2 named heads present, have {names}"}
    S = scorer.score(et, np.array([heads[n] for n in names]))
    S[:, ~cand_mask] = -np.inf
    tops = {n: _topk(S[i], k) for i, n in enumerate(names)}
    finite = cand_mask
    out = {"k": k, "pairs": {}}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            out["pairs"][f"{a}~{b}"] = {
                "topk_jaccard": len(tops[a] & tops[b]) / max(len(tops[a] | tops[b]), 1),
                "spearman_scores": float(spearmanr(S[i][finite], S[j][finite]).statistic),
            }
    return out


def topk_pool(scorer: Scorer, et, positives_by_src: dict[int, set[int]],
              exclude_by_src: dict[int, set[int]], cand_mask: np.ndarray,
              k: int = 20, batch: int = 256) -> dict:
    srcs = np.fromiter(positives_by_src.keys(), dtype=np.int64)
    scores, labels = [], []
    for start in range(0, len(srcs), batch):
        chunk = srcs[start:start + batch]
        S = scorer.score(et, chunk).astype(np.float32)
        S[:, ~cand_mask] = -np.inf
        for i, s in enumerate(chunk):
            row = S[i]
            ex = list(exclude_by_src.get(int(s), ()))
            if ex:
                row[ex] = -np.inf
            top = _topk(row, k)
            pos = positives_by_src[int(s)]
            for d in top:
                scores.append(float(row[d])); labels.append(1 if d in pos else 0)
    return {"scores": np.asarray(scores), "labels": np.asarray(labels, dtype=np.int64),
            "n_pos_total": int(sum(len(v) for v in positives_by_src.values())),
            "n_sources": int(len(srcs)), "k": k}


def fit_calibrator(scores: np.ndarray, labels: np.ndarray, min_pos_isotonic: int = 30,
                   min_pos_platt: int = 10) -> dict | None:
    n_pos = int(labels.sum())
    if n_pos < min_pos_platt or n_pos == len(labels):
        return None
    if n_pos >= min_pos_isotonic:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(scores, labels)
        return {"method": "isotonic", "x": iso.X_thresholds_.tolist(),
                "y": iso.y_thresholds_.tolist(), "n_pos": n_pos, "n": int(len(labels))}
    lr = LogisticRegression(max_iter=1000)
    lr.fit(scores.reshape(-1, 1), labels)
    return {"method": "platt", "coef": float(lr.coef_[0][0]),
            "intercept": float(lr.intercept_[0]), "n_pos": n_pos, "n": int(len(labels))}


def apply_calibrator(cal: dict | None, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if not cal:
        return np.full(scores.shape, np.nan)
    if cal["method"] == "isotonic":
        return np.interp(scores, np.asarray(cal["x"]), np.asarray(cal["y"]))
    return 1.0 / (1.0 + np.exp(-(cal["coef"] * scores + cal["intercept"])))


def calibration_report(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> dict:
    if len(probs) == 0 or np.isnan(probs).all():
        return {}
    edges = np.linspace(0, 1, bins + 1)
    ece, curve = 0.0, []
    for i in range(bins):
        m = (probs >= edges[i]) & ((probs < edges[i + 1]) if i < bins - 1 else (probs <= 1.0))
        if not m.any():
            continue
        conf, acc = float(probs[m].mean()), float(labels[m].mean())
        ece += m.mean() * abs(conf - acc)
        curve.append({"bin": [float(edges[i]), float(edges[i + 1])], "mean_pred": conf,
                      "frac_pos": acc, "count": int(m.sum())})
    return {"ece": float(ece), "brier": float(np.mean((probs - labels) ** 2)),
            "reliability": curve, "n": int(len(probs)), "pos_rate": float(labels.mean())}


def select_threshold(probs: np.ndarray, labels: np.ndarray, n_pos_total: int,
                     target_precision: float, min_emit: int = 20) -> dict:
    if len(probs) == 0:
        return {"threshold": None, "reason": "empty_pool"}
    order = np.argsort(-probs, kind="stable")
    p, y = probs[order], labels[order]
    tp = np.cumsum(y); n = np.arange(1, len(y) + 1)
    prec = tp / n
    best = None
    last_of_value = np.r_[p[1:] != p[:-1], True]
    for i in np.flatnonzero(last_of_value):
        if n[i] >= min_emit and prec[i] >= target_precision:
            best = i
    if best is None:
        max_prec = float(prec[min_emit - 1:].max()) if len(prec) >= min_emit else float(prec.max())
        return {"threshold": None, "reason": "target_precision_unreachable",
                "best_precision_at_min_emit": max_prec}
    return {"threshold": float(p[best]), "precision": float(prec[best]),
            "emitted": int(n[best]), "true_positives": int(tp[best]),
            "recall": float(tp[best] / max(n_pos_total, 1))}
