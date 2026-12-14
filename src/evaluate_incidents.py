#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np

import cti_splits
from cti_schema import LP_RELATIONS, et_key
from infer import CorrelationEngine
from lp_common import DATA_DIR, EDGES_PATH, EVAL_DIR, NODES_PATH, REPORT_INDEX_PATH, SPLITS_DIR, dump_json, load_json

CACHE = DATA_DIR / "inference_cache" / "train"
TARGET_PRECISION = 0.95


def build_incident(rep, nodes_by_id, edges_by_node, snapshot_known, snapshot_mp_nodes):
    objs = [o for o in rep["objects"] if o in nodes_by_id]
    obj_set = set(objs)
    nodes = []
    for oid in objs:
        n = nodes_by_id[oid]
        nodes.append({"id": oid, "type": n["type"], "name": n.get("name"),
                      "description": n.get("description"), "labels": n.get("labels") or [],
                      "meta": n.get("meta") or {}, "inference_role": "report_node"})
    inputs, truth, seen = [], set(), set()
    for oid in objs:
        for e in edges_by_node.get(oid, ()):
            key = (e["src"], e["type"], e["dst"])
            if key in seen or e["src"] not in obj_set or e["dst"] not in obj_set:
                continue
            seen.add(key)
            et = (e["src_type"], e["type"], e["dst_type"])
            if et in LP_RELATIONS and key not in snapshot_known:
                truth.add(key)
            else:
                inputs.append({"src": e["src"], "src_type": e["src_type"], "dst": e["dst"],
                               "dst_type": e["dst_type"], "type": e["type"],
                               "role": "report_internal"})
    graph = {"report": {"id": rep["id"], "name": rep.get("name"),
                        "description": rep.get("description"), "labels": rep.get("labels")},
             "nodes": nodes, "edges": inputs}
    force_new = {oid for oid in objs if oid not in snapshot_mp_nodes}
    return graph, truth, force_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--max-reports", type=int, default=400)
    ap.add_argument("--mode", choices=("high_precision", "exploratory"), default="high_precision")
    args = ap.parse_args()
    t0 = time.time()

    cutoffs = cti_splits.load_global_cutoffs(SPLITS_DIR)
    if not cutoffs:
        raise RuntimeError("no global cut-offs in data/splits — run train_semantic.py")
    lo, hi = (cutoffs[1], float("inf")) if args.split == "test" else (cutoffs[0], cutoffs[1])
    reports = [r for r in load_json(REPORT_INDEX_PATH)
               if r.get("published_ts") and lo < r["published_ts"] <= hi and r.get("objects")]
    reports.sort(key=lambda r: r["published_ts"])
    if len(reports) > args.max_reports:
        idx = np.random.default_rng(0).choice(len(reports), args.max_reports, replace=False)
        reports = [reports[i] for i in sorted(idx)]
    print(f"🧪 {len(reports)} held-out reports ({args.split})")

    gnn = CorrelationEngine(CACHE, mode=args.mode, scorer="gnn", record_scores=True)
    scorer_names = ("gnn", "popularity", "ctibert_similarity")
    snapshot_known = set()
    for et, fwd in gnn.known.items():
        sids, dids = gnn.node_ids[et[0]], gnn.node_ids[et[2]]
        for s, ds in fwd.items():
            for d in ds:
                snapshot_known.add((sids[s], et[1], dids[d]))
    snapshot_mp_nodes = {gnn.node_ids[t][i] for t, deg in gnn.mp_degree.items()
                         for i in np.flatnonzero(deg)}

    wanted = {o for r in reports for o in r["objects"]}
    print("📥 loading report objects and their edges...")
    nodes_by_id = {}
    for t, nd in load_json(NODES_PATH).items():
        for nid, n in nd.items():
            if nid in wanted:
                nodes_by_id[nid] = n
    edges_by_node = defaultdict(list)
    for e in load_json(EDGES_PATH):
        if e["src"] in wanted and e["dst"] in wanted:
            edges_by_node[e["src"]].append(e)

    per_report, curve_pts = [], []
    rank_stats = {name: defaultdict(list) for name in scorer_names}
    cand_recall = defaultdict(lambda: [0, 0])
    rel_counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for k, rep in enumerate(reports, 1):
        graph, truth, force_new = build_incident(rep, nodes_by_id, edges_by_node,
                                                 snapshot_known, snapshot_mp_nodes)
        served_truth = {t for t in truth
                        if gnn.enabled((nodes_by_id[t[0]]["type"], t[1], nodes_by_id[t[2]]["type"]))}
        results = {}
        for name in scorer_names:
            gnn.scorer = name
            results[name] = gnn.infer(graph, force_new_ids=force_new)
        gnn.scorer = "gnn"
        preds, diag = results["gnn"]
        emitted = {(p["source_id"], p["relationship_type"], p["target_id"]) for p in preds}
        tp = emitted & truth
        for p in preds:
            key = (p["source_id"], p["relationship_type"], p["target_id"])
            rk = et_key((p["source_type"], p["relationship_type"], p["target_type"]))
            rel_counts[rk]["tp" if key in truth else "fp"] += 1
        for t in served_truth - emitted:
            rk = et_key((nodes_by_id[t[0]]["type"], t[1], nodes_by_id[t[2]]["type"]))
            rel_counts[rk]["fn"] += 1
        per_report.append({"report": rep["id"], "truth": len(truth), "served_truth": len(served_truth),
                           "emitted": len(emitted), "tp": len(tp),
                           "abstentions": len(diag.get("abstentions", []))})
        for s in diag["scored"]:
            if s["enabled"]:
                curve_pts.append((s["prob"], (s["src"], s["relation"].split("|")[1], s["dst"]) in truth,
                                  rep["id"], s["rank"]))

        for name, (_, d) in results.items():
            by_anchor = defaultdict(list)
            for s in d["scored"]:
                by_anchor[(s["relation"], s["src"])].append(s)
            for (rel, src), items in by_anchor.items():
                rel_name = rel.split("|")[1]
                pos = [it["raw"] for it in items if (src, rel_name, it["dst"]) in truth]
                neg = np.asarray([it["raw"] for it in items if (src, rel_name, it["dst"]) not in truth])
                if not pos or len(neg) == 0:
                    continue
                for v in pos:
                    rank_stats[name][rel].append(1.0 + (neg > v).sum() + 0.5 * (neg == v).sum())
            if name == "gnn":
                cands = {(s["src"], s["relation"].split("|")[1], s["dst"]) for s in d["scored"]}
                for t in truth:
                    rk = et_key((nodes_by_id[t[0]]["type"], t[1], nodes_by_id[t[2]]["type"]))
                    cand_recall[rk][1] += 1
                    cand_recall[rk][0] += t in cands
        if k % 25 == 0:
            print(f"  {k}/{len(reports)} reports")

    tp = sum(r["tp"] for r in per_report); em = sum(r["emitted"] for r in per_report)
    served = sum(r["served_truth"] for r in per_report)
    with_truth = [r for r in per_report if r["served_truth"]]
    summary = {
        "split": args.split, "mode": args.mode, "reports": len(per_report),
        "precision": tp / em if em else None,
        "recall_served_relations": tp / served if served else None,
        "coverage": (sum(1 for r in with_truth if r["tp"]) / len(with_truth)) if with_truth else None,
        "abstention_rate": sum(1 for r in per_report if r["emitted"] == 0) / max(len(per_report), 1),
        "emitted": em, "true_positives": tp, "served_truth_facts": served,
        "all_truth_facts": sum(r["truth"] for r in per_report),
        "per_relation": {k: {**v, "precision": v["tp"] / max(v["tp"] + v["fp"], 1),
                             "recall": v["tp"] / max(v["tp"] + v["fn"], 1)}
                         for k, v in rel_counts.items()},
        "candidate_generator_recall": {k: {"proposed": a, "truth": b, "recall": a / max(b, 1)}
                                       for k, (a, b) in cand_recall.items()},
    }

    curve = []
    pts = [p for p in curve_pts if p[3] <= 5]
    reports_with_truth = {r["report"] for r in with_truth}
    for thr in np.linspace(0.05, 0.99, 48):
        sel = [p for p in pts if p[0] >= thr]
        if not sel:
            continue
        prec = sum(p[1] for p in sel) / len(sel)
        cov = len({p[2] for p in sel if p[1]} & reports_with_truth) / max(len(reports_with_truth), 1)
        curve.append({"threshold": float(thr), "precision": prec, "coverage": cov, "emitted": len(sel)})
    ok = [c for c in curve if c["precision"] >= TARGET_PRECISION and c["emitted"] >= 20]
    best = max(ok, key=lambda c: c["coverage"]) if ok else None
    summary["precision_coverage_curve"] = curve
    summary["production_goal"] = (
        f"≥{TARGET_PRECISION:.0%} precision on emitted correlations at "
        f"{best['coverage']:.1%} coverage (global threshold {best['threshold']:.2f})"
        if best else f"{TARGET_PRECISION:.0%} precision not reached at any threshold with ≥20 emissions")

    ranking = {}
    for name, rels in rank_stats.items():
        ranking[name] = {}
        for rel, ranks in rels.items():
            r = np.asarray(ranks, dtype=float)
            ranking[name][rel] = {"n": int(len(r)), "mrr": float(np.mean(1 / r)),
                                  **{f"recall@{k}": float(np.mean(r <= k)) for k in (1, 3, 5)}}
    summary["ranking_within_candidates"] = ranking

    dump_json({"summary": summary, "per_report": per_report}, EVAL_DIR / f"incident_eval_{args.split}.json")
    print("\n=== Incident-level evaluation ===")
    for k in ("reports", "precision", "recall_served_relations", "coverage", "abstention_rate",
              "emitted", "true_positives", "served_truth_facts", "all_truth_facts"):
        print(f"  {k:<26} {summary[k]}")
    print(f"  goal: {summary['production_goal']}")
    print("  ranking inside identical candidate sets (MRR):")
    rels = sorted({r for v in ranking.values() for r in v})
    for rel in rels:
        row = " ".join(f"{n}={ranking[n].get(rel, {}).get('mrr', float('nan')):.3f}" for n in ranking)
        print(f"    {rel:<48} {row}  (n={ranking['gnn'].get(rel, {}).get('n', 0)})")
    print(f"\n📊 → {EVAL_DIR / f'incident_eval_{args.split}.json'}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
