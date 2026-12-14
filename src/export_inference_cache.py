#!/usr/bin/env python3

from __future__ import annotations

import argparse
import pickle
import shutil
import time
from datetime import datetime, timezone

import numpy as np
import torch

import cti_splits
from cti_schema import LP_RELATIONS, MP_ONLY_RELATIONS, et_key
from lp_common import (
    CALIBRATION_PATH, DATA_DIR, ENCODER_PATH, FEATS_DIR, META_PATH, PREDICTOR_PATH,
    SPLITS_DIR, Encoder, dump_json, edge_index_dict_from, full_graph_embeddings,
    load_json, load_kb_graph, x_dict_torch,
)

CACHE_ROOT = DATA_DIR / "inference_cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", choices=("full", "train"), default="full")
    args = ap.parse_args()
    t0 = time.time()
    out = CACHE_ROOT / args.snapshot
    out.mkdir(parents=True, exist_ok=True)

    meta = load_json(META_PATH)
    g, _ = load_kb_graph()
    splits = cti_splits.load_splits(SPLITS_DIR)
    cutoffs = cti_splits.load_global_cutoffs(SPLITS_DIR)

    mp: dict[tuple, np.ndarray] = {}
    for et, (s, d, ts, _) in g.edges.items():
        if et[0] not in g.x or et[2] not in g.x:
            continue
        if et in LP_RELATIONS:
            if args.snapshot == "train":
                sp = splits.get(et)
                if sp is None:
                    continue
                si, di = g.id_to_idx[et[0]], g.id_to_idx[et[2]]
                arr = np.asarray([(si[a], di[b]) for a, b in sp.train if a in si and b in di],
                                 dtype=np.int64).reshape(-1, 2)
            else:
                arr = np.stack([s, d], 1)
        elif et in MP_ONLY_RELATIONS:
            keep = np.ones(len(s), dtype=bool)
            if args.snapshot == "train" and cutoffs:
                keep = np.isnan(ts) | (ts <= cutoffs[0])
            arr = np.stack([s[keep], d[keep]], 1)
        else:
            continue
        if len(arr):
            mp[et] = arr
    print(f"🧩 Snapshot '{args.snapshot}': {sum(len(v) for v in mp.values()):,} MP edges")

    encoder_ets = [tuple(et) for et in meta["encoder_edge_types"]]
    hp = meta["hyperparams"]
    encoder = Encoder(encoder_ets, meta["node_types"], hp["hidden_dim"], hp["out_dim"], hp["dropout"])
    x_t = x_dict_torch(g)
    ei = edge_index_dict_from({k: (v[:, 0], v[:, 1]) for k, v in mp.items()})
    from lp_common import materialize_lazy
    materialize_lazy(encoder, x_t, ei)
    encoder.load_state_dict(torch.load(ENCODER_PATH, map_location="cpu"), strict=True)

    print("🧮 Full-graph forward pass (CPU)...")
    z, h1 = full_graph_embeddings(encoder, x_t, ei, device="cpu", return_h1=True)

    known = {et_key(et): v.astype(np.int64) for et, v in mp.items() if et in LP_RELATIONS}
    train_deg = {}
    for et in LP_RELATIONS:
        if et in mp:
            train_deg[et_key(et)] = np.bincount(mp[et][:, 1], minlength=g.num_nodes(et[2])).astype(np.int32)
    torch.save({
        "z": {t: v.float() for t, v in z.items()},
        "h1": {t: v.half() for t, v in h1.items()},
        "mp_edges": {et_key(et): v.astype(np.int32) for et, v in mp.items()},
        "known_edges": known,
        "dst_degree": train_deg,
        "snapshot": args.snapshot,
    }, out / "kb_state.pt")

    with open(out / "kb_nodes.pkl", "wb") as f:
        pickle.dump({"node_ids": g.node_ids, "node_info": g.node_info}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)

    fdir = out / "features"
    fdir.mkdir(exist_ok=True)
    for t in g.x:
        shutil.copy2(FEATS_DIR / f"{t}.npy", fdir / f"{t}.npy")

    for src in (ENCODER_PATH, PREDICTOR_PATH, META_PATH, CALIBRATION_PATH):
        shutil.copy2(src, out / src.name)
    report_index = DATA_DIR / "report_index.json"
    dump_json({
        "snapshot": args.snapshot,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "train_end_ts": cutoffs[0] if cutoffs else None,
        "val_end_ts": cutoffs[1] if cutoffs else None,
        "mp_edges": int(sum(len(v) for v in mp.values())),
        "feature_schema_version": meta["feature_schema_version"],
        "report_index_available": report_index.exists(),
    }, out / "manifest.json")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"✅ Inference cache → {out}  ({total:.0f} MB, {time.time()-t0:.0f}s)")
    if args.snapshot == "full":
        print("   Deploy by copying this directory to the pod's data volume "
              "(src/data/inference_cache/full).")


if __name__ == "__main__":
    main()
