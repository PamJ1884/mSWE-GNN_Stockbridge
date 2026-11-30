"""Export RainMSGNN rollout predictions to the common evaluation format.

Run from anywhere:
    python stockbridge/export_predictions.py --checkpoint .../best.pt \
        --predictions-root ~/flood/03_outputs/comparisons/eval_protocol/predictions \
        --pt-manifest .../stockbridge_phase2plus3_300_manifest.csv \
        [--config .../config_used.json] [--dataset-root ...] [--split valid] [--events R002,R006] \
        [--model-name RainMSGNN] [--run-id seed1884_rain10] [--device auto|cpu|cuda] [--tolerance 1e-5]

What it does
------------
* Loads best.pt and the run's config_used.json (default: next to the
  checkpoint). The model is rebuilt from the checkpoint's own model_kwargs,
  feature sizes, num_scales and previous_t; the builder from the dataset's
  static graph (its static statistics do not depend on the events).
* For every event: the same rollout as the validation of
  train_rain_msgnn.py (m17k_metrics.evaluate_rollout): 24 steps from the
  dry CityCAT state at T0, constrained state fed back. Step k = 0..23
  predicts T(k+1).
* Events: the --split events of the PT manifest (default valid); test
  events are never loaded (asserted). Writes
  <predictions-root>/<model>/<run-id>/<split>/<event_id>.npy: float32
  (24, 305, 326) = (T1..T24, y, x), constrained H in metres, inactive cells
  0; event_id as in the PT manifest (e.g. R002_stockbridge_T000_T024). Plus
  meta.json (checkpoint path and sha256, config, git commit, events, checks)
  and export_report.json.

Checks (written to export_report.json; the script exits 1 if one fails)
-----------------------------------------------------------------------
(a) The exported files, read back and scored with the m17k_metrics
    functions (masked_mse, csi, mean_defined; same row formulas as
    evaluate_rollout), reproduce the H metrics of best_metrics.json:
    H_RMSE_active_mean, CSI_0p01/0p05/0p10_mean,
    final_step_pred_over_true_volume_mean, H_peak_ratio_mean,
    steps_with_all_dry_prediction (relative tolerance --tolerance, default
    1e-5; the maximum relative difference found is reported). Q is
    not exported, so the Q metrics are compared through a full
    evaluate_rollout of the model (also reported). Only when the exported
    events are the run's valid events.
(b) Every inactive cell of every exported file is 0.
(c) Alignment: the rollout target of step k equals the dataset H at T(k+1)
    on the active cells, and the dataset H raster equals the PT tensor
    H[..., k+1] on every cell (bit for bit), so file step k = PT obs T(k+1).

The checkpoint, the dataset and the PT files are only read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from stockbridge import dataset as sbd  # noqa: E402
from stockbridge.m17k_metrics import (  # noqa: E402
    CSI_THRESHOLDS, csi, evaluate_rollout, masked_mse, mean_defined, threshold_label)
from stockbridge.rain_msgnn import RainMSGNN  # noqa: E402
from stockbridge.rollout import rollout  # noqa: E402

N_STEPS = sbd.NT - 1  # 24
H_KEYS = ["H_RMSE_active_mean"] + [f"{threshold_label(t)}_mean" for t in CSI_THRESHOLDS] + [
    "final_step_pred_over_true_volume_mean", "H_peak_ratio_mean", "steps_with_all_dry_prediction"]
MODEL_KEYS = H_KEYS + ["Qmag_RMSE_active_mean", "Qmag_peak_ratio_mean", "swegnn_val_loss",
                       "steps_with_zero_Qmag_prediction", "raw_negative_H_fraction_mean",
                       "raw_negative_Qmag_fraction_mean"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None, help="default: config_used.json next to the checkpoint")
    p.add_argument("--best-metrics", type=Path, default=None, help="default: best_metrics.json next to the checkpoint")
    p.add_argument("--dataset-root", type=Path, default=None, help="default: args.dataset_root of the config")
    p.add_argument("--pt-manifest", type=Path, required=True,
                   help="PT manifest (event_id, split, view_path/source_path): file names and check (c)")
    p.add_argument("--split", choices=("valid", "train"), default="valid",
                   help="manifest split exported (default valid); test is never read")
    p.add_argument("--events", default=None,
                   help="comma list of short IDs (R002,...), a subset of --split (default: every event of the split)")
    p.add_argument("--predictions-root", type=Path, required=True,
                   help="writes <root>/<model>/<run-id>/<split>/<event_id>.npy + meta.json")
    p.add_argument("--model-name", default="RainMSGNN")
    p.add_argument("--run-id", default=None, help="default: the name of the checkpoint's folder (e.g. seed1884_rain10)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--tolerance", "--rtol", dest="tolerance", type=float, default=1e-5,
                   help="relative tolerance of check (a) (default 1e-5, as on the GPU; e.g. 1e-4 on the CPU)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def short_id(event_id: str) -> str:
    m = re.match(r"^(R\d+)", event_id)
    if not m:
        raise ValueError(f"cannot read a short event ID from {event_id!r}")
    return m.group(1)


def read_pt_manifest(path: Path) -> dict:
    """short ID -> {event_id, split, pt_path}; PT path resolved next to the manifest when possible."""
    path = Path(path)
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            cands = []
            if r.get("view_path"):
                cands.append(path.parent / r["split"] / Path(r["view_path"]).name)
            for k in ("view_path", "source_path"):
                if r.get(k):
                    cands.append(Path(r[k]))
            pt = next((c for c in cands if c.is_file()), cands[0] if cands else None)
            out[short_id(r["event_id"])] = {"event_id": r["event_id"], "split": r["split"], "pt_path": pt}
    return out


def rel_diff(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    return abs(a - b) / max(abs(b), 1e-12)


def compare(got: dict, ref: dict, keys, tolerance):
    diffs = {k: rel_diff(got.get(k), ref.get(k)) for k in keys if k in ref}
    worst = max(diffs, key=diffs.get) if diffs else None
    return {"max_relative_diff": diffs[worst] if diffs else None, "max_relative_diff_key": worst,
            "tolerance": tolerance, "ok": all(d <= tolerance for d in diffs.values()), "relative_diff": diffs,
            "got": {k: got.get(k) for k in diffs}, "reference": {k: ref.get(k) for k in diffs}}


def m17k_h_summary(pred_rasters: dict, node_events: list, flat_index0: torch.Tensor, n0: int, cell_area: float):
    """H metrics of evaluate_rollout computed from exported rasters (same m17k functions and row formulas)."""
    rows = []
    active = torch.ones(n0, dtype=torch.bool)
    for ne in node_events:
        pred = torch.from_numpy(pred_rasters[ne["event_id"]]).reshape(N_STEPS, -1)[:, flat_index0]  # (24, n0)
        for k in range(N_STEPS):
            H, true_H = pred[k], ne["H"][:n0, k + 1].cpu()
            row = {"event_id": ne["event_id"], "input_time_index": k,
                   "H_RMSE_active": masked_mse(H, true_H, active).sqrt().item(),
                   "true_H_max": true_H[active].max().item(), "pred_H_max": H[active].max().item(),
                   "pred_positive_cells": int((H[active] > 0).sum().item()),
                   "true_volume_m3": true_H[active].sum().item() * cell_area,
                   "pred_volume_m3": H[active].sum().item() * cell_area}
            for t in CSI_THRESHOLDS:
                row[threshold_label(t)] = csi(H[active], true_H[active], t)
            rows.append(row)
    out = {"H_RMSE_active_mean": sum(r["H_RMSE_active"] for r in rows) / len(rows),
           "steps_with_all_dry_prediction": sum(r["pred_positive_cells"] == 0 for r in rows)}
    for t in CSI_THRESHOLDS:
        lab = threshold_label(t)
        out[f"{lab}_mean"] = mean_defined([r[lab] for r in rows])
    final = [r for r in rows if r["input_time_index"] == N_STEPS - 1]
    out["final_step_pred_over_true_volume_mean"] = mean_defined(
        [r["pred_volume_m3"] / r["true_volume_m3"] if r["true_volume_m3"] > 0 else None for r in final])
    ratios = []
    for ne in node_events:
        er = [r for r in rows if r["event_id"] == ne["event_id"]]
        tp, pp = max(r["true_H_max"] for r in er), max(r["pred_H_max"] for r in er)
        ratios.append(pp / tp if tp > 0 else None)
    out["H_peak_ratio_mean"] = mean_defined(ratios)
    return out


def main(argv=None):
    t_start = time.perf_counter()
    args = parse_args(argv)
    ckpt_path = args.checkpoint.expanduser()
    run_dir = ckpt_path.parent
    config_path = (args.config or run_dir / "config_used.json").expanduser()
    best_path = (args.best_metrics or run_dir / "best_metrics.json").expanduser()
    config = json.loads(config_path.read_text())
    cargs = config["args"]
    root = (args.dataset_root or Path(cargs["dataset_root"])).expanduser()
    run_name = args.run_id or run_dir.name
    pred_dir = args.predictions_root.expanduser() / args.model_name / run_name / args.split
    if pred_dir.exists() and any(pred_dir.iterdir()) and not args.overwrite:
        sys.exit(f"{pred_dir} is not empty; use --overwrite")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          or args.device == "cuda" else "cpu")

    # events: short IDs -> dataset split
    # events: the --split events of the PT manifest (IDs only are read for the other splits)
    manifest = read_pt_manifest(args.pt_manifest.expanduser())
    split_ids = [e for e, m in manifest.items() if m["split"] == args.split]
    if args.events:
        ids = [e.strip() for e in args.events.split(",") if e.strip()]
        outside = [e for e in ids if e not in split_ids]
        if outside:
            sys.exit(f"--events not in the {args.split} split of the manifest: {outside}")
    else:
        ids = split_ids
    ids = sorted(ids, key=sbd._natural_event_key)
    split_of = {e: s for s in sbd.SPLITS for e in sbd.split_event_ids(root, s)}  # dataset split of each ID
    missing = [e for e in ids if e not in split_of]
    if missing:
        sys.exit(f"events not in {root}: {missing}")
    wrong = {e: split_of[e] for e in ids if split_of[e] != args.split}
    if wrong:
        sys.exit(f"dataset split differs from the manifest split {args.split}: {wrong}")
    assert not [e for e in ids if manifest[e]["split"] == "test" or split_of[e] == "test"], "test event selected"
    is_run_valid = sorted(ids, key=sbd._natural_event_key) == sorted(config["valid_event_ids"], key=sbd._natural_event_key)

    # model and builder
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_scales, previous_t = int(ckpt["num_scales"]), int(ckpt["previous_t"])
    dem, _ = sbd.load_static_dem(root)
    builder_cpu = sbd.StockbridgeMultiscale(dem, num_scales=num_scales, train_event_ids=config.get("train_event_ids"),
                                            previous_t=previous_t)
    builder = builder_cpu.to(device)
    model = RainMSGNN(int(ckpt["num_node_features"]), int(ckpt["num_edge_features"]), num_scales,
                      previous_t=previous_t, device=device, **ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n0 = int(builder_cpu.node_ptr[1])
    flat0 = builder_cpu.flat_index0
    active_raster = np.zeros(sbd.NUM_RASTER_CELLS, dtype=bool)
    active_raster[flat0.numpy()] = True
    print(f"Run {run_name} | checkpoint epoch {ckpt.get('epoch')} | device {device} | events {ids}", flush=True)

    pred_dir.mkdir(parents=True, exist_ok=True)
    report = {"checks": {}, "events": {}}
    node_events, rasters, align = [], {}, {}
    cell_area = float(cargs.get("cell_area", 25.0))
    loaded = []
    for eid in ids:
        assert manifest[eid]["split"] != "test" and split_of[eid] != "test", f"refusing to load test event {eid}"
        ev = sbd.load_event(root, split_of[eid], eid)
        loaded.append(eid)
        ne_cpu = builder_cpu.event_to_nodes(ev)
        ne = sbd.node_event_to(ne_cpu, device)
        with torch.inference_mode():
            ro = rollout(model, builder, ne, t0=0, n_steps=N_STEPS)
        H_nodes = ro["constrained"][:, :n0, 0].float().cpu()  # (24, n0)
        raster = torch.zeros(N_STEPS, sbd.NUM_RASTER_CELLS, dtype=torch.float32)
        raster[:, flat0] = H_nodes
        arr = raster.numpy().reshape(N_STEPS, sbd.NY, sbd.NX)
        name = manifest[eid]["event_id"]
        np.save(pred_dir / f"{name}.npy", arr)
        # (c) rollout target k == dataset H at T(k+1) on scale 0; dataset raster == PT H
        tgt = ro["target"][:, :n0, 0].cpu()
        ds_next = ev["H"][flat0][:, 1:].T  # (24, n0)
        c_target = bool(torch.equal(tgt, ds_next))
        pt_info = {"pt_path": str(manifest[eid]["pt_path"])}
        pt_path = manifest[eid]["pt_path"]
        if pt_path is not None and Path(pt_path).is_file():
            pt = torch.load(pt_path, map_location="cpu", weights_only=True)
            pt_H = pt[..., 0].reshape(-1, sbd.NT)  # (99430, 25), row-major y, x
            pt_info.update(dataset_H_equals_PT_H_all_steps=bool(torch.equal(pt_H, ev["H"])),
                           obs_T1_T24_equals_PT_H_1_24=bool(torch.equal(pt_H[:, 1:], ev["H"][:, 1:])),
                           PT_active_equals_grid_active=bool(np.array_equal(
                               (pt[..., 0, 4] < pt[..., 0, 4].max()).reshape(-1).numpy(), active_raster)))
            pt_ok = pt_info["dataset_H_equals_PT_H_all_steps"] and pt_info["PT_active_equals_grid_active"]
        else:
            pt_info["missing"] = True
            pt_ok = False
        align[eid] = {"rollout_target_equals_dataset_H_next": c_target, **pt_info, "ok": c_target and pt_ok}
        node_events.append(ne_cpu)
        rasters[eid] = arr
        print(f"  {eid} -> {name}.npy | target aligned {c_target} | PT aligned {pt_ok}", flush=True)

    # read back: (b) inactive cells, dtype and shape
    back, b_bad = {}, {}
    for eid in ids:
        a = np.load(pred_dir / f"{manifest[eid]['event_id']}.npy")
        if a.dtype != np.float32 or a.shape != (N_STEPS, sbd.NY, sbd.NX):
            b_bad[eid] = f"dtype {a.dtype} shape {a.shape}"
        nz = int((a.reshape(N_STEPS, -1)[:, ~active_raster] != 0).sum())
        if nz:
            b_bad[eid] = f"{nz} nonzero inactive cell-steps"
        if not np.isfinite(a).all() or (a < 0).any():
            b_bad[eid] = "non-finite or negative values"
        back[eid] = a
    test_ids = {e for e, m in manifest.items() if m["split"] == "test"}
    assert not test_ids & set(loaded), f"test events were loaded: {sorted(test_ids & set(loaded))}"
    report["loaded_events"] = loaded
    report["checks"]["b_inactive_zero"] = {"ok": not b_bad, "problems": b_bad}
    report["checks"]["c_alignment"] = {"ok": all(v["ok"] for v in align.values()), "per_event": align}

    # (a) exported files scored with m17k functions vs best_metrics.json; model vs best_metrics
    if is_run_valid and best_path.is_file():
        best = json.loads(best_path.read_text())["summary"]
        h = m17k_h_summary(back, node_events, flat0, n0, cell_area)
        report["checks"]["a_export_vs_best_metrics"] = compare(h, best, H_KEYS, args.tolerance)
        time_indices = list(range(int(cargs.get("start_time_index", 0)), int(cargs.get("end_time_index", 23)) + 1))
        full, _, _ = evaluate_rollout(model, builder, [sbd.node_event_to(ne, device) for ne in node_events],
                                      time_indices, cell_area)
        report["checks"]["a_model_vs_best_metrics_all_keys"] = compare(full, best, MODEL_KEYS, args.tolerance)
        report["checks"]["a_export_vs_model_same_code_path"] = compare(h, full, H_KEYS, args.tolerance)
    else:
        report["checks"]["a_export_vs_best_metrics"] = {
            "ok": None, "skipped": "events are not the run's valid events" if not is_run_valid
            else f"{best_path} not found"}

    ok = all(v.get("ok") in (True, None) for v in report["checks"].values())
    meta = {
        "model": args.model_name, "run_id": run_name, "split": args.split,
        "event_ids": [manifest[eid]["event_id"] for eid in ids],
        "test_events_loaded": 0,
        "preprocessing": "SWE-GNN multiscale dataset (dataset_root); rain features mm / rain_scale_mm "
                         "(model_kwargs); rollout of 24 steps from the dry CityCAT T0, constrained state "
                         "(H >= 0) fed back; scale-0 H painted on the raster with flat_index0",
        "format": "float32 .npy, (24, 305, 326) = (T1..T24, y, x), constrained H (m), inactive cells 0; "
                  "step k predicts T(k+1) from a rollout started at the dry CityCAT T0",
        "checkpoint": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_git_commit": ckpt.get("git_commit"),
        "config": str(config_path), "config_sha256": sha256_file(config_path),
        "config_args": cargs, "model_kwargs": ckpt["model_kwargs"],
        "num_scales": num_scales, "previous_t": previous_t,
        "dataset_root": str(root), "pt_manifest": str(args.pt_manifest),
        "events": {eid: manifest[eid]["event_id"] for eid in ids},
        "export_git_commit": git_commit(), "device": str(device), "torch": torch.__version__,
        "host": platform.node(), "checks_ok": ok, "tolerance_check_a": args.tolerance,
        "seconds": time.perf_counter() - t_start,
    }
    (pred_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (pred_dir / "export_report.json").write_text(json.dumps(report, indent=2, default=str))
    for name, c in report["checks"].items():
        extra = (f" (max rel diff {c['max_relative_diff']:.2e} in {c['max_relative_diff_key']}, "
                 f"tolerance {c['tolerance']:.0e})" if c.get("max_relative_diff") is not None else "")
        print(f"Check {name}: {c.get('ok')}{extra}", flush=True)
    print(f"{'OK' if ok else 'FAILED'}: {len(ids)} events -> {pred_dir} ({meta['seconds']:.0f} s)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
