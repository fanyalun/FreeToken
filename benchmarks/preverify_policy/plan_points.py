"""Generate matched native top-h settings from an independent calibration."""

import argparse
from pathlib import Path

import numpy as np

from calibrate import write_modes_asset
from run_matrix import load, save


NATIVE_TOP_K = 8
DEFAULT_CACHE_PRIOR_STRENGTH = 0.5


def modes_points(weights, importance, levels):
    scores = weights * importance[:, None, None]
    values, frequencies = np.unique(scores, return_counts=True)
    dropped_before = np.concatenate(([0], np.cumsum(frequencies)))
    cutoffs = np.append(values, np.nextafter(values[-1], np.float32(np.inf)))
    for h in levels:
        target_count = scores.size * (NATIVE_TOP_K - h) // NATIVE_TOP_K
        position = int(np.argmin(np.abs(dropped_before - target_count)))
        # Runtime retains scores >= tau, including every route tied at the cutoff.
        yield dict(h=h, tau=float(cutoffs[position]),
                   target_skip_before_hit=target_count / scores.size,
                   calibrated_skip_before_hit=float(dropped_before[position] / scores.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path, help="Output directory from calibrate.py")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--h", type=int, choices=range(5), nargs="+", default=range(5),
                        help="Top-h settings to generate (default: 0 1 2 3 4)")
    parser.add_argument("--cache-prior-strength", type=float, default=DEFAULT_CACHE_PRIOR_STRENGTH,
                        help="One bias strength shared by all CCE settings (default: %(default)s)")
    args = parser.parse_args()
    if not 0 < args.cache_prior_strength <= 1:
        parser.error("--cache-prior-strength must be in (0, 1]")

    calibration, out = args.calibration.resolve(), args.out.resolve()
    importance_path = calibration / "importance.json"
    prior_path = calibration / "cache_prior.json"
    ranges = np.asarray(load(prior_path)["logit_ranges"], dtype=np.float32)
    if ranges.ndim != 1 or not ranges.size or not np.isfinite(ranges).all():
        raise ValueError("Cache-Prior needs finite layer logit ranges")
    levels = sorted(set(args.h))
    mode_levels = [h for h in levels if h > 0]
    modes, alignment = {}, {}
    if mode_levels:
        importance = np.asarray(load(importance_path)["importance"], dtype=np.float32)
        with np.load(calibration / "router_trace.npz", allow_pickle=False) as trace:
            weights = trace["weights"]
        if (weights.ndim != 3 or not weights.size or weights.shape[-1] != NATIVE_TOP_K
                or importance.shape != ranges.shape or importance.shape != (weights.shape[0],)):
            raise ValueError("Inconsistent router trace or calibration dimensions")
        if not np.isfinite(weights).all() or not np.isfinite(importance).all():
            raise ValueError("Non-finite router weights or layer importance")
        modes = {point["h"]: point for point in modes_points(weights, importance, mode_levels)}
        alignment.update(calibration_tokens=weights.shape[1], calibration_native_routes=weights.size)

    out.mkdir(parents=True, exist_ok=False)
    cases, points = [], []
    for h in levels:
        cases.append(dict(id=f"top-h{h}", policy="fixed_topk", top_h=h))
        point = dict(h=h, cache_prior=dict(protected=h, strength=args.cache_prior_strength))
        if h in modes:
            mode = modes[h]
            asset_path = out / f"modes-h{h}.json"
            write_modes_asset(importance_path, asset_path, mode["tau"], selection=mode)
            cases.append(dict(id=f"modes-h{h}", policy="modes", modes_calibration=str(asset_path)))
            point["modes"] = mode
        else:
            point["modes_shared_case"] = "top-h0"
        cases.append(dict(id=f"cache-prior-h{h}", policy="cache_prior",
                          cache_prior_strength=args.cache_prior_strength, cache_prior_protected=h,
                          cache_prior_calibration=str(prior_path)))
        points.append(point)
    save(out / "matrix.json", dict(cases=cases))
    save(out / "trace_alignment.json", dict(**alignment, points=points))


if __name__ == "__main__":
    main()
