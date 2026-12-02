"""Export InterFuser's host-side part (everything after forward_features: transformer encoder,
decoder, waypoint GRU and prediction heads) to ONNX, for timing on the A53 with ONNX Runtime.

  tools/vai.sh if python tools/export_interfuser_head_onnx.py --out build/interfuser_head_onnx

The code below `forward` is the upstream Interfuser.forward from "bs = ..." on (non-end2end, GRU
head), unchanged except that it receives the features instead of computing them. Inputs and the
PyTorch outputs of one synthetic frame are saved so the board can verify ONNX Runtime.
Random weights: timing does not depend on weight values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import dump_reference as dr                          # noqa: E402
from bench.bench_raster_cpu import synthetic_cloud   # noqa: E402


class InterfuserHead(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features, measurements, target_point):
        n = self.net
        bs = measurements.shape[0]
        tgt = n.position_encoding(torch.ones((bs, 1, 20, 20), device=features.device))
        tgt = tgt.flatten(2)
        tgt = torch.cat([tgt, n.query_pos_embed.repeat(bs, 1, 1)], 2)
        tgt = tgt.permute(2, 0, 1)
        memory = n.encoder(features, mask=n.attn_mask)
        hs = n.decoder(n.query_embed.repeat(1, bs, 1), memory, query_pos=tgt)[0]
        hs = hs.permute(1, 0, 2)
        traffic_feature = hs[:, :400]
        is_junction_feature = hs[:, 400]
        traffic_light_state_feature = hs[:, 400]
        stop_sign_feature = hs[:, 400]
        waypoints_feature = hs[:, 401:411]
        waypoints = n.waypoints_generator(waypoints_feature, target_point)
        is_junction = n.junction_pred_head(is_junction_feature)
        traffic_light_state = n.traffic_light_pred_head(traffic_light_state_feature)
        stop_sign = n.stop_sign_head(stop_sign_feature)
        velocity = measurements[:, 6:7].unsqueeze(-1)
        velocity = velocity.repeat(1, 400, 32)
        traffic_feature_with_vel = torch.cat([traffic_feature, velocity], dim=2)
        traffic = n.traffic_pred_head(traffic_feature_with_vel)
        return traffic, waypoints, is_junction, traffic_light_state, stop_sign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "build" / "interfuser_head_onnx"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--weights")
    ap.add_argument("--compass", type=float, default=0.0)
    ap.add_argument("--target-x", type=float, default=0.0)
    ap.add_argument("--target-y", type=float, default=20.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    net, cfg, info = dr.build_interfuser(a)
    net.eval()
    if net.end2end or net.waypoints_pred_head != "gru":
        raise SystemExit("expected interfuser_baseline (non-end2end, GRU waypoint head)")

    cap = {}
    orig_ff = net.forward_features

    def ff(*args, **kw):
        f = orig_ff(*args, **kw)
        cap["features"] = f.detach().clone()
        return f
    net.forward_features = ff
    rng = np.random.default_rng(a.seed)
    t = dr.run_interfuser(net, cfg, a, synthetic_cloud(rng, 30000), np.random.default_rng([a.seed, 0]))
    net.forward_features = orig_ff

    head = InterfuserHead(net).eval()
    feats, meas, tp = cap["features"], t["input_measurements"], t["input_target_point"]
    with torch.no_grad():
        outs = head(feats, meas, tp)
    # the wrapper must reproduce the full upstream forward's outputs exactly
    ref = {"traffic": t["out_traffic"], "waypoints": t["pred_wp"], "is_junction": t["out_is_junction"],
           "traffic_light_state": t["out_traffic_light_state"], "stop_sign": t["out_stop_sign"]}
    names = list(ref)
    for nm, o in zip(names, outs):
        if not torch.equal(o, ref[nm]):
            raise SystemExit(f"head wrapper differs from upstream forward on {nm}")
    path = out / "interfuser_head.onnx"
    torch.onnx.export(head, (feats, meas, tp), str(path), opset_version=a.opset,
                      input_names=["features", "measurements", "target_point"], output_names=names,
                      do_constant_folding=True)
    for nm, arr in (("features", feats), ("measurements", meas), ("target_point", tp)):
        np.save(out / f"interfuser_head_{nm}.npy", arr.numpy())
    for nm, o in zip(names, outs):
        np.save(out / f"interfuser_head_{nm}.npy", o.numpy())
    n_par = sum(p.numel() for m in (net.encoder, net.decoder, net.waypoints_generator, net.junction_pred_head,
                                    net.traffic_light_pred_head, net.stop_sign_head, net.traffic_pred_head)
                for p in m.parameters())
    idx = {"build_info": info, "features_shape": list(feats.shape), "params_head": n_par,
           "onnx_bytes": path.stat().st_size, "outputs": names, "torch": torch.__version__}
    (out / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(json.dumps(idx))


if __name__ == "__main__":
    main()
