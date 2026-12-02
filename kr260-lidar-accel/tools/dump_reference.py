"""Dump float32 reference tensors at every accelerator boundary, built from the UPSTREAM model code.

These are the "expected answers" for equivalence checks of the quantized DPU path, the HLS raster
output and the host glue. Run inside the Vitis AI container (CPU torch 1.13.1):

  tools/vai.sh tf python tools/dump_reference.py --model transfuser_2022 --synthetic 4
  tools/vai.sh if python tools/dump_reference.py --model interfuser      --synthetic 4
  # with real weights / clips (from Disha):
  tools/vai.sh tf python tools/dump_reference.py --model transfuser_2022 \
      --weights ckpt/model_seed1_39.pth --args-txt ckpt/args.txt --points clips/*.npy

Without --weights the model is randomly initialised (seeded) and the output folder is tagged
"random": those tensors check the PLUMBING (hooks, shapes, file format, comparisons), not accuracy.

Output: reference/<model>/<tag>/frame_XXXX/<tensor>.npy + index.json (shapes, dtypes, sha256,
provenance: weights sha256 or seed, upstream commit, torch/timm versions, input sha256).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import upstream_reference as up                      # noqa: E402
from bench.bench_raster_cpu import synthetic_cloud   # noqa: E402
import yaml                                          # noqa: E402  (in the Vitis AI container)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Recorder:
    """Forward hooks that capture module inputs/outputs by name (one value per call)."""

    def __init__(self):
        self.t: dict[str, list[torch.Tensor]] = {}
        self.handles = []

    def _put(self, name, x):
        if isinstance(x, (tuple, list)):
            x = x[-1] if name.endswith("[-1]") else x[0]
        self.t.setdefault(name.replace("[-1]", ""), []).append(x.detach().clone())

    def out(self, module, name):
        self.handles.append(module.register_forward_hook(lambda m, i, o: self._put(name, o)))

    def inp(self, module, name):
        self.handles.append(module.register_forward_pre_hook(lambda m, i: self._put(name, i)))

    def flat(self) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in self.t.items():
            if len(v) == 1:
                out[k] = v[0]
            else:
                for j, x in enumerate(v):
                    out[f"{k}_{j + 1}"] = x
        return out


# ------------------------------------------------------------------------------------ TransFuser
def build_transfuser(a):
    sys.path.insert(0, str(ROOT / "third_party/transfuser/team_code_transfuser"))
    from config import GlobalConfig        # upstream; imports only os
    from transfuser import TransfuserBackbone
    cfg = GlobalConfig(setting="eval")             # as submission_agent.py
    args = json.loads(Path(a.args_txt).read_text()) if a.args_txt else {}
    img_arch = args.get("image_architecture", a.image_architecture)
    lid_arch = args.get("lidar_architecture", a.lidar_architecture)
    use_vel = bool(args.get("use_velocity", a.use_velocity))
    for k in ("n_layer", "use_target_point_image", "use_point_pillars"):
        if k in args:
            setattr(cfg, k, args[k])
    if cfg.use_point_pillars:
        raise SystemExit("point pillars not supported by this dumper yet")
    if args.get("backbone", "transFuser") != "transFuser":
        raise SystemExit(f"backbone {args['backbone']} is not TransFuser")
    skipped = _skip_imagenet_download()
    torch.manual_seed(a.seed)
    net = TransfuserBackbone(cfg, img_arch, lid_arch, use_velocity=use_vel).eval()
    info = {"image_architecture": img_arch, "lidar_architecture": lid_arch, "use_velocity": use_vel,
            "use_target_point_image": bool(cfg.use_target_point_image), "n_layer": cfg.n_layer, "img_resolution": list(cfg.img_resolution),
            "skipped_imagenet_pretrained_downloads": len(skipped)}
    if a.weights:
        sd = torch.load(a.weights, map_location="cpu")
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}   # DDP prefix, as agent
        sd = {k[len("_model."):]: v for k, v in sd.items() if k.startswith("_model.")}
        res = net.load_state_dict(sd, strict=False)
        info["missing_keys"], info["unexpected_keys"] = res.missing_keys, res.unexpected_keys
        if res.missing_keys:
            raise SystemExit(f"checkpoint is missing backbone keys: {res.missing_keys[:8]} ...")
    return net, cfg, info


def run_transfuser(net, cfg, a, xyz, rng):
    m = net.lidar_encoder._model
    r = Recorder()
    r.inp(m.conv1, "lidar_bev")
    for k in range(1, 5):
        r.out(getattr(m, f"layer{k}"), f"lidar_s{k}")              # DPU output of stage k (pre-fusion)
    for k in range(2, 5):
        r.inp(getattr(m, f"layer{k}"), f"lidar_s{k - 1}_fused")    # host fusion result = DPU input
    r.out(net.avgpool_lidar, "lidar_anchor")                       # 8x8 tokens into GPT k (x4)
    for k in range(1, 5):
        r.out(getattr(net, f"transformer{k}"), f"lidar_gpt{k}[-1]")  # GPT k LiDAR output (8x8), host
    im = net.image_encoder.features                                # camera branch, same stage naming
    r.inp(im.conv1, "image_norm")                                  # ImageNet-normalized image into the stem
    for k in range(1, 5):
        r.out(getattr(im, f"layer{k}"), f"image_s{k}")
    for k in range(2, 5):
        r.inp(getattr(im, f"layer{k}"), f"image_s{k - 1}_fused")
    r.inp(net.change_channel_conv_image, "image_s4_fused")
    r.out(net.change_channel_conv_image, "image_cc")
    r.inp(net.change_channel_conv_lidar, "lidar_s4_fused")         # host fusion 4 result
    r.out(net.change_channel_conv_lidar, "lidar_cc")               # 1x1 1512->512
    bev = up.transfuser_prepare_lidar(xyz)                         # verbatim upstream preprocessing
    if cfg.use_target_point_image:
        from golden.transfuser_input import target_image
        bev = np.concatenate((bev, target_image((a.target_x, a.target_y))[None]))
    lidar = torch.from_numpy(bev)[None]
    H, W = cfg.img_resolution
    image = torch.from_numpy(rng.uniform(0, 255, (1, 3, H, W)).astype(np.float32))  # synthetic
    vel = torch.tensor([[a.velocity]], dtype=torch.float32)
    with torch.no_grad():
        feats, img_grid, fused = net(image, lidar, vel)
    t = r.flat()
    for i, p in enumerate(feats):
        t[f"bev_p{i + 2}"] = p
    t["fused_features"] = fused
    t["image_input"] = image
    return t


# ------------------------------------------------------------------------------------ InterFuser
class _TrainingOnlyStub:
    """Placeholder for a training-only dependency that the vendored timm imports at module level
    (imgaug, used by timm/data/augmenter.py for dataset augmentation). Any real use raises."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _TrainingOnlyStub(f"{self._name}.{k}")

    def __call__(self, *a, **k):
        raise RuntimeError(f"{self._name} is a stub (training-only dependency not installed)")


def _stub_missing(mods):
    import importlib
    import types
    stubbed = []
    for m in mods:
        try:
            importlib.import_module(m)
        except ImportError:
            mod = types.ModuleType(m)
            mod.__getattr__ = lambda k, m=m: _TrainingOnlyStub(f"{m}.{k}")
            sys.modules[m] = mod
            stubbed.append(m)
    return stubbed


def _skip_imagenet_download() -> list:
    """Both upstreams build their CAMERA backbone with pretrained=True (ImageNet download). The
    container has no network, and the real checkpoint overwrites those weights afterwards
    (InterFuser: strict load; TransFuser: every backbone key is checked present). LiDAR branches
    are built with pretrained=False upstream, so they are unaffected."""
    import timm.models.helpers as helpers
    skipped = []
    helpers.load_pretrained = lambda *args, **kw: skipped.append(1)
    return skipped


def build_interfuser(a):
    stubbed = _stub_missing(["imgaug"])
    from timm.models import create_model        # InterFuser's vendored timm (tools/vai.sh if)
    import timm
    if not timm.__version__.startswith("0.4"):
        raise SystemExit(f"expected InterFuser's vendored timm 0.4.x, got {timm.__version__}")
    skipped = _skip_imagenet_download()
    torch.manual_seed(a.seed)
    net = create_model("interfuser_baseline").eval()
    info = {"timm": timm.__version__, "stubbed_training_only_modules": stubbed,
            "skipped_imagenet_pretrained_downloads": len(skipped)}
    if a.weights:
        sd = torch.load(a.weights, map_location="cpu")["state_dict"]     # as interfuser_agent.py
        net.load_state_dict(sd)                                          # strict, as upstream
    return net, None, info


def run_interfuser(net, cfg, a, xyz, rng):
    e = net.lidar_patch_embed
    r = Recorder()
    r.inp(e.backbone, "lidar_bev")
    r.out(e.backbone, "lidar_backbone[-1]")       # resnet18d stage-4 features (1,512,7,7)
    r.out(e.proj, "lidar_token")                  # 1x1 proj 512->256
    r.out(e, "lidar_token_glob[-1]")              # spatial mean (1,256,1)
    r.out(net.rgb_patch_embed.proj, "rgb_token")  # camera tokens: _1 front, _2 left, _3 right, _4 center
    bev = up.interfuser_tick_lidar(xyz, a.compass, (0.0, 0.0), apply_transform=True)
    img = lambda *s: torch.from_numpy(rng.normal(0, 1, s).astype(np.float32))  # synthetic, post-normalisation scale
    # sizes as interfuser_agent.py: front create_carla_rgb_transform(224); left/right (128); center (128, no scale)
    x = {"rgb": img(1, 3, 224, 224), "rgb_left": img(1, 3, 128, 128), "rgb_right": img(1, 3, 128, 128),
         "rgb_center": img(1, 3, 128, 128), "lidar": torch.from_numpy(bev)[None],
         "measurements": torch.from_numpy(rng.uniform(0, 1, (1, 7)).astype(np.float32)),
         "target_point": torch.tensor([[a.target_x, a.target_y]], dtype=torch.float32)}
    with torch.no_grad():
        outs = net(x)
    t = r.flat()
    names = ["traffic", "pred_wp", "is_junction", "traffic_light_state", "stop_sign", "traffic_feature"]
    for n, o in zip(names, outs if isinstance(outs, (tuple, list)) else [outs]):
        if torch.is_tensor(o):
            t[n if n == "pred_wp" else f"out_{n}"] = o
    for k in ("rgb", "rgb_left", "rgb_right", "rgb_center", "measurements", "target_point"):
        t[f"input_{k}"] = x[k]
    return t


MODELS = {"transfuser_2022": (build_transfuser, run_transfuser),
          "interfuser": (build_interfuser, run_interfuser)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--weights")
    ap.add_argument("--args-txt", help="TransFuser checkpoint args.txt (JSON)")
    ap.add_argument("--points", nargs="*", default=[], help=".npy files, (N,>=3) float32 sensor frame")
    ap.add_argument("--synthetic", type=int, default=0, help="number of synthetic clouds")
    ap.add_argument("--n-points", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag")
    ap.add_argument("--out", default=str(ROOT / "reference"))
    # TransFuser defaults = train.py defaults; args.txt overrides them
    ap.add_argument("--image-architecture", default="regnety_032")
    ap.add_argument("--lidar-architecture", default="regnety_032")
    ap.add_argument("--use-velocity", type=int, default=0)
    ap.add_argument("--velocity", type=float, default=5.0)
    # InterFuser
    ap.add_argument("--compass", type=float, default=0.0)
    ap.add_argument("--target-x", type=float, default=0.0)
    ap.add_argument("--target-y", type=float, default=20.0)
    a = ap.parse_args(argv)

    torch.set_num_threads(1)                 # deterministic op order on CPU
    rng = np.random.default_rng(a.seed)
    clouds = [(Path(p).stem, np.load(p)[:, :3].astype(np.float32)) for f in a.points for p in sorted(glob.glob(f))]
    clouds += [(f"synthetic_{i:03d}", synthetic_cloud(rng, a.n_points)) for i in range(a.synthetic)]
    if not clouds:
        raise SystemExit("give --points and/or --synthetic N")

    build, run = MODELS[a.model]
    net, cfg, info = build(a)
    adapter = yaml.safe_load((ROOT / f"configs/adapters/{a.model}.yaml").read_text())
    if a.model == "transfuser_2022" and cfg.use_target_point_image:
        for boundary in adapter["downstream"]["boundary_tensors"]:
            if boundary["name"] == "lidar_bev":
                boundary["shape"][1] = 3
        info["target_point"] = [a.target_x, a.target_y]
    tag = a.tag or (f"w_{sha256_file(a.weights)[:12]}" if a.weights else f"random_seed{a.seed}")
    out = Path(a.out) / a.model / tag
    out.mkdir(parents=True, exist_ok=True)

    index = {
        "model": a.model, "tag": tag,
        "weights": {"path": a.weights, "sha256": sha256_file(a.weights)} if a.weights else
                   {"random_init_seed": a.seed, "note": "plumbing check only, not accuracy"},
        "args_txt": {"path": a.args_txt, "sha256": sha256_file(a.args_txt)} if a.args_txt else None,
        "upstream_commit": adapter["upstream"]["commit"],
        "torch": torch.__version__, "build_info": info, "argv": sys.argv,
        "frames": [],
    }
    for fi, (name, xyz) in enumerate(clouds):
        frame_rng = np.random.default_rng([a.seed, fi])      # per-frame synthetic camera inputs
        tensors = run(net, cfg, a, xyz, frame_rng)
        fd = out / f"frame_{fi:04d}"
        fd.mkdir(exist_ok=True)
        np.save(fd / "points.npy", xyz)
        entry = {"frame": fi, "source": name, "points_sha256": sha256_arr(xyz), "n_points": len(xyz), "tensors": {}}
        for k, v in tensors.items():
            arr = v.numpy().astype(np.float32, copy=False)
            np.save(fd / f"{k}.npy", arr)
            entry["tensors"][k] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": sha256_arr(arr)}
        index["frames"].append(entry)
        print(f"{fd}: {len(tensors)} tensors")
    missing = [b["name"] for b in adapter["downstream"]["boundary_tensors"]
               if b["name"] not in index["frames"][0]["tensors"]]
    index["adapter_boundaries_not_dumped"] = missing      # e.g. pred_wp needs the full mmdet model
    bad = [(b["name"], b["shape"], index["frames"][0]["tensors"][b["name"]]["shape"])
           for b in adapter["downstream"]["boundary_tensors"] if b["name"] in index["frames"][0]["tensors"]
           and index["frames"][0]["tensors"][b["name"]]["shape"] != b["shape"]]
    if bad:
        raise SystemExit(f"boundary shapes differ from adapter config: {bad}")
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"-> {out}/index.json")


if __name__ == "__main__":
    main()
