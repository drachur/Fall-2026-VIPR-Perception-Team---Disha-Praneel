"""Tests for the measurement harness (bench/)."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import minyaml, power, recorder  # noqa: E402

MANIFEST = ROOT / "manifest" / "run_manifest.yaml"


def _fallback_loads(text, monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)   # force the stdlib parser
    return minyaml.loads(text)


def test_minyaml_matches_pyyaml_on_manifest(monkeypatch):
    yaml = pytest.importorskip("yaml")
    text = MANIFEST.read_text()
    ref = yaml.safe_load(text)
    ref["date"] = str(ref["date"])          # PyYAML returns a datetime.date; the fallback a string
    assert _fallback_loads(text, monkeypatch) == ref


def test_minyaml_subset(monkeypatch):
    text = "a:\n  b: 1\n  c: null\n  d: []\n  e: {}\n  f: 'x # y'  # comment\nempty:\ng: 0.5\n"
    assert _fallback_loads(text, monkeypatch) == {
        "a": {"b": 1, "c": None, "d": [], "e": {}, "f": "x # y"}, "empty": None, "g": 0.5}


def test_current_manifest_not_official_ready():
    missing = recorder.check_manifest(minyaml.loads(MANIFEST.read_text()))
    assert "board.boot_firmware" in missing and "measurement_protocol.power_boundary" in missing


def test_official_run_refused(tmp_path):
    with pytest.raises(RuntimeError, match="official run refused"):
        recorder.Run("m", "p", warmup=1, measured=1, official=True, results_dir=tmp_path)


def _filled_manifest(tmp_path, warm=2, meas=3):
    m = MANIFEST.read_text()
    for k in ["os_image", "kernel", "boot_firmware", "app_overlay", "dpu_arch_json",
              "dpu_fingerprint", "vart_xir_version", "power_mode"]:
        m = m.replace(f"  {k}: null", f"  {k}: x")
    m = m.replace("warmup_frames: null", f"warmup_frames: {warm}")
    m = m.replace("measured_frames: null", f"measured_frames: {meas}")
    m = m.replace("latency_boundary: null", "latency_boundary: test")
    m = m.replace("power_boundary: null", "power_boundary: test")
    p = tmp_path / "manifest.yaml"
    p.write_text(m)
    return p


def test_official_run_must_use_manifest_counts(tmp_path):
    p = _filled_manifest(tmp_path)
    with pytest.raises(RuntimeError, match="warmup/measured"):
        recorder.Run("m", "p", warmup=5, measured=3, official=True, manifest_path=p, results_dir=tmp_path)
    recorder.Run("m", "p", warmup=2, measured=3, official=True, manifest_path=p, results_dir=tmp_path)


@pytest.mark.parametrize("q", [0, 1, 50, 90, 99, 100])
def test_percentile_matches_numpy(q):
    xs = list(np.random.default_rng(q).exponential(size=101))
    assert recorder.percentile(xs, q) == pytest.approx(np.percentile(xs, q))


def test_energy_integral_constant_and_ramp():
    s = [(int(t * 1e9), 4.0) for t in np.arange(0, 2.01, 0.1)]
    assert power.energy_j(s, 0, int(2e9)) == pytest.approx(8.0)
    ramp = [(int(t * 1e9), 2.0 * t) for t in np.arange(0, 1.001, 0.01)]   # P = 2t W -> 1 J
    assert power.energy_j(ramp, 0, int(1e9)) == pytest.approx(1.0, rel=1e-3)
    assert power.energy_j([], 0, 1) is None


def _fake_hwmon(root: Path, name: str, **files):
    d = root / f"hwmon{len(list(root.glob('hwmon*')))}"
    d.mkdir(parents=True)
    (d / "name").write_text(name + "\n")
    for k, v in files.items():
        (d / k).write_text(f"{v}\n")
    return d


def test_hwmon_power_and_vi_fallback(tmp_path):
    _fake_hwmon(tmp_path, "ina260_test", power1_input=3_500_000)            # 3.5 W in uW
    _fake_hwmon(tmp_path, "vi_only", in1_input=12_000, curr1_input=500)     # 12 V * 0.5 A
    r, desc = power.make_reader("hwmon:ina260_test", hwmon_root=str(tmp_path))
    assert r() == pytest.approx(3.5) and "power1_input" in desc
    r, desc = power.make_reader("hwmon:vi_only", hwmon_root=str(tmp_path))
    assert r() == pytest.approx(6.0) and "curr1_input" in desc
    with pytest.raises(RuntimeError, match="not found"):
        power.make_reader("hwmon:nope", hwmon_root=str(tmp_path))


def test_full_run_writes_consistent_records(tmp_path):
    wfile = tmp_path / "watts"
    wfile.write_text("5.0\n")
    res = tmp_path / "results"
    rec = recorder.Run("toy", "a=cpu;b=cpu", warmup=2, measured=10, power_source=f"file:{wfile}",
                       power_period_s=0.002, idle_s=0.05, results_dir=res, notes="unit test")
    with rec:
        for _ in range(12):
            with rec.frame():
                with rec.stage("a"):
                    time.sleep(0.004)
                with rec.stage("b"):
                    time.sleep(0.002)
    s = rec.summary
    assert s["n_measured"] == 10 and s["e2e_ms"]["n"] == 10
    assert s["stages_ms"]["a"]["p50"] >= 4.0 and s["stages_ms"]["b"]["p50"] >= 2.0
    assert s["e2e_ms"]["mean"] >= s["stages_ms"]["a"]["mean"] + s["stages_ms"]["b"]["mean"]
    p = s["power"]
    assert p["idle_w"] == pytest.approx(5.0) and p["active_w"] == pytest.approx(5.0)
    # constant 5 W: energy per frame = 5 W * window / frames; dynamic ~ 0
    assert p["energy_per_frame_mj"] == pytest.approx(5.0 * s["window_s"] / 10 * 1e3, rel=1e-6)
    assert abs(p["dyn_energy_per_frame_mj"]) < 1e-6

    d = rec.run_dir
    assert {f.name for f in d.iterdir()} == {"env.json", "manifest.yaml", "latency.csv", "power.csv", "summary.json"}
    assert json.loads((d / "summary.json").read_text())["run_id"] == rec.run_id
    lat = list(csv.DictReader(open(d / "latency.csv")))
    assert len(lat) == 12 * 3 and sum(r["warmup"] == "1" for r in lat) == 6
    rows = list(csv.DictReader(open(res / "results.csv")))
    assert len(rows) == 1 and list(rows[0]) == recorder.RESULT_COLUMNS
    assert rows[0]["official"] == "0" and rows[0]["stage_p50_ms"].startswith("a=")


def test_too_many_frames_and_wrong_count(tmp_path):
    rec = recorder.Run("toy", "p", warmup=0, measured=1, results_dir=tmp_path)
    with pytest.raises(RuntimeError):
        with rec:
            pass                       # 0 measured frames recorded
    rec = recorder.Run("toy", "p", warmup=0, measured=1, results_dir=tmp_path)
    with rec.frame():
        pass
    with pytest.raises(RuntimeError, match="more frames"):
        with rec.frame():
            pass


def test_results_csv_column_guard(tmp_path):
    (tmp_path / "results.csv").write_text("old,header\n")
    rec = recorder.Run("toy", "p", warmup=0, measured=1, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="different column set"):
        with rec:
            with rec.frame():
                pass


@pytest.mark.skipif(not (ROOT / "hls" / "libbev_raster.so").exists(), reason="make -C hls lib")
@pytest.mark.parametrize("model", ["interfuser", "transfuser_2022"])
@pytest.mark.parametrize("pipeline", ["c_kernel", "c_kernel_i8"])
def test_bench_raster_c_kernel_matches_upstream(tmp_path, model, pipeline):
    from bench import bench_raster_cpu as b
    s = b.main(["--model", model, "--pipeline", pipeline, "--points", "5000", "--warmup", "1",
                "--measured", "3", "--results-dir", str(tmp_path)])
    assert s["n_measured"] == 3
