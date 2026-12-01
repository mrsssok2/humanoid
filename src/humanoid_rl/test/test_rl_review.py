"""scripts/rl_review_sweep.py (2026-12-01, Vast.ai v4 sweep): one command unpacks the downloaded sweep tarball into its
OWN new folder (untrusted archive: no absolute / .. / link members), records + prints the hashes, and prints the pilot
probes, the DEV ranking (recomputed and compared with sweep.json), the winner's full-run numbers vs v3. Never reads a
held-out result."""
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/rl_review_sweep.py"


def _checks(falls, wz, drift):
    ok = lambda v, lim: v <= lim
    return {"nominal_falls_upper_body_moving": {"pass": falls == 0, "value": f"{falls}/196"},
            "vx_rms": {"pass": True, "value": 0.09}, "vy_rms": {"pass": True, "value": 0.09},
            "wz_rms": {"pass": ok(wz, 0.20), "value": wz}, "stand_drift": {"pass": ok(drift, 0.30), "value": drift},
            "upper_body_copy_tracking": {"pass": True, "value": 0.06},
            "policy_never_drives_upper_body": {"pass": True, "value": None}}


def _add(t, name, data):
    b = data.encode() if isinstance(data, str) else data
    ti = tarfile.TarInfo(name)
    ti.size = len(b)
    t.addfile(ti, io.BytesIO(b))


def _probe(step, falls, wz, drift):
    return json.dumps({"step": step, "ckpt": f"/root/runs/x/s000/{step:012d}", "falls": falls, "vx": 0.1, "vy": 0.09,
                       "wz": wz, "drift": drift, "ub": 0.05, "n_fail": int(falls > 0) + (wz > 0.2) + (drift > 0.3),
                       "probe_s": 30.0})


def _tarball(tmp_path, evil=None, heldout=False):
    r = "sweep_v4a_v4b_v4c"
    dev = {"v4a": (0, 0.25, 0.5), "v4b": (0, 0.19, 0.28), "v4c": (1, 0.18, 0.2)}
    p = tmp_path / f"{r}.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        state = {"variants": list(dev), "pilots": {}, "ranking": ["v4b", "v4c", "v4a"], "winner": "v4b"}
        for v, (f, wz, d) in dev.items():
            run = f"{r}/pilot_{v}"
            _add(t, f"{run}/probe.jsonl", "\n".join(_probe(s, f, wz + 0.01 * i, d) for i, s in
                                                    enumerate((0, 2500000, 5000000))) + "\n")
            _add(t, f"{run}/DONE", json.dumps({"variant": v, "early_stop": "worse x3" if v == "v4a" else None,
                                               "exported_from": f"/root/runs/{run}/s000/000005000000"}))
            _add(t, f"{run}/eval_dev/result.json", json.dumps({"checks": _checks(f, wz, d), "verdict": "FAIL"}))
            _add(t, f"{run}/repo_commit.txt", "2762d55\n")
            state["pilots"][v] = {"dev": None}
        full = f"{r}/full_v4b"
        _add(t, f"{full}/probe.jsonl", _probe(0, 0, 0.19, 0.28) + "\n" + _probe(120000000, 0, 0.15, 0.2) + "\n")
        _add(t, f"{full}/DONE", json.dumps({"variant": "v4b", "best_probe": {"step": 120000000}}))
        _add(t, f"{full}/eval_dev/result.json", json.dumps({"checks": _checks(0, 0.17, 0.25), "verdict": "DEV PASS"}))
        state["full"] = {"variant": "v4b"}
        _add(t, f"{r}/sweep.json", json.dumps(state))
        _add(t, f"{r}/repo_commit.txt", "2762d55\n")
        _add(t, f"{r}_speedtest/cost.txt", "PROJECTED cost: 0.93 USD\n")
        if heldout:
            _add(t, f"{full}/eval_heldout/result.json", json.dumps({"checks": _checks(0, 0.0123, 0.0456)}))
        if evil:
            _add(t, evil, "x")
    return p


def _run(tar, out):
    return subprocess.run([sys.executable, str(SCRIPT), str(tar), "--out", str(out)], capture_output=True, text=True)


def test_review_prints_pilots_winner_and_full_vs_v3(tmp_path):
    out = tmp_path / "review"
    r = _run(_tarball(tmp_path), out)
    assert r.returncode == 0, r.stdout + r.stderr
    s = r.stdout
    assert "sha256" in s and (out / "SHA256SUMS").exists() and (out / "TARBALL.sha256").exists()
    for v in ("pilot v4a", "pilot v4b", "pilot v4c"):
        assert v in s
    assert "2500000" in s and "early_stop" in s                          # probe rows + the early-stop reason
    assert "WINNER v4b" in s and "matches sweep.json" in s               # recomputed ranking == the box's
    assert "rank key" in s                                               # why: (failed checks, falls, ratio sum)
    assert "FULL v4b" in s and "v3" in s and "0.2368" in s               # v3 DEV wz from the local v3 result
    assert "held-out" in s and "NOT opened" in s


def test_review_refuses_an_existing_folder_and_unsafe_members(tmp_path):
    out = tmp_path / "review"
    out.mkdir()
    assert _run(_tarball(tmp_path), out).returncode != 0                 # always a NEW folder
    for evil in ("../escape.txt", "/abs.txt"):
        d = tmp_path / evil.strip("./").replace(".", "_")
        d.mkdir()
        r = _run(_tarball(d, evil=evil), d / "review")
        assert r.returncode != 0 and "unsafe" in (r.stdout + r.stderr)
        assert not (d / "review").exists() and not (tmp_path / "escape.txt").exists()


def test_review_never_reads_a_heldout_result(tmp_path):
    r = _run(_tarball(tmp_path, heldout=True), tmp_path / "review")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "eval_heldout present: NOT opened" in r.stdout
    assert "0.0123" not in r.stdout and "0.0456" not in r.stdout       # its numbers never printed
