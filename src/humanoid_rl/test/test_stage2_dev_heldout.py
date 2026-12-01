"""Stage-2 DEV + held-out tests (committed 2026-12-01 BEFORE the code they judge; plan section 22). Host venv (numpy + yaml).
Never edit these to make a run pass; a wrong test is fixed in its own commit with the reason.

Spec (numbers and names pinned here):
  DEV set  src/humanoid_rl/eval/dev_stage2.yaml: per category, every 10th clip of the SORTED motion-set train list
           (index 0, 10, 20, ...); never held-out; removed from training in EVERY category; scored only under the
           category that selected it. Same `stage2` thresholds as held-out (no separate DEV numbers).
  humanoid_rl.stage2.reference
    * load_dev_set() -> the DEV yaml dict.
    * split_ids(motion_set, which, dev_set=None): which in train / dev / heldout. 'dev' needs dev_set (ValueError);
      'train' WITH dev_set excludes every DEV id; without dev_set it is unchanged (old callers).
    * categories_of_dev(dev_set, clip_id) -> the categories that selected the clip.
    * MotionBank gains `split` ("train" / "dev" / "heldout"); a saved bank keeps it; a bank file without it loads as
      "unknown".
    * ramp_s_for(q0, default, cap_rad_s, margin=0.9) = max(RAMP_S, max_j |q0 - default| / (margin * cap_j)): the
      ramp-in from the standing pose never exceeds margin x the joint speed cap (the open 1.9 % over-speed TODO).
  scripts/build_motion_bank.py: clip_ids(split, motion_set=None, dev_set=None) -> the IDs a bank of that split holds
      (train = motion-set train minus DEV); `--split` choices train / dev / heldout.
  scripts/rl_eval_stage2.py
    * parse_args(argv): --set dev|heldout, default dev (held-out only when asked, after the user reviewed DEV).
    * check_split(bank_split, which): SystemExit unless they are equal (an unknown-split bank is refused).
    * judge(per, stand, cats_of, th, which, partial) -> (checks {name: (pass, value)}, verdict). per: records with
      segment, seed, completed, joint_rms, mpjpe, drift_per_10s, out_of_limit_frames, over_speed_frames, frames.
      stand: {"falls", "drift_m"}. Completion per category = fraction of (segment x seed) cases completed; joint rms /
      MPJPE / drift = mean over COMPLETED cases. Verdict: "FAIL" if any check fails, else "PARTIAL-PASS (subset)" if
      partial, else "PASS (nominal part)"; on the DEV set every verdict starts with "DEV ".
  scripts/rl_train_stage2.py
    * --base-variant (required, a stage-1 variant): the stage-2 env is built on that variant's stage-1 settings.
    * check_base_variant(run_dir, variant): SystemExit unless run_dir/DONE says that variant.
    * warm_start_checkpoint(run_dir): DONE's exported_from (the checkpoint the stage-1 DEV eval judged) if set, else the
      newest checkpoint.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MSET = yaml.safe_load(open(ROOT / "src/humanoid_rl/eval/stage2_motion_set.yaml"))
DEV_F = ROOT / "src/humanoid_rl/eval/dev_stage2.yaml"
TH = yaml.safe_load(open(ROOT / "docs/rl_phase2_thresholds.yaml"))["stage2"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _dev_ids(dev):
    return {i for v in dev["categories"].values() for i in v["dev"]}


# ---------------------------------------------------------------- the DEV set (data)
def test_dev_set_follows_the_rule_and_never_touches_heldout():
    dev = yaml.safe_load(open(DEV_F))
    assert set(dev["categories"]) == set(MSET["categories"])
    heldout = {i for v in MSET["categories"].values() for i in v["heldout"]}
    for c, v in MSET["categories"].items():
        d = dev["categories"][c]
        assert d["dev"] == sorted(v["train"])[::10] and len(d["dev"]) >= 1
        assert d["level"] == v["level"]
        assert not set(d["dev"]) & heldout
    assert dev["_dev_total"] == len(_dev_ids(dev))


# ---------------------------------------------------------------- splits
def test_train_split_excludes_every_dev_clip():
    from humanoid_rl.stage2 import reference as r
    dev = r.load_dev_set()
    D = _dev_ids(dev)
    full = set(r.split_ids(MSET, "train"))                                  # old call: unchanged
    tr = set(r.split_ids(MSET, "train", dev_set=dev))
    assert tr == full - D and not tr & D
    assert set(r.split_ids(MSET, "dev", dev_set=dev)) == D
    assert not set(r.split_ids(MSET, "heldout", dev_set=dev)) & (tr | D)
    with pytest.raises(ValueError):
        r.split_ids(MSET, "dev")
    c = dev["categories"]["walk"]["dev"][0]
    assert r.categories_of_dev(dev, c) == [k for k, v in dev["categories"].items() if c in v["dev"]]
    bmb = _load("build_motion_bank")
    assert set(bmb.clip_ids("train")) == tr and set(bmb.clip_ids("dev")) == D
    assert set(bmb.clip_ids("heldout")) == set(r.split_ids(MSET, "heldout"))


def _bank(split=None, K=2, T=5):
    from humanoid_rl.stage2.reference import MotionBank
    kw = dict(joints=np.zeros((K, T, 29), np.float32), root_vel=np.zeros((K, T, 3), np.float32),
              height=np.zeros((K, T), np.float32), yaw_rate=np.zeros((K, T), np.float32),
              keypoints=np.zeros((K, T, 8, 3), np.float32), length=np.full(K, T, np.int32),
              level=np.ones(K, np.int32), category=np.zeros(K, np.int32), ids=np.array(["a", "b"]), dt=0.02)
    if split is not None:
        kw["split"] = split
    return MotionBank(**kw)


def test_bank_carries_its_split(tmp_path):
    from humanoid_rl.stage2.reference import MotionBank
    _bank("dev").save(tmp_path / "d.npz")
    assert MotionBank.load(tmp_path / "d.npz").split == "dev"
    old = {k: v for k, v in np.load(tmp_path / "d.npz").items() if k != "split"}    # a bank built before the field
    np.savez(tmp_path / "old.npz", **old)
    assert MotionBank.load(tmp_path / "old.npz").split == "unknown"


def test_ramp_in_respects_the_speed_caps():
    from humanoid_rl.stage2.reference import RAMP_S, ramp_s_for
    default = np.zeros(3)
    cap = np.array([5.0, 6.0, 2.0])
    assert ramp_s_for(np.array([0.1, 0.1, 0.1]), default, cap) == pytest.approx(RAMP_S)     # small offset: 0.5 s
    q0 = np.array([0.5, -1.2, 0.9])
    rs = ramp_s_for(q0, default, cap)
    assert rs == pytest.approx(max(RAMP_S, float(np.max(np.abs(q0) / (0.9 * cap)))))
    assert np.all(np.abs(q0 - default) / rs <= 0.9 * cap + 1e-9)


# ---------------------------------------------------------------- evaluator: DEV by default, split guard, judging
def test_eval_defaults_to_dev_and_guards_the_split():
    ev = _load("rl_eval_stage2")
    assert ev.parse_args(["out", "--policy", "p.json", "--bank", "b.npz"]).set == "dev"
    assert ev.parse_args(["out", "--policy", "p.json", "--bank", "b.npz", "--set", "heldout"]).set == "heldout"
    ev.check_split("dev", "dev")
    ev.check_split("heldout", "heldout")
    for b, w in (("heldout", "dev"), ("dev", "heldout"), ("train", "dev"), ("unknown", "dev"), ("unknown", "heldout")):
        with pytest.raises(SystemExit):
            ev.check_split(b, w)


def _rec(seg, seed=0, completed=True, jr=0.1, mp=0.05, dr=0.1, lim=0, spd=0):
    return dict(segment=seg, seed=seed, completed=completed, joint_rms=jr if completed else None,
                mpjpe=mp if completed else None, drift_per_10s=dr if completed else None,
                out_of_limit_frames=lim, over_speed_frames=spd, frames=100)


CATS = list(TH["completion_min"])


def _good():
    return [_rec(f"{c}_{k}", s) for c in CATS for k in range(4) for s in range(5)]       # 20 cases per category


def _cats_of(seg):
    return [seg.rsplit("_", 1)[0]]


def _judge(per, which="heldout", partial=False, stand=None):
    ev = _load("rl_eval_stage2")
    return ev.judge(per, stand or {"falls": 0, "drift_m": 0.1}, _cats_of, TH, which, partial)


def test_judge_pass_partial_and_dev_labels():
    checks, v = _judge(_good())
    assert all(p for p, _ in checks.values()) and v == "PASS (nominal part)"
    assert _judge(_good(), partial=True)[1] == "PARTIAL-PASS (subset)"
    assert _judge(_good(), which="dev")[1] == "DEV PASS (nominal part)"
    assert _judge(_good(), which="dev", partial=True)[1] == "DEV PARTIAL-PASS (subset)"


def test_judge_completion_uses_the_preregistered_minimum():
    per = _good()
    walk = [r for r in per if r["segment"].startswith("walk_")]
    walk[0].update(_rec(walk[0]["segment"], walk[0]["seed"], completed=False))           # 19/20 = 0.95 -> pass
    checks, v = _judge(per)
    assert checks["completion_walk"][0] and checks["completion_walk"][1] == pytest.approx(0.95)
    walk[1].update(_rec(walk[1]["segment"], walk[1]["seed"], completed=False))           # 18/20 = 0.90 -> FAIL
    checks, v = _judge(per)
    assert not checks["completion_walk"][0] and v == "FAIL"
    assert _judge(per, which="dev")[1] == "DEV FAIL"
    hops = [r for r in _good() if not r["segment"].startswith("small_hops_")]          # a category not evaluated
    assert not _judge(hops)[0]["completion_small_hops"][0]


@pytest.mark.parametrize("change, check, where", [
    (dict(jr=0.31), "joint_rms_per_category", "dance_"),  # one category above 0.30
    (dict(mp=0.11), "keypoint_mpjpe", ""),                 # MEAN over all completed cases (thresholds yaml) -> all
    (dict(dr=0.31), "root_drift_per_10s", ""),             # MEAN over all completed cases -> all
    (dict(lim=1), "targets_in_limits", "dance_"),          # any frame anywhere
    (dict(spd=1), "speed_caps", "dance_"),                 # any over-speed frame (max fraction 0.0)
])
def test_judge_each_limit_fails(change, check, where):
    per = _good()
    for r in per:
        if r["segment"].startswith(where):
            r.update(_rec(r["segment"], r["seed"], **change))
    checks, v = _judge(per)
    assert not checks[check][0] and v == "FAIL"


def test_judge_mean_joint_rms_and_stand():
    per = [dict(r, joint_rms=0.21) for r in _good()]
    assert not _judge(per)[0]["joint_rms"][0]                                            # mean 0.21 > 0.20
    assert not _judge(_good(), stand={"falls": 1, "drift_m": 0.0})[0]["stand_20s"][0]
    assert not _judge(_good(), stand={"falls": 0, "drift_m": 0.31})[0]["stand_20s"][0]
    per = _good()
    per[0].update(_rec(per[0]["segment"], per[0]["seed"], completed=False, jr=9.0))     # failed cases not averaged
    assert _judge(per)[0]["joint_rms"][1] == pytest.approx(0.1)


# ---------------------------------------------------------------- trainer: base variant + warm-start checkpoint
def test_trainer_base_variant_and_warm_start_checkpoint(tmp_path):
    tr = _load("rl_train_stage2")
    run = tmp_path / "full_v4a"
    run.mkdir()
    (run / "DONE").write_text(json.dumps({"variant": "v4a", "exported_from": str(run / "s000/000006389760")}))
    tr.check_base_variant(run, "v4a")
    with pytest.raises(SystemExit):
        tr.check_base_variant(run, "v3")
    with pytest.raises(SystemExit):
        tr.check_base_variant(tmp_path, "v4a")                                           # no DONE
    assert tr.warm_start_checkpoint(run) == str(run / "s000/000006389760")
    src = (ROOT / "scripts/rl_train_stage2.py").read_text()
    assert '"--base-variant"' in src and "check_base_variant(" in src


# ---------------------------------------------------------------- evaluator horizon + stand reference (2026-12-01)
def test_eval_horizon_covers_the_ramp_hold():
    """Bug found on the first Vast step-0 DEV run: the ramp-in HOLDS frame 0 (>= 0.5 s), but the evaluator scanned only
    T + 5 steps, so a full-length (T-frame) segment could never finish -> completion only for short tail segments.
    Spec: scan_length(T, ramp_s_max, dt) >= T + ceil(ramp_s_max / dt) + 5."""
    ev = _load("rl_eval_stage2")
    assert ev.scan_length(500, 0.5, 0.02) >= 500 + 25 + 5
    assert ev.scan_length(500, 1.31, 0.02) >= 500 + 66 + 5
    assert "scan_length(" in (ROOT / "scripts/rl_eval_stage2.py").read_text()


def test_eval_stand_reference_is_the_standing_pose():
    """Bug found on the same run: the 20 s stand reference had key bodies at 0 (the pelvis) instead of the standing
    pose's, so every stand episode 'strayed' (> 0.60 m) as soon as the ramp-in ended - counted as falls.
    Spec: stand_bank(default_pose (29), kp_default (8, 3), T, dt): joints == default_pose and keypoints == kp_default
    on every frame; zero root velocity / height / yaw rate; one segment of length T."""
    ev = _load("rl_eval_stage2")
    dflt = np.linspace(-0.3, 0.3, 29)
    kpd = np.arange(24, dtype=float).reshape(8, 3) / 10
    b = ev.stand_bank(dflt, kpd, 50, 0.02)
    assert b.joints.shape == (1, 50, 29) and np.allclose(b.joints[0], dflt)
    assert b.keypoints.shape == (1, 50, 8, 3) and np.allclose(b.keypoints[0], kpd)
    assert not b.root_vel.any() and not b.height.any() and not b.yaw_rate.any() and int(b.length[0]) == 50
    assert "stand_bank(" in (ROOT / "scripts/rl_eval_stage2.py").read_text()
