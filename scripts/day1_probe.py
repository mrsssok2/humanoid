#!/usr/bin/env python3
"""Day-1 probes (run INSIDE the sim container with the stack launched). Each prints exactly one line
'PASS <what> ...' or 'FAIL <what> ...' and writes JSON details. Thresholds: docs/day1_thresholds.yaml.

    python3 scripts/day1_probe.py spawn  OUT.json
    python3 scripts/day1_probe.py clips  OUT.json
    python3 scripts/day1_probe.py stream OUT.json        # starts scripts/landmark_stream.py synth itself
    python3 scripts/day1_probe.py safety OUT.json
    python3 scripts/day1_probe.py stop   OUT.json
Written 2026-11-27, NOT run yet.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from humanoid_control.metrics import percentiles, tracking_error
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS

ROOT = Path(__file__).resolve().parents[1]
TH = yaml.safe_load((ROOT / "docs/day1_thresholds.yaml").read_text())
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
J = list(UPPER_BODY_JOINTS)


class Probe(Node):
    def __init__(self):
        super().__init__("day1_probe")
        self.js_t, self.js_q, self.js_v = [], [], []
        self.js_s = []              # /joint_states header stamps (the controller's clock: sim time in Gazebo)
        self.sim_now = None         # latest /clock (None without Gazebo)
        self.cmds_sim = []          # (t0_sim, [(t_sim, q)]): command times on the sim clock
        self.js_lock = threading.Lock()
        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.cmds, self.events, self.replies, self.stats, self.mode = [], [], [], [], None
        self.create_subscription(JointState, "/joint_states", self._js, 50)
        self.create_subscription(JointTrajectory, "/upper_body_trajectory_controller/joint_trajectory", self._cmd, 50)
        self.create_subscription(String, "/humanoid/safety/events", lambda m: self.events.append((self.now(), json.loads(m.data))), 50)
        self.create_subscription(String, "/humanoid/reply", lambda m: self.replies.append(json.loads(m.data)), 50)
        self.create_subscription(String, "/humanoid/safety/stream_stats", lambda m: self.stats.append(json.loads(m.data)), 10)
        self.create_subscription(String, "/humanoid/mode", lambda m: setattr(self, "mode", m.data), LATCHED)
        self.p_text = self.create_publisher(String, "/humanoid/text", 10)
        self.p_mode = self.create_publisher(String, "/humanoid/mode_request", 10)
        self.p_brain = self.create_publisher(JointTrajectory, "/humanoid/cmd/brain", 10)
        self.p_stop = self.create_publisher(Empty, "/humanoid/stop", 10)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _js(self, m):
        d = dict(zip(m.name, m.position))
        v = dict(zip(m.name, m.velocity)) if len(m.velocity) == len(m.name) else {}
        if all(n in d for n in J):
            with self.js_lock:
                self.js_s.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                self.js_t.append(self.now())
                self.js_q.append([d[n] for n in J])
                self.js_v.append([v.get(n, 0.0) for n in J])

    def js(self):
        """(t, q, v) arrays of one consistent length: the spin thread keeps appending while we compute."""
        with self.js_lock:
            k = len(self.js_t)
            return np.array(self.js_t[:k]), np.array(self.js_q[:k]), np.array(self.js_v[:k])

    def _cmd(self, m):
        idx = [m.joint_names.index(n) for n in J if n in m.joint_names]
        if len(idx) != len(J):
            return
        t0 = self.now()
        pts = [(t0 + p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, [p.positions[i] for i in idx]) for p in m.points]
        self.cmds.append((t0, pts))
        if self.sim_now is not None:     # JTC starts a stamp-0 trajectory at its current (sim) time
            ts = self.sim_now
            self.cmds_sim.append((t0, [(ts + (t - t0), q) for t, q in pts]))

    def _on_clock(self, m):
        self.sim_now = m.clock.sec + m.clock.nanosec * 1e-9

    def js_sim(self):
        with self.js_lock:
            k = min(len(self.js_s), len(self.js_t))
            return np.array(self.js_s[:k]), np.array(self.js_t[:k]), np.array(self.js_q[:k])

    def wait(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.02)
        return cond()

    def set_mode(self, mode, timeout=10.0):
        """Request a mode and wait for the latched confirmation. /humanoid/mode_request is volatile: a message
        published before discovery has matched the mode manager is dropped (day 1, 03_mock_hw), so wait for a
        subscriber and re-send every second until confirmed (a repeated request for the current mode is a no-op)."""
        self.wait(lambda: self.p_mode.get_subscription_count() > 0, timeout)
        # text / brain / stop requests are sent once (not idempotent): let discovery match them first
        # (on day 1 the first "wave" got no reply). Up to 5 s; some are unmatched on purpose (07: brain:=false).
        self.wait(lambda: all(p.get_subscription_count() > 0 for p in (self.p_text, self.p_brain, self.p_stop)), 5.0)
        end = time.time() + timeout
        while time.time() < end:
            self.p_mode.publish(String(data=mode))
            if self.wait(lambda: self.mode == mode, 1.0):
                return True
        return self.mode == mode


def spin(node):
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()


def out(ok, what, msg, path, data):
    Path(path).write_text(json.dumps(data, indent=1, default=float))
    print(f"{'PASS' if ok else 'FAIL'} {what} {msg}", flush=True)
    return 0 if ok else 1


def p_spawn(n, path):
    if not n.wait(lambda: len(n.js_t) > 10, 30):
        return out(False, "spawn", "no /joint_states with all 19 upper-body joints", path, {})
    time.sleep(TH["spawn_settle_s"])
    k0 = len(n.js_t)
    time.sleep(2.0)
    q = np.array(n.js_q[k0:])
    drift = float(np.abs(q).max()) if len(q) else float("nan")
    ok = drift <= TH["spawn_joint_drift_rad"]
    return out(ok, "spawn", f"19 joints, max |q| over 2 s = {drift:.4f} rad (<= {TH['spawn_joint_drift_rad']})", path,
               {"drift_rad": drift, "n": len(q)})


def _clip_error(n, t_from, t_to):
    cmd = [c for c in n.cmds if t_from <= c[0] <= t_to]
    if not cmd:
        return None
    pts = cmd[-1][1]
    tc = np.array([p[0] for p in pts])
    qc = np.array([p[1] for p in pts])
    t, q, _ = n.js()
    m = (t >= tc[0] - 0.2) & (t <= tc[-1] + 0.5)
    return tracking_error(tc, qc, t[m], q[m], max_lag_s=0.3)


def _clip_error_sim(n, t_from, t_to):
    """Same metric on the controller's clock (sim time): command start from /clock, state from header stamps.
    Diagnostic for now; also returns the real-time factor over the clip (d sim / d wall of /joint_states)."""
    cmd = [c for c in n.cmds_sim if t_from <= c[0] <= t_to]
    if not cmd:
        return None
    pts = cmd[-1][1]
    tc = np.array([p[0] for p in pts])
    qc = np.array([p[1] for p in pts])
    s, w, q = n.js_sim()
    m = (s >= tc[0] - 0.2) & (s <= tc[-1] + 0.5)
    err = tracking_error(tc, qc, s[m], q[m], max_lag_s=0.3)
    if m.sum() > 2:
        err["rtf"] = float((s[m][-1] - s[m][0]) / max(w[m][-1] - w[m][0], 1e-9))
    return err


def p_clips(n, path):
    if not n.set_mode("command"):
        return out(False, "clips", "mode manager did not confirm command mode", path, {})
    res, bad = {}, []
    for clip in ("wave", "clap", "bow", "point", "raise both arms", "dance"):
        k, t0 = len(n.replies), n.now()
        n.p_text.publish(String(data=clip))
        if not n.wait(lambda: len(n.replies) > k, 60):
            bad.append(f"{clip}: no reply")
            continue
        rep = n.replies[k]
        wall, sim = _clip_error(n, t0, n.now()), _clip_error_sim(n, t0, n.now())
        # judged on the clock the controller runs on: sim time in Gazebo (/clock seen), wall time on mock hardware.
        # A wall-clock reference against a sim-time execution read RTF < 1 as tracking error (day 1, 05: wave
        # rms 7.2 deg on the wall clock vs 0.018 deg on the sim clock in the same run). RTF is reported, and
        # judged separately by 09_rtf.
        err = sim if n.sim_now is not None else wall
        res[clip] = {"reply": rep, "tracking": err, "tracking_wall_clock": wall, "tracking_sim_clock": sim,
                     "clock": "sim" if n.sim_now is not None else "wall"}
        if rep.get("outcome") != "done":
            bad.append(f"{clip}: outcome {rep.get('outcome')} ({rep.get('reply')})")
        elif err is None:
            bad.append(f"{clip}: no controller trajectory seen")
        elif err["rms_deg"] > TH["clip_tracking_rms_deg"] or err["max_deg"] > TH["clip_tracking_max_deg"] \
                or err["lag_s"] > TH["clip_lag_max_s"]:
            bad.append(f"{clip}: rms {err['rms_deg']:.2f} max {err['max_deg']:.2f} deg lag {err['lag_s']:.3f} s")
    worst = max((r["tracking"]["rms_deg"] for r in res.values() if r["tracking"]), default=float("nan"))
    rtfs = [r["tracking"]["rtf"] for r in res.values() if r["tracking"] and "rtf" in r["tracking"]]
    clock = f"{next(iter(res.values()))['clock']} clock" if res else "no clips"
    rtf = f", RTF during clips {min(rtfs):.2f}-{max(rtfs):.2f}" if rtfs else ""
    return out(not bad, "clips", f"worst rms {worst:.2f} deg ({clock}{rtf}); " + ("; ".join(bad) if bad else "all 6 done"),
               path, res)


def p_stream(n, path):
    if not n.set_mode("camera"):
        return out(False, "stream", "mode manager did not confirm camera mode (camera_mode flag?)", path, {})
    k_stats = len(n.stats)
    k_cmd = len(n.cmds)
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/landmark_stream.py"), "synth", "--port", "9871",
                           "--seconds", str(TH["stream_seconds"]), "--fps", "30"], capture_output=True, text=True)
    time.sleep(3.0)
    st = n.stats[-1] if len(n.stats) > k_stats else {}
    cmds = n.cmds[k_cmd:]
    if not cmds:
        return out(False, "stream", f"no streaming commands reached the controller; stats={st}", path,
                   {"stats": st, "synth": proc.stdout})
    tc = np.array([c[1][-1][0] for c in cmds])
    qc = np.array([c[1][-1][1] for c in cmds])
    t, q, _ = n.js()
    m = t >= tc[0]
    err = tracking_error(tc, qc, t[m], q[m], max_lag_s=0.3)
    gate = st.get("gate", {})
    total = sum(gate.values()) or 1
    ok_frac = sum(gate.get(s, 0) for s in ("ok", "clamped", "rate_limited")) / total
    t2c = st.get("target_to_cmd_ms", {}).get("p95", float("nan"))
    lat = t2c + 15.0          # + synth's simulated capture->send delay (capture->bridge age is not observable here)
    ok = (lat <= TH["stream_latency_p95_ms"] and err["rms_deg"] <= TH["stream_tracking_rms_deg"]
          and ok_frac >= TH["stream_gate_ok_fraction"])
    return out(ok, "stream", f"latency p95 ~{lat:.0f} ms (target->cmd {t2c:.0f} ms + 15 ms capture), tracking rms "
               f"{err['rms_deg']:.2f} deg lag {err['lag_s']:.3f} s, gate ok {ok_frac:.0%}", path,
               {"stats": st, "tracking": err, "gate_ok_fraction": ok_frac, "synth": proc.stdout})


def _traj(task_id, keys):
    m = JointTrajectory()
    m.header.frame_id = f"task:{task_id}"
    m.joint_names = J
    for t, d in keys:
        p = JointTrajectoryPoint(positions=[d.get(n, 0.0) for n in J])
        p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        m.points.append(p)
    return m


def p_safety(n, path):
    if not n.set_mode("command"):
        return out(False, "safety", "no command mode", path, {})
    cases = {9001: ("self_collision", {"right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": 1.2,
                                       "right_elbow_joint": -1.0}),
             9002: ("joint_limit", {"neck_yaw_joint": 6.28})}
    res, bad = {}, []
    for tid, (rule, pose) in cases.items():
        k_cmd, t0 = len(n.cmds), n.now()
        n.p_brain.publish(_traj(tid, [(0.0, {}), (2.0, pose)]))
        got = n.wait(lambda: any(e[1].get("id") == tid for e in n.events), TH["safety_reject_s"])
        ev = next((e for e in n.events if e[1].get("id") == tid), None)
        sent = len(n.cmds) > k_cmd
        res[tid] = {"event": ev[1] if ev else None, "controller_msgs": len(n.cmds) - k_cmd}
        if not got or ev[1].get("status") != "rejected" or rule not in ev[1].get("reason", ""):
            bad.append(f"{rule}: event {ev[1] if ev else None}")
        if sent:
            bad.append(f"{rule}: a controller message was published")
    return out(not bad, "safety", "; ".join(bad) or "both unsafe trajectories rejected, nothing sent", path, res)


def p_stop(n, path):
    if not n.set_mode("command"):
        return out(False, "stop", "no command mode", path, {})
    n.p_text.publish(String(data="dance"))
    if not n.wait(lambda: any(e[1].get("status") == "accepted" for e in n.events[-3:]), 10):
        return out(False, "stop", "dance never accepted", path, {})
    time.sleep(1.5)
    t_stop = n.now()
    n.p_stop.publish(Empty())
    n.wait(lambda: n.now() > t_stop + 2.0, 5)
    t, _, v = n.js()
    v = np.abs(v)
    after = t > t_stop
    still = np.nonzero(after & (v.max(axis=1) < TH["stop_speed_rad_s"]))[0]
    settle = float(t[still[0]] - t_stop) if len(still) else float("inf")
    cancelled = any(e[1].get("status") == "cancelled" for e in n.events if e[0] >= t_stop)
    ok = settle <= TH["stop_settle_s"] and cancelled
    return out(ok, "stop", f"settled in {settle:.2f} s (<= {TH['stop_settle_s']}), cancelled event: {cancelled}", path,
               {"settle_s": settle, "cancelled": cancelled})


def main():
    what, path = sys.argv[1], sys.argv[2]
    rclpy.init()
    n = Probe()
    spin(n)
    time.sleep(1.0)
    rc = {"spawn": p_spawn, "clips": p_clips, "stream": p_stream, "safety": p_safety, "stop": p_stop}[what](n, path)
    rclpy.try_shutdown()
    sys.exit(rc)


if __name__ == "__main__":
    main()
