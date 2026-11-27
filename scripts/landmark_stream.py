#!/usr/bin/env python3
"""Host tool for the landmark bridge (no ROS, no camera).

  listen  --port 9871 [--seconds 10] [--ack-every 30]   print receiver stats (what the ROS node would see)
  synth   --port 9871 --fps 30 --seconds 10 [--drop 0.05 --reorder 0.03 --dup 0.01 --jitter-ms 5]
          send a synthetic waving body with deterministic network impairment
  record  --port 9871 --out clip.hlm --seconds 20        save raw datagrams with receive times
  replay  clip.hlm --port 9871 [--speed 1.0]             re-send with original timing (re-stamped clocks)

.hlm format: repeated [f64 t_recv][u32 length][datagram bytes], little-endian.
"""
import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/humanoid_common"), str(ROOT / "src/humanoid_teleop"), str(ROOT / "src/humanoid_teleop/test")]
from humanoid_teleop.bridge import protocol as P  # noqa: E402
from humanoid_teleop.bridge.receiver import UdpReceiver  # noqa: E402

_REC = struct.Struct("<dI")


def cmd_listen(a):
    rx = UdpReceiver("0.0.0.0" if a.any else "127.0.0.1", a.port, ack_every=a.ack_every)
    print(f"listening on udp/{rx.port}", flush=True)
    t_end = time.time() + a.seconds if a.seconds else float("inf")
    last = time.time()
    try:
        while time.time() < t_end:
            rx.poll(0.05)
            if time.time() - last >= 1.0:
                last = time.time()
                print(rx.tracker.stats.summary(), flush=True)
    except KeyboardInterrupt:
        pass
    st = rx.tracker.stats
    out = dict(received=st.received, accepted=st.accepted, dropped=st.dropped, late=st.late,
               duplicates=st.duplicates, malformed=st.malformed, sessions=st.sessions,
               latency_ms=st.latency_ms, age_ms=st.age_ms)
    print("FINAL " + json.dumps(out), flush=True)


def cmd_synth(a):
    import synthetic_poses as sp
    rng = np.random.default_rng(a.seed)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (a.host, a.port)
    session = int(rng.integers(0, 2**32))
    n = int(a.fps * a.seconds)
    held = []   # (release_time, bytes) for reordered / jittered packets
    sent = dropped = dup = reordered = 0
    t0 = time.time()
    for k in range(n):
        target = t0 + k / a.fps
        while time.time() < target:
            now = time.time()
            for item in [h for h in held if h[0] <= now]:
                tx.sendto(item[1], dest)
                held.remove(item)
            time.sleep(0.0005)
        t = time.time()
        sway = 0.5 * np.sin(2 * np.pi * 0.7 * (t - t0))
        fore = (0.1, -np.sin(sway), np.cos(sway))
        pose = sp.make_pose(right=dict(upper=sp.unit((0.2, -1, -0.15)), fore=fore, hand=fore, palm=(1, 0, 0)))
        pose = pose + rng.normal(scale=a.noise, size=pose.shape)
        f = P.LandmarkFrame(session, k + 1, t - a.capture_ms / 1e3, t, 12.0, pose, np.ones(33),
                            {"left": sp.make_hand("left"), "right": sp.make_hand("right")}, False, True)
        b = P.encode(f)
        r = rng.random()
        if r < a.drop:
            dropped += 1
            continue
        delay = abs(rng.normal(scale=a.jitter_ms / 1e3)) if a.jitter_ms else 0.0
        if r < a.drop + a.reorder:
            delay += 1.5 / a.fps          # arrives after the next frame
            reordered += 1
        if delay:
            held.append((t + delay, b))
        else:
            tx.sendto(b, dest)
        sent += 1
        if rng.random() < a.dup:
            tx.sendto(b, dest)
            dup += 1
    end = time.time() + 0.5
    while held and time.time() < end:
        for item in [h for h in held if h[0] <= time.time()]:
            tx.sendto(item[1], dest)
            held.remove(item)
        time.sleep(0.001)
    print("SENT " + json.dumps(dict(frames=n, sent=sent, impaired_drop=dropped, impaired_reorder=reordered,
                                    impaired_dup=dup)), flush=True)


def cmd_record(a):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("0.0.0.0", a.port))
    rx.settimeout(0.2)
    t_end = time.time() + a.seconds
    n = 0
    with open(a.out, "wb") as fh:
        while time.time() < t_end:
            try:
                d, _ = rx.recvfrom(4096)
            except socket.timeout:
                continue
            fh.write(_REC.pack(time.time(), len(d)) + d)
            n += 1
    print(f"recorded {n} datagrams -> {a.out}")


def cmd_replay(a):
    data = Path(a.file).read_bytes()
    recs, off = [], 0
    while off < len(data):
        t, ln = _REC.unpack_from(data, off)
        off += _REC.size
        recs.append((t, data[off:off + ln]))
        off += ln
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0_rec, t0 = recs[0][0], time.time()
    for t, d in recs:
        while time.time() < t0 + (t - t0_rec) / a.speed:
            time.sleep(0.0005)
        try:  # re-stamp clocks so latency numbers mean "now", keep capture->send gap
            f = P.decode(d)
            gap = f.t_send - f.t_capture
            f.t_send = time.time()
            f.t_capture = f.t_send - gap
            d = P.encode(f)
        except P.ProtocolError:
            pass
        tx.sendto(d, (a.host, a.port))
    print(f"replayed {len(recs)} datagrams")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("listen")
    s.add_argument("--port", type=int, default=9871)
    s.add_argument("--seconds", type=float, default=0)
    s.add_argument("--ack-every", type=int, default=30)
    s.add_argument("--any", action="store_true", help="bind 0.0.0.0 instead of 127.0.0.1")
    s = sub.add_parser("synth")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=9871)
    s.add_argument("--fps", type=float, default=30)
    s.add_argument("--seconds", type=float, default=10)
    s.add_argument("--drop", type=float, default=0.0)
    s.add_argument("--reorder", type=float, default=0.0)
    s.add_argument("--dup", type=float, default=0.0)
    s.add_argument("--jitter-ms", type=float, default=0.0)
    s.add_argument("--noise", type=float, default=0.005, help="landmark noise std [m]")
    s.add_argument("--capture-ms", type=float, default=15.0, help="simulated capture->send delay")
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("record")
    s.add_argument("--port", type=int, default=9871)
    s.add_argument("--out", required=True)
    s.add_argument("--seconds", type=float, default=20)
    s = sub.add_parser("replay")
    s.add_argument("file")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=9871)
    s.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    {"listen": cmd_listen, "synth": cmd_synth, "record": cmd_record, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
