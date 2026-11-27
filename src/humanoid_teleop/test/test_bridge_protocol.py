"""Held-out tests for the Windows -> WSL landmark bridge (committed before the implementation).

Spec (docs/bridge.md):
  * one UDP datagram per camera frame, binary, little-endian, <= 1472 bytes (no IP fragmentation on a
    1500-MTU WSL2 vEthernet);
  * header: magic b"HMN1", version, flags, session id (random per sender start), seq (uint32, wraps),
    capture time, send time, tracker ms; body: 33 pose world landmarks + visibility, 2 x 21 hand landmarks;
  * receiver is latest-wins: frames older than the newest accepted one are counted (late / duplicate)
    and discarded; gaps are counted as dropped, and a late arrival un-counts its drop;
  * a new session id resets sequence tracking (sender restarted).
"""
from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest

import synthetic_poses as sp
from humanoid_teleop.bridge import protocol as P
from humanoid_teleop.bridge.receiver import StreamTracker, UdpReceiver


def make_frame(seq=1, session=7, hands=("left", "right"), pose=True, t=None):
    rng = np.random.default_rng(seq)
    t = time.time() if t is None else t
    return P.LandmarkFrame(
        session=session, seq=seq, t_capture=t - 0.012, t_send=t, track_ms=11.5,
        pose_world=sp.make_pose() if pose else None,
        pose_visibility=rng.random(33) if pose else None,
        hands={s: (sp.make_hand(s) if s in hands else None) for s in ("left", "right")},
        mirrored=False,
    )


# ---------------------------------------------------------------- codec
def test_roundtrip_float32_precision():
    f = make_frame()
    g = P.decode(P.encode(f))
    assert (g.session, g.seq, g.mirrored) == (f.session, f.seq, f.mirrored)
    assert g.t_capture == f.t_capture and g.t_send == f.t_send          # float64 timestamps, exact
    assert g.track_ms == pytest.approx(f.track_ms, abs=1e-4)
    np.testing.assert_allclose(g.pose_world, f.pose_world, atol=1e-6)
    np.testing.assert_allclose(g.pose_visibility, f.pose_visibility, atol=1e-6)
    for s in ("left", "right"):
        np.testing.assert_allclose(g.hands[s], f.hands[s], atol=1e-6)


def test_datagram_fits_mtu():
    assert len(P.encode(make_frame())) <= P.MAX_DATAGRAM <= 1472


@pytest.mark.parametrize("kw", [dict(hands=()), dict(hands=("right",)), dict(pose=False, hands=("left",))])
def test_missing_parts_roundtrip_as_none(kw):
    f = make_frame(**kw)
    g = P.decode(P.encode(f))
    assert (g.pose_world is None) == (f.pose_world is None)
    for s in ("left", "right"):
        assert (g.hands[s] is None) == (f.hands[s] is None)


@pytest.mark.parametrize("mutate", [
    lambda b: b"XXXX" + b[4:],                 # bad magic
    lambda b: b[:-10],                         # truncated
    lambda b: b + b"\0" * 8,                   # trailing junk
    lambda b: b[:4] + bytes([99]) + b[5:],     # unknown version
    lambda b: b"",
])
def test_malformed_rejected(mutate):
    with pytest.raises(P.ProtocolError):
        P.decode(mutate(P.encode(make_frame())))


def test_non_finite_present_landmarks_rejected():
    f = make_frame()
    f.pose_world[3, 1] = np.nan
    with pytest.raises((P.ProtocolError, ValueError)):
        P.decode(P.encode(f))


def test_ack_roundtrip():
    b = P.encode_ack(session=7, seq=42, t_send=123.25, t_recv=123.5)
    assert P.decode_ack(b) == (7, 42, 123.25, 123.5)


# ---------------------------------------------------------------- stream tracking (pure logic)
def feed(tracker, seqs, session=7):
    return [tracker.accept(make_frame(seq=s, session=session, t=100.0 + i), t_recv=100.001 + i) for i, s in enumerate(seqs)]


def test_in_order_stream():
    tr = StreamTracker()
    assert all(feed(tr, range(1, 101)))
    st = tr.stats
    assert (st.received, st.accepted, st.dropped, st.late, st.duplicates) == (100, 100, 0, 0, 0)


def test_gap_late_and_duplicate_accounting():
    tr = StreamTracker()
    out = feed(tr, [1, 2, 4, 3, 5, 5, 8, 6])
    assert out == [True, True, True, False, True, False, True, False]
    st = tr.stats
    assert st.accepted == 5 and st.late == 2 and st.duplicates == 1
    assert st.dropped == 1          # only 7 never arrived (3 and 6 arrived late)


def test_seq_wraparound():
    tr = StreamTracker()
    out = feed(tr, [2**32 - 2, 2**32 - 1, 0, 1])
    assert all(out) and tr.stats.dropped == 0


def test_new_session_resets():
    tr = StreamTracker()
    feed(tr, [500, 501], session=1)
    assert feed(tr, [1, 2], session=2) == [True, True]
    assert tr.stats.sessions == 2 and tr.stats.late == 0


def test_stale_watchdog():
    tr = StreamTracker(stale_timeout=0.5)
    assert tr.is_stale(now=0.0)                 # nothing received yet
    tr.accept(make_frame(seq=1, t=10.0), t_recv=10.0)
    assert not tr.is_stale(now=10.4)
    assert tr.is_stale(now=10.6)


def test_latency_stats_from_timestamps():
    tr = StreamTracker()
    for i in range(50):
        tr.accept(make_frame(seq=i + 1, t=100.0 + i), t_recv=100.0 + i + 0.004)
    lat = tr.stats.latency_ms
    assert lat["p50"] == pytest.approx(4.0, abs=0.01) and lat["p99"] == pytest.approx(4.0, abs=0.01)


# ---------------------------------------------------------------- real UDP on the host, impaired stream
def test_udp_impaired_stream_matches_ground_truth():
    """Send a synthetic stream over loopback with deterministic drop / duplicate / reorder impairment.
    The receiver's counters must equal the ground truth computed from the send order."""
    rng = np.random.default_rng(5)
    n = 400
    order = []
    held = None
    for s in range(1, n + 1):
        r = rng.random()
        if r < 0.05:
            continue                                  # drop
        if r < 0.08 and held is None:
            held = s                                  # reorder: send after the next frame
            continue
        order.append(s)
        if r > 0.99:
            order.append(s)                           # duplicate
        if held is not None:
            order.append(held)
            held = None
    # ground truth (latest-wins)
    best, seen, acc, late, dup = 0, set(), 0, 0, 0
    for s in order:
        if s in seen:
            dup += 1
        elif s < best:
            late += 1
        else:
            acc += 1
            best = s
        seen.add(s)
    dropped = (max(order) - min(order) + 1) - len(seen)

    rx = UdpReceiver(host="127.0.0.1", port=0, stale_timeout=0.5)
    port = rx.port
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send():
        for s in order:
            tx.sendto(P.encode(make_frame(seq=s)), ("127.0.0.1", port))
            time.sleep(0.0005)
        tx.sendto(b"garbage", ("127.0.0.1", port))

    th = threading.Thread(target=send)
    th.start()
    deadline = time.time() + 10
    while time.time() < deadline and rx.tracker.stats.received + rx.tracker.stats.malformed < len(order) + 1:
        rx.poll(timeout=0.05)
    th.join()
    st = rx.tracker.stats
    rx.close()
    print(f"udp loopback: {st.received} rx, latency p50 {st.latency_ms['p50']:.2f} ms p99 {st.latency_ms['p99']:.2f} ms")
    assert (st.accepted, st.late, st.duplicates, st.dropped, st.malformed) == (acc, late, dup, dropped, 1)
    assert st.latency_ms["p99"] < 20.0


def test_udp_poll_returns_latest_only():
    """If several frames queue up between polls, poll() returns the newest one (no backlog lag)."""
    rx = UdpReceiver(host="127.0.0.1", port=0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for s in range(1, 11):
        tx.sendto(P.encode(make_frame(seq=s)), ("127.0.0.1", rx.port))
    time.sleep(0.05)
    got = rx.poll(timeout=0.2)
    rx.close()
    assert got is not None and got[0].seq == 10


def test_late_frame_older_than_first_extends_range():
    """First frame seen is 5, then 3 arrives: range becomes 3..5, so 4 is dropped (never negative)."""
    tr = StreamTracker()
    assert feed(tr, [5, 3]) == [True, False]
    assert tr.stats.dropped == 1 and tr.stats.late == 1
