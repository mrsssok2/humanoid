"""Windows-side capture: webcam -> MediaPipe Holistic -> binary UDP landmark datagrams -> WSL / Docker.

Same approach as the prosthetic-hand project (MediaPipe on Windows because WSL2 cannot see the webcam,
Python 3.11 + mediapipe 0.10.14 classic `mp.solutions` API), but for the whole body:
33 Pose *world* landmarks + visibility, and both hands (21 landmarks each), in the HMN1 v1 protocol
(src/humanoid_teleop/humanoid_teleop/bridge/protocol.py, docs/bridge.md).

    python body_cam.py                          # webcam 0 -> udp 127.0.0.1:9871
    python body_cam.py --host 172.20.48.1       # explicit WSL / Docker address
    python body_cam.py --test-pattern           # no camera, no MediaPipe: synthetic waving body (network check)
    python body_cam.py --smooth                 # One Euro on landmarks (off by default: the retargeter smooths joints)

IMPORTANT, mirroring: inference runs on the UN-flipped camera image, so "left" means the subject's
anatomical left. Only the preview window is flipped (selfie view). Mirroring the robot is the
retargeter's `camera_mirror` flag, not this app's job. (The prosthetic-hand app flips before
inference; this one deliberately doesn't.)

Keys in the preview: q quit, s toggle smoothing.
"""
import argparse
import pathlib
import random
import socket
import sys
import time

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
for src in (_here.parent / "src", _here / "src"):
    if (src / "humanoid_teleop" / "humanoid_teleop" / "bridge").is_dir():
        # humanoid_teleop.retarget imports URDFModel from humanoid_common (copied along with the whole repo)
        sys.path[:0] = [str(src / "humanoid_teleop"), str(src / "humanoid_common")]
        break
from humanoid_teleop.bridge import protocol as P  # noqa: E402
from humanoid_teleop.retarget.one_euro import OneEuroFilter  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="receiver address (Docker publishes on localhost; see docs/bridge.md)")
    ap.add_argument("--port", type=int, default=9871)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--model-complexity", type=int, choices=(0, 1, 2), default=1,
                    help="Holistic pose model: 0 fastest, 2 most accurate")
    ap.add_argument("--no-hands", action="store_true", help="do not send hand landmarks")
    ap.add_argument("--swap-hands", action="store_true", help="swap left/right hand labels (if the first live check shows them swapped)")
    ap.add_argument("--smooth", action="store_true", help="One Euro filter on landmarks before sending")
    ap.add_argument("--min-cutoff", type=float, default=1.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--test-pattern", action="store_true", help="send a synthetic waving body (no camera / MediaPipe)")
    ap.add_argument("--fps", type=float, default=30.0, help="--test-pattern rate")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    return ap.parse_args()


class AckListener:
    """Receiver acks on the sending socket -> round-trip time and clock offset (NTP-style).
    A blocking reader thread timestamps each ack on arrival (polling once per frame would add up to
    one frame period to the RTT)."""

    def __init__(self, sock):
        import threading
        self.sock, self.rtt, self.offset = sock, None, None
        sock.settimeout(0.5)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(256)
            except socket.timeout:
                continue
            except OSError:  # e.g. Windows ICMP port-unreachable (WSAECONNRESET) when no receiver yet
                time.sleep(0.1)
                continue
            now = time.time()
            try:
                _, _, t_send, t_recv = P.decode_ack(data)
            except P.ProtocolError:
                continue
            rtt = now - t_send
            off = t_recv - (t_send + rtt / 2)          # receiver clock - sender clock
            self.rtt = rtt if self.rtt is None else 0.9 * self.rtt + 0.1 * rtt
            self.offset = off if self.offset is None else 0.9 * self.offset + 0.1 * off

    def poll(self):  # kept for call sites; the thread does the work
        return


def test_pattern_source():
    sys.path.insert(0, str(_here.parent / "src" / "humanoid_teleop" / "test"))
    import synthetic_poses as sp
    t0 = time.time()
    while True:
        t = time.time() - t0
        sway = 0.5 * np.sin(2 * np.pi * 0.7 * t)
        fore = (0.1, -np.sin(sway), np.cos(sway))
        pose = sp.make_pose(right=dict(upper=sp.unit((0.2, -1, -0.15)), fore=fore, hand=fore, palm=(1, 0, 0)),
                            head_yp=(0.3 * np.sin(t), 0.0))
        yield pose, np.ones(33), {"left": sp.make_hand("left", curl=0.5 + 0.5 * np.sin(t)), "right": sp.make_hand("right")}, True


def main():
    args = parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.host, args.port)
    acks = AckListener(sock)
    session = random.getrandbits(32)
    seq = 0
    smooth = args.smooth
    filters = {}

    def filt(key, a, t):
        if not smooth:
            return a
        if key not in filters:
            filters[key] = OneEuroFilter(args.min_cutoff, args.beta)
        return filters[key](a, t)

    if args.test_pattern:
        print(f"test pattern -> udp://{args.host}:{args.port} at {args.fps:.0f} fps (Ctrl+C to stop)")
        src = test_pattern_source()
        period = 1.0 / args.fps
        last_print = time.time()
        try:
            while True:
                t_cap = time.time()
                pose, vis, hands, hw = next(src)
                seq = (seq + 1) & 0xFFFFFFFF
                f = P.LandmarkFrame(session, seq, t_cap, time.time(), 0.0, pose, vis, hands, mirrored=False, hands_world=hw)
                sock.sendto(P.encode(f), dest)
                acks.poll()
                if time.time() - last_print > 2:
                    last_print = time.time()
                    rtt = (f"{acks.rtt * 1e3:.2f} ms, clock offset {acks.offset * 1e3:+.2f} ms" if acks.rtt is not None
                           else "no acks (receiver ack_every=0 or unreachable)")
                    print(f"sent {seq} frames, rtt {rtt}")
                if args.max_frames and seq >= args.max_frames:
                    break
                time.sleep(max(0.0, period - (time.time() - t_cap)))
        except KeyboardInterrupt:
            pass
        return

    import cv2
    import mediapipe as mp
    holistic = mp.solutions.holistic.Holistic(model_complexity=args.model_complexity, smooth_landmarks=True,
                                              refine_face_landmarks=False, enable_segmentation=False,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils
    if args.source:
        cap = cv2.VideoCapture(args.source)
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit("cannot open the camera/video (try --camera 1, close other apps using the webcam)")
    print(f"session {session:08x} -> udp://{args.host}:{args.port}  (q in the preview to quit)")
    fps, n, t_fps = 0.0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_cap = time.time()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        t0 = time.perf_counter()
        res = holistic.process(rgb)
        track_ms = (time.perf_counter() - t0) * 1e3

        pose = vis = None
        if res.pose_world_landmarks is not None:
            lm = res.pose_world_landmarks.landmark
            pose = filt("pose", np.array([[p.x, p.y, p.z] for p in lm]), t_cap)
            vis = np.array([p.visibility for p in lm])
        anchor = None             # image-space hips + torso length for walking (world landmarks are hip-centred)
        if res.pose_landmarks is not None:
            il = res.pose_landmarks.landmark
            anchor = P.image_anchor(np.array([[p.x, p.y] for p in il]), np.array([p.visibility for p in il]), w, h)
        hands = {"left": None, "right": None}
        if not args.no_hands:
            for side, hl in (("left", res.left_hand_landmarks), ("right", res.right_hand_landmarks)):
                if hl is not None:
                    a = np.array([[p.x * w, p.y * h, p.z * w] for p in hl.landmark])   # image space, pixels
                    hands[side] = filt(side, a, t_cap)
            if args.swap_hands:
                hands = {"left": hands["right"], "right": hands["left"]}
        seq = (seq + 1) & 0xFFFFFFFF
        # mirrored=False is TRUE here: inference ran on the un-flipped image (the receiver drops mirrored frames)
        f = P.LandmarkFrame(session, seq, t_cap, time.time(), track_ms, pose, vis, hands, mirrored=False,
                            hands_world=False, anchor=anchor)
        try:
            sock.sendto(P.encode(f), dest)
        except OSError as e:
            print(f"send failed: {e}")
        acks.poll()

        n += 1
        if time.time() - t_fps >= 0.5:
            fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
        if not args.no_window:
            draw.draw_landmarks(frame, res.pose_landmarks, mp.solutions.holistic.POSE_CONNECTIONS)
            draw.draw_landmarks(frame, res.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
            draw.draw_landmarks(frame, res.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
            view = cv2.flip(frame, 1)                                    # selfie view for display only
            rtt = f"rtt {acks.rtt * 1e3:.1f} ms" if acks.rtt is not None else "no acks"
            lines = [f"FPS {fps:4.1f}  holistic {track_ms:4.1f} ms  {rtt}",
                     f"pose {'yes' if pose is not None else 'NO'}  L hand {'yes' if hands['left'] is not None else '-'}"
                     f"  R hand {'yes' if hands['right'] is not None else '-'}  smooth {'on' if smooth else 'off'}"]
            for i, s in enumerate(lines):
                cv2.putText(view, s, (10, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Body cam (q quit, s smoothing)", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                smooth = not smooth
                filters.clear()
        if args.max_frames and seq >= args.max_frames:
            break
    cap.release()
    holistic.close()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
