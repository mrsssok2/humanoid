"""Web dashboard (flag web_ui, default off; tests committed 2026-12-05 BEFORE the code).
Spec (pure Python cores, rclpy only in humanoid_brain/web_node.py):
  humanoid_brain.web.state.DashboardState: thread-safe; on_mode(str), on_event(json str), on_reply(str),
    on_joints(names, positions), on_command(text, source) -> snapshot() dict with keys
    mode, stopped, last_command, last_reply, safety {last_status, last_reason, counts}, joints, limit_margin_min_rad,
    joints_near_limit (within 0.05 rad of a limit; limits passed in), voice (bool). A safety event with status
    "stopped" sets stopped=True; a later "accepted"/"done" event or a non-idle mode clears it.
  humanoid_brain.web.stick.stick_figure(model, q: dict) -> list of polylines [[(y, z), ...], ...] (front view, metres,
    robot frame): torso, head, both arms (to the wrists), both legs (to the ankles); finite; changes when an arm joint moves.
  humanoid_brain.web.server: make_server(app, host="127.0.0.1", port=0) -> ThreadingHTTPServer; App(token, stop, say,
    state, library, stick):
      every request needs ?t=<token> (constant-time compare) else 403; unknown path 404;
      GET /           -> the page (contains a STOP button, id="stop");
      GET /api/state  -> state() JSON;  GET /api/library -> library() JSON;  GET /api/stick -> stick() JSON;
      POST /api/stop  -> calls stop() FIRST and never say() (stop goes straight to /humanoid/stop, never the LLM);
      POST /api/say {"text"} -> say(text) (the brain's /humanoid/text: same command path, guard stops "stop" first);
        empty / > 300 chars -> 400.
  humanoid_brain.web.library_list(path) -> [{name, duration, n_frames, source}] read-only; missing file -> [].
  config/features.yaml: web_ui false, web_ui_browser_speech false; web_node refuses to run with web_ui off;
  default host 127.0.0.1; scripts/web_ui.sh exists, takes the GPU lock only when it starts Gazebo (GAZEBO=1)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture()
def server():
    from humanoid_brain.web.server import App, make_server
    calls = []
    app = App(token="tok123", stop=lambda: calls.append("stop"), say=lambda t: calls.append(("say", t)),
              state=lambda: {"mode": "idle"}, library=lambda: [{"name": "kick"}], stick=lambda: [[[0, 0], [0, 1]]])
    srv = make_server(app, port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", calls
    srv.shutdown()


def req(url, data=None):
    r = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                               method="GET" if data is None else "POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=5) as f:
            return f.status, f.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_token_required(server):
    base, calls = server
    assert req(base + "/api/state")[0] == 403
    assert req(base + "/api/state?t=wrong")[0] == 403
    assert req(base + "/api/stop?t=wrong", {})[0] == 403 and calls == []
    st, body = req(base + "/api/state?t=tok123")
    assert st == 200 and json.loads(body) == {"mode": "idle"}
    assert req(base + "/nope?t=tok123")[0] == 404


def test_page_has_stop(server):
    base, _ = server
    st, body = req(base + "/?t=tok123")
    assert st == 200 and b'id="stop"' in body


def test_stop_goes_straight_to_stop_never_say(server):
    base, calls = server
    assert req(base + "/api/stop?t=tok123", {})[0] == 200
    assert calls == ["stop"]


def test_say_and_validation(server):
    base, calls = server
    assert req(base + "/api/say?t=tok123", {"text": "wave"})[0] == 200
    assert calls == [("say", "wave")]
    assert req(base + "/api/say?t=tok123", {"text": ""})[0] == 400
    assert req(base + "/api/say?t=tok123", {"text": "x" * 301})[0] == 400
    assert json.loads(req(base + "/api/library?t=tok123")[1]) == [{"name": "kick"}]
    assert json.loads(req(base + "/api/stick?t=tok123")[1]) == [[[0, 0], [0, 1]]]


def test_state_snapshot():
    from humanoid_brain.web.state import DashboardState
    s = DashboardState(limits={"a": (-1.0, 1.0), "b": (0.0, 2.0)})
    s.on_mode("command")
    s.on_command("wave", "chat")
    s.on_reply("Done: wave.")
    s.on_joints(["a", "b"], [0.98, 1.0])
    s.on_event(json.dumps({"id": "t1", "status": "rejected", "reason": "self_collision"}))
    snap = s.snapshot()
    assert snap["mode"] == "command" and snap["last_command"]["text"] == "wave" and snap["last_reply"] == "Done: wave."
    assert snap["safety"]["last_status"] == "rejected" and snap["safety"]["counts"]["rejected"] == 1
    assert snap["joints_near_limit"] == ["a"] and snap["limit_margin_min_rad"] == pytest.approx(0.02)
    assert snap["stopped"] is False and snap["voice"] is False
    s.on_event(json.dumps({"id": "t2", "status": "stopped", "reason": ""}))
    assert s.snapshot()["stopped"] is True
    s.on_event(json.dumps({"id": "t3", "status": "accepted", "reason": ""}))
    assert s.snapshot()["stopped"] is False


def test_stick_figure_moves_with_arm():
    from humanoid_brain.web.stick import stick_figure
    from humanoid_common.kinematics import URDFModel
    from humanoid_common.paths import G1PL_URDF
    import numpy as np
    m = URDFModel(G1PL_URDF)
    a = stick_figure(m, {})
    b = stick_figure(m, {"left_shoulder_roll_joint": 1.2})
    assert len(a) >= 6 and all(np.isfinite(np.asarray(p, float)).all() for p in a)
    assert any(not np.allclose(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def test_library_list(tmp_path):
    import numpy as np
    from humanoid_brain.motion.library import MotionLibrary
    from humanoid_brain.web import library_list
    from humanoid_common.clip import Clip
    assert library_list(tmp_path / "missing.db") == []
    lib = MotionLibrary(tmp_path / "m.db")
    lib.save("kick", Clip(["left_elbow_joint"], np.linspace(0, 1, 5), np.zeros((5, 1))))
    rows = library_list(tmp_path / "m.db")
    assert [r["name"] for r in rows] == ["kick"] and set(rows[0]) >= {"name", "duration", "n_frames", "source"}


def test_flags_node_and_script():
    import yaml
    f = yaml.safe_load((ROOT / "config/features.yaml").read_text())
    assert f["web_ui"] is False and f["web_ui_browser_speech"] is False
    node = (ROOT / "src/humanoid_brain/humanoid_brain/web_node.py").read_text()
    assert "web_ui" in node and '"127.0.0.1"' in node and "/humanoid/stop" in node
    sh = (ROOT / "scripts/web_ui.sh").read_text()
    assert "gpu_lock_acquire" in sh and "GAZEBO" in sh


def test_live_formats_from_the_real_stack():
    """Added 2026-12-05 after the live check (BEFORE the fix): the safety node reports a stop as status "cancelled" with
    reason "stopped", and the brain publishes its reply as JSON {"text", "reply", ...}."""
    from humanoid_brain.web.state import DashboardState
    s = DashboardState()
    s.on_event(json.dumps({"id": "t1", "status": "cancelled", "reason": "stopped"}))
    assert s.snapshot()["stopped"] is True
    s.on_reply(json.dumps({"text": "wave", "reply": "I started waving but had to stop: stopped.", "claims": []}))
    assert s.snapshot()["last_reply"] == "I started waving but had to stop: stopped."
    s.on_reply("plain text reply")
    assert s.snapshot()["last_reply"] == "plain text reply"


def test_web_ui_script_camera_copy_me():
    """Added 2026-12-05 BEFORE the fix: copy-me needs the webcam's UDP 9871 published (only 8765 was) and a
    FULL_BODY=1 option (full-body flags + launch args, as scripts/full_body_check.sh); dashboard port on localhost only."""
    sh = (ROOT / "scripts/web_ui.sh").read_text()
    assert '-p "127.0.0.1:9871:9871/udp"' in sh
    assert '-p "127.0.0.1:$PORT:$PORT"' in sh
    assert "FULL_BODY" in sh and "camera_full_body=True" in sh and "camera_walk_kinematic=True" in sh
    assert "full_body:=true kinematic_walk:=true" in sh
