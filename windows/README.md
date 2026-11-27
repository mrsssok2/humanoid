# Windows capture app (`body_cam.py`)

WSL2 cannot see the webcam, so MediaPipe Holistic runs on Windows. It sends body world landmarks plus
both hands over UDP (binary protocol HMN1 v1, port **9871**) to the ROS 2 node
`humanoid_teleop/landmark_bridge`. This is the same pattern as the prosthetic-hand project (which uses
port 9870, so both can run at once).

> Status: the app's network path was run on the Linux host with `--test-pattern`. The MediaPipe/webcam
> path has **not** been run yet; first live run checklist is below.

## One-time setup (PowerShell)
1. **Python 3.11** (mediapipe 0.10.14 needs 3.8–3.11): `winget install Python.Python.3.11`
2. **Copy the code** (the app imports the tested protocol from `src/humanoid_teleop`, and the test
   pattern uses `src/humanoid_teleop/test`):
   ```powershell
   robocopy \\wsl.localhost\Ubuntu\home\mahadev\projects\humanoid C:\humanoid /E /XD .git .venv build install log third_party src\humanoid_description\meshes
   ```
   Re-run it after changes. Running straight from `\\wsl.localhost\...` also works, but it is slower to start.
3. **venv + packages**:
   ```powershell
   cd C:\humanoid\windows
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   pip install -r requirements.txt       # mediapipe 0.10.14, opencv-python 4.10, numpy 1.26
   ```

## Every time
1. **WSL side.** Start a receiver:
   - no ROS: `.venv/bin/python scripts/landmark_stream.py listen --any --port 9871` (prints stats every second)
   - ROS (later, in Docker): `ros2 run humanoid_teleop landmark_bridge --ros-args -p port:=9871`
     (needs the `camera_mode` flag, or `-p ignore_flags:=true`)
2. **Windows side** (venv active):
   ```powershell
   cd C:\humanoid\windows
   python body_cam.py --test-pattern       # first: network only, no camera / MediaPipe
   python body_cam.py                      # webcam 0, Holistic model_complexity 1
   ```
   Options: `--host ADDR` `--port N` `--camera 1` `--source clip.mp4` `--model-complexity 0|1|2`
   `--no-hands` `--swap-hands` `--smooth` (One Euro on landmarks) `--no-window` `--max-frames N`.
   Preview keys: **q** quit, **s** toggle smoothing.

## Which `--host`? (WSL2 networking)
| ROS runs in… | WSL networking | send to | notes |
|---|---|---|---|
| Docker Desktop container | any | `127.0.0.1` | publish the port: `-p 9871:9871/udp` (the prosthetic-hand setup) |
| WSL directly | **mirrored** (`networkingMode=mirrored` in `%UserProfile%\.wslconfig`) | `127.0.0.1` | Windows 11 22H2+ |
| WSL directly | NAT (default) | the WSL IP: `wsl hostname -I` | localhost forwarding is for TCP; send UDP to the VM IP |

If nothing arrives: run `--test-pattern` and `landmark_stream.py listen --any`. The sender prints `rtt …`
once acks come back; "no acks" means the datagrams don't reach WSL. Check the Windows firewall
(outbound UDP is normally allowed) and the address in the table.

## Smoothing: where?
Off by default here. The retargeter already runs a One Euro filter on joint angles, and filtering
twice adds lag. Use `--smooth` only when you consume raw landmarks elsewhere (e.g. debugging plots).

## First live run checklist (not done yet)
- [ ] Raise only your **left** hand: the preview's `L hand yes` should light up, and the listener should
      show `has_left_hand`. If it's swapped, use `--swap-hands` and note it in `docs/bridge.md`.
      Inference runs on the un-flipped image, so labels should be anatomical.
- [ ] Note FPS and `holistic … ms` at model complexity 0/1/2.
- [ ] Note `capture->rx p50/p99` from the listener (needs synced clocks; the sender's `clock offset`
      tells you how far apart they are).
