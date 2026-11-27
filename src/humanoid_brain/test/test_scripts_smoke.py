"""Host scripts must keep running when code moves between packages (run_dev_commands.py broke when the safety
filter moved to humanoid_safety: its sys.path lacked the package)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_run_dev_commands_script_runs():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_dev_commands.py")], capture_output=True, text=True,
                       timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "cases pass" in r.stdout
