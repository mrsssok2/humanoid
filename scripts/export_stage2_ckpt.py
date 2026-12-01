#!/usr/bin/env python3
"""Export ONE stage-2 Brax checkpoint to OUT/export/policy.json (meta: base_variant, exported_from, steps).
    python scripts/export_stage2_ckpt.py CKPT_DIR OUT [--base-variant v4a]
Used for checkpoint selection (plan section 25); the training run's own export is the newest checkpoint only."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_s1 = importlib.util.spec_from_file_location("rl_train_stage1", ROOT / "scripts/rl_train_stage1.py")
s1 = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(s1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--base-variant", default="v4a")
    a = ap.parse_args()
    src = str(s1.abs_path(a.ckpt))
    s1.jax_compat()
    from brax.training import checkpoint
    out = s1.abs_path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s1.export(checkpoint.load(src), 29, out, {})
    pj = out / "export/policy.json"
    p = json.loads(pj.read_text())
    if len(p["biases"][-1]) != 29:
        raise SystemExit(f"{src}: {len(p['biases'][-1])} outputs, not a stage-2 policy")
    p.setdefault("meta", {}).update(base_variant=a.base_variant, exported_from=src, steps=int(Path(src).name))
    pj.write_text(json.dumps(p))
    print("exported", src, "->", pj)


if __name__ == "__main__":
    main()
