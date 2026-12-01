#!/usr/bin/env python3
"""Cost projection for scripts/cloud_run_stage1.sh, from the MEASURED speed test (rl_estimate.py output).
--currency INR: --price-per-h is rupees (e.g. E2E TIR A100 Rs 179/h), no conversion. USD: x --usd-inr.
Exit 1 when the projection exceeds the shared cloud cap minus what was already spent (no override)."""
import argparse
import json
import sys

EVAL_H = 0.25          # PER RUN: extra JIT compile, probes, DEV eval + packing: not measured by the speed test, a stated allowance


def project(est, price, currency, target, usd_inr, cap, spent, runs=1):
    h = est["gpu_hours"]
    cost = (h + runs * EVAL_H) * price
    inr = cost * (usd_inr if currency.upper() == "USD" else 1.0)
    lines = [f"MEASURED on {est['gpu']}: {est['steps_per_s']:,.0f} env steps/s (compile {est['compile_s']:.0f} s)",
             f"PROJECTED full run: {target:,.0f} steps = {h:.2f} h (incl. ~10 min setup/compile) + {runs} runs x {EVAL_H} h "
             "compile / probe / DEV eval allowance"]
    if currency.upper() == "USD":
        lines.append(f"PROJECTED cost: {cost:,.2f} USD = Rs {inr:,.0f} at {price:g} USD/h (1 USD = Rs {usd_inr:g}; "
                     "default 93 = rate on 2026-11-30, pass --usd-inr for today)  (+ setup and this test)")
    else:
        lines.append(f"PROJECTED cost: Rs {inr:,.0f} at Rs {price:g}/h  (+ the time already used for setup and this test)")
    lines.append(f"Shared cloud cap: Rs {cap:,.0f} - Rs {spent:,.0f} spent = Rs {cap - spent:,.0f} left")
    over = inr > cap - spent
    if over:
        lines.append(">>> OVER THE SHARED CAP: not starting. Fewer --target-steps, a cheaper GPU, or ask first. "
                     "DESTROY / DELETE THE INSTANCE if you are done. <<<")
    return inr, over, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("estimate")
    ap.add_argument("--price-per-h", type=float, required=True)
    ap.add_argument("--currency", default="INR", choices=["INR", "USD", "inr", "usd"])
    ap.add_argument("--target", type=float, default=120e6)
    ap.add_argument("--usd-inr", type=float, default=93.0)
    ap.add_argument("--cap-inr", type=float, default=1000.0)
    ap.add_argument("--spent-inr", type=float, default=0.0)
    ap.add_argument("--runs", type=int, default=1, help="training runs + DEV evals (sweep: pilots + 1 full)")
    a = ap.parse_args()
    _, over, text = project(json.load(open(a.estimate)), a.price_per_h, a.currency, a.target, a.usd_inr,
                            a.cap_inr, a.spent_inr, a.runs)
    print("\n" + text)
    sys.exit(1 if over else 0)


if __name__ == "__main__":
    main()
