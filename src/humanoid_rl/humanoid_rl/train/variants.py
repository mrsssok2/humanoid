"""Stage-1 env / reward variant names (jax-free, so argparse and host tests can import it). Each name must have an
apply function in g1_legs_env.default_config (test_g1_legs_env checks every name builds)."""
VARIANTS = ("v1", "v2", "v3", "v4a", "v4b", "v4c", "v7a", "v7b", "v7c")
