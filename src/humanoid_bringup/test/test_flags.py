import pytest

from humanoid_bringup.flags import DEFAULT_PATH, enabled, load_flags


def test_every_committed_flag_defaults_off():
    flags = load_flags(DEFAULT_PATH)
    assert flags, "features.yaml is empty"
    on = [k for k, v in flags.items() if v]
    assert not on, f"flags must be default-off on main: {on}"


def test_override_and_unknown_flag():
    flags = load_flags(DEFAULT_PATH, overrides={"camera_mode": True})
    assert enabled("camera_mode", flags)
    with pytest.raises(KeyError):
        load_flags(DEFAULT_PATH, overrides={"camera_mod": True})
    with pytest.raises(KeyError):
        enabled("nope", flags)
