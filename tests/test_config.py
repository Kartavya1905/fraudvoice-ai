import pickle

import pytest

from src.config import GRADIUM_BASE_URL, Secret, get_api_key, load_config, load_dotenv
from src.contracts import Mode

FAKE = "gd_TESTONLY_not_a_real_key_1234567890"


def test_default_mode_is_offline():
    assert load_config(env={}).mode is Mode.OFFLINE


def test_mode_from_env_and_invalid_mode():
    assert load_config(env={"FRAUDVOICE_MODE": "live"}).mode is Mode.LIVE
    with pytest.raises(ValueError):
        load_config(env={"FRAUDVOICE_MODE": "rm -rf"})


def test_budget_bounds():
    assert load_config(env={"FRAUDVOICE_CREDIT_BUDGET": "2000"}).gradium.session_credit_budget == 2000
    with pytest.raises(ValueError):
        load_config(env={"FRAUDVOICE_CREDIT_BUDGET": "999999"})


def test_endpoint_is_fixed_https():
    cfg = load_config(env={"GRADIUM_BASE_URL": "http://evil.example"})
    assert cfg.gradium.base_url == GRADIUM_BASE_URL and GRADIUM_BASE_URL.startswith("https://")


def test_missing_key_returns_none():
    assert get_api_key(env={}) is None
    assert get_api_key(env={"GRADIUM_API_KEY": "   "}) is None


def test_secret_never_printed():
    s = get_api_key(env={"GRADIUM_API_KEY": FAKE})
    assert s is not None and s.reveal() == FAKE
    assert FAKE not in repr(s) and FAKE not in str(s) and FAKE not in f"{s}" and FAKE not in repr([s])
    with pytest.raises(TypeError):
        pickle.dumps(s)
    with pytest.raises(ValueError):
        Secret("")


def test_dotenv_allowlist_and_no_override(tmp_path):
    p = tmp_path / ".env"
    p.write_text(f"GRADIUM_API_KEY={FAKE}\nPATH=/evil\nFRAUDVOICE_MODE=live\n", encoding="utf-8")
    env = {"FRAUDVOICE_MODE": "OFFLINE"}
    assert load_dotenv(p, env) == 1
    assert env["GRADIUM_API_KEY"] == FAKE and "PATH" not in env and env["FRAUDVOICE_MODE"] == "OFFLINE"
    assert load_dotenv(tmp_path / "missing.env", {}) == 0
