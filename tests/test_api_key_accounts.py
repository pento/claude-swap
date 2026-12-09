"""Tests for managed API-key (``/login`` key) account support.

Covers kind detection, ``--add-token`` auto-detection, the cross-kind collision
guard, the ``add_account`` live-key guard, kind+platform-aware active credential
read/write with OAuth↔API-key mutual exclusion, the "API key — no quota" usage
display, the ``cswap run`` session guard, and export/import of raw keys.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

from claude_swap import macos_keychain
from claude_swap import session as session_mod
from claude_swap.credentials import (
    CLAUDE_CODE_KEYCHAIN_SERVICE,
    CLAUDE_CODE_MANAGED_KEYCHAIN_SERVICE,
    approved_form,
    looks_like_api_key,
    looks_like_session_key,
)
from unittest.mock import patch

from claude_swap.exceptions import (
    ClaudeCodeLockTimeout,
    ClaudeSwitchError,
    CredentialWriteError,
    SessionError,
    SwitchError,
    ValidationError,
)
from claude_swap.json_output import USAGE_API_KEY, usage_fields
from claude_swap.models import Platform
from claude_swap.paths import get_credentials_path, get_global_config_path
from claude_swap.session import SessionManager
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.transfer import export_accounts, import_accounts

API_KEY = "sk-ant-api03-" + "a1b2c3d4e5" * 4  # 53 chars
OTHER_KEY = "sk-ant-api03-" + "z9y8x7w6v5" * 4
# The Console also issues identity-backed keys under other family prefixes — a
# personal key is ``sk-ant-usr-…`` (#465). OAuth material (setup/access token,
# refresh token) is what must NOT classify as a key.
PERSONAL_KEY = "sk-ant-usr-" + "u1v2w3x4y5" * 9  # 101 chars
SETUP_TOKEN = "sk-ant-oat01-" + "o9p8q7r6s5" * 4
REFRESH_TOKEN = "sk-ant-ort01-" + "r4s3t2u1v0" * 4
# A claude.ai browser session cookie (#87): neither a key nor a Claude Code login.
SESSION_KEY = "sk-ant-sid01-" + "s1d2e3f4g5" * 9
OAUTH_JSON = json.dumps(
    {"claudeAiOauth": {"accessToken": "tok", "refreshToken": "rtok", "expiresAt": 9}}
)


def _linux_switcher() -> ClaudeAccountSwitcher:
    s = ClaudeAccountSwitcher()
    s.platform = Platform.LINUX
    s._setup_directories()
    s._init_sequence_file()
    return s


def _macos_switcher() -> ClaudeAccountSwitcher:
    s = ClaudeAccountSwitcher()
    s.platform = Platform.MACOS
    s._setup_directories()
    s._init_sequence_file()
    return s


def _read_global_config() -> dict:
    return json.loads(get_global_config_path().read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Kind detection helpers
# ---------------------------------------------------------------------------


class TestKindDetection:
    @pytest.mark.parametrize(
        "value",
        [
            API_KEY,  # legacy workspace key
            PERSONAL_KEY,  # identity-backed personal key (#465)
            # A family that doesn't exist yet is still a key: the rule is a
            # denylist of OAuth prefixes, not an allowlist of key prefixes.
            "sk-ant-new99-" + "k" * 40,
            "sk-ant-admin01-" + "d" * 40,  # Admin API key: the wrong key, still a key
        ],
    )
    def test_api_key_detected(self, value):
        assert looks_like_api_key(value) is True
        assert looks_like_api_key(f"  {value}\n") is True  # surrounding whitespace

    @pytest.mark.parametrize(
        "value",
        [
            "",
            None,
            SETUP_TOKEN,  # setup-token, not a key
            f"  {SETUP_TOKEN}\n",  # ...whitespace doesn't change that
            REFRESH_TOKEN,  # a stray refresh token is OAuth material too
            "sk-ant-oat",  # the bare prefix alone
            "not-a-key",  # non-sk-ant string: left to the OAuth path, as before
            OAUTH_JSON,  # OAuth JSON blob
            '{"x": "sk-ant-api03-inside-json"}',  # JSON that merely contains a key
            '{"x": "sk-ant-usr-inside-json"}',
        ],
    )
    def test_non_api_key(self, value):
        assert looks_like_api_key(value) is False

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (SESSION_KEY, True),
            (f"  {SESSION_KEY}\n", True),
            (API_KEY, False),
            (PERSONAL_KEY, False),
            (SETUP_TOKEN, False),
            ("", False),
            (None, False),
        ],
    )
    def test_session_key_detected(self, value, expected):
        assert looks_like_session_key(value) is expected

    def test_approved_form_is_last_20(self):
        assert approved_form(API_KEY) == API_KEY[-20:]
        assert len(approved_form(API_KEY)) == 20


# ---------------------------------------------------------------------------
# --add-token auto-detection
# ---------------------------------------------------------------------------


class TestAddTokenApiKey:
    def test_adds_api_key_account(self, temp_home: Path, capsys):
        s = _linux_switcher()
        s.add_account_from_token(API_KEY)

        assert s._account_kind("1") == "api_key"
        # default synthesized label
        data = s._get_sequence_data()
        assert data["accounts"]["1"]["email"] == "api-key-1@token.local"
        # the raw key is stored verbatim as the backup credential
        assert s._read_account_credentials("1", "api-key-1@token.local") == API_KEY
        out = capsys.readouterr().out
        assert "Added" in out and "API key" in out

    def test_adds_personal_key_account(self, temp_home: Path, capsys):
        # #465: a Console personal key (sk-ant-usr…) used to be wrapped as a
        # setup-token — kindless, labelled setup-token-N, and activated as a fake
        # claude.ai login. It is an API key: kind, label and raw storage follow.
        s = _linux_switcher()
        s.add_account_from_token(PERSONAL_KEY, slot=4)
        assert s._account_kind("4") == "api_key"
        data = s._get_sequence_data()
        assert data["accounts"]["4"]["email"] == "api-key-4@token.local"
        assert s._read_account_credentials("4", "api-key-4@token.local") == PERSONAL_KEY
        assert "API key" in capsys.readouterr().out

    @pytest.mark.parametrize("token", [SETUP_TOKEN, REFRESH_TOKEN])
    def test_oauth_prefixed_token_stays_oauth(self, temp_home: Path, token):
        # Only the OAuth token prefixes keep a bare sk-ant-… value off the key
        # path: a raw/garbled setup-token must never activate as an API key.
        s = _linux_switcher()
        s.add_account_from_token(token)
        assert s._account_kind("1") == "oauth"
        email = s._get_sequence_data()["accounts"]["1"]["email"]
        assert email == "setup-token-1@token.local"
        blob = json.loads(s._read_account_credentials("1", email))
        assert blob["claudeAiOauth"]["accessToken"] == token

    @pytest.mark.parametrize(
        "token", [SESSION_KEY, f"  {SESSION_KEY}\n"], ids=["bare", "padded"]
    )
    def test_session_key_refused(self, temp_home: Path, token):
        # #87: a claude.ai session key passes the API-key test (sk-ant-, no OAuth
        # prefix). add-token refuses it rather than store it, and nothing is written.
        s = _linux_switcher()
        with pytest.raises(ValidationError, match="session key") as excinfo:
            s.add_account_from_token(token)
        assert "cswap login" in str(excinfo.value)
        assert SESSION_KEY not in str(excinfo.value)  # never echo the secret
        assert s._get_sequence_data()["accounts"] == {}

    def test_session_key_refused_on_an_occupied_slot(self, temp_home: Path):
        s = _linux_switcher()
        s.add_account_from_token(API_KEY, slot=2)
        with pytest.raises(ValidationError, match="session key"):
            s.add_account_from_token(SESSION_KEY, slot=2, assume_yes=True)
        email = s._get_sequence_data()["accounts"]["2"]["email"]
        assert s._read_account_credentials("2", email) == API_KEY

    def test_refresh_in_place_same_api_key_account(self, temp_home: Path):
        s = _linux_switcher()
        s.add_account_from_token(API_KEY, email="me@example.com")
        s.add_account_from_token(OTHER_KEY, email="me@example.com")
        data = s._get_sequence_data()
        assert len(data["accounts"]) == 1
        assert s._read_account_credentials("1", "me@example.com") == OTHER_KEY

    def test_the_kind_is_found_by_the_account_whatever_slot_holds_it(
        self, temp_home: Path
    ):
        s = _linux_switcher()
        s.add_account_from_token(API_KEY, slot=2)
        s.add_account_from_token(SETUP_TOKEN, slot=1)
        key_account = ("api-key-2@token.local", "")
        token_account = ("setup-token-1@token.local", "")
        assert s.is_api_key_account(*key_account)
        assert not s.is_api_key_account(*token_account)

        s.swap_accounts("1", "2")

        assert s._account_kind("2") == "oauth"
        assert s.is_api_key_account(*key_account)
        assert not s.is_api_key_account(*token_account)
        # The organisation is part of the account, and an unknown account is
        # no API-key account.
        assert not s.is_api_key_account(key_account[0], "org-uuid")
        assert not s.is_api_key_account("nobody@example.com", "")


class TestCrossKindCollision:
    def test_api_key_rejected_when_email_is_oauth(self, temp_home: Path):
        s = _linux_switcher()
        s.add_account_from_token("sk-ant-oat01-abc", email="dup@example.com")
        with pytest.raises(ValidationError, match="already exists as an OAuth account"):
            s.add_account_from_token(API_KEY, email="dup@example.com")

    def test_oauth_rejected_when_email_is_api_key(self, temp_home: Path):
        s = _linux_switcher()
        s.add_account_from_token(API_KEY, email="dup@example.com")
        with pytest.raises(ValidationError, match="already exists as an API-key account"):
            s.add_account_from_token("sk-ant-oat01-abc", email="dup@example.com")


# ---------------------------------------------------------------------------
# Active credential read/write + mutual exclusion
# ---------------------------------------------------------------------------


class TestWriteCredentialsLinux:
    @pytest.mark.parametrize("key", [API_KEY, PERSONAL_KEY])
    def test_activate_key_then_oauth(self, temp_home: Path, key):
        s = _linux_switcher()
        cred_file = get_credentials_path()
        cred_file.parent.mkdir(parents=True, exist_ok=True)
        cred_file.write_text(OAUTH_JSON, encoding="utf-8")

        # Activate the API key: primaryApiKey + approved set, OAuth file cleared.
        s._write_credentials(key)
        cfg = _read_global_config()
        assert cfg["primaryApiKey"] == key
        assert key[-20:] in cfg["customApiKeyResponses"]["approved"]
        assert not cred_file.exists()

        # Switch back to OAuth: file restored, primaryApiKey dropped, approved kept.
        s._write_credentials(OAUTH_JSON)
        assert cred_file.read_text(encoding="utf-8") == OAUTH_JSON
        cfg = _read_global_config()
        assert "primaryApiKey" not in cfg
        assert key[-20:] in cfg["customApiKeyResponses"]["approved"]

    def test_read_credentials_returns_active_key(self, temp_home: Path):
        s = _linux_switcher()
        get_global_config_path().write_text(
            json.dumps({"primaryApiKey": API_KEY}), encoding="utf-8"
        )
        assert s._read_credentials() == API_KEY

    def test_oauth_file_not_misread_as_key(self, temp_home: Path):
        s = _linux_switcher()
        cred_file = get_credentials_path()
        cred_file.parent.mkdir(parents=True, exist_ok=True)
        cred_file.write_text(OAUTH_JSON, encoding="utf-8")
        # primaryApiKey also present, but the OAuth file wins (read first).
        get_global_config_path().write_text(
            json.dumps({"primaryApiKey": API_KEY}), encoding="utf-8"
        )
        assert s._read_credentials() == OAUTH_JSON


class TestWriteCredentialsMacOS:
    def test_activate_key_uses_keychain_not_config(self, temp_home, block_real_keychain):
        store = block_real_keychain
        s = _macos_switcher()
        acct = macos_keychain.keychain_account_name()
        store.set_password(CLAUDE_CODE_KEYCHAIN_SERVICE, acct, OAUTH_JSON)

        s._write_credentials(API_KEY)

        # Key in the managed keychain service; OAuth keychain item cleared.
        assert store.get_password(CLAUDE_CODE_MANAGED_KEYCHAIN_SERVICE, acct) == API_KEY
        assert store.get_password(CLAUDE_CODE_KEYCHAIN_SERVICE, acct) is None
        # approved recorded, but the full key stays OUT of plaintext config.
        cfg = _read_global_config()
        assert API_KEY[-20:] in cfg["customApiKeyResponses"]["approved"]
        assert "primaryApiKey" not in cfg

    def test_switch_back_to_oauth_clears_key(self, temp_home, block_real_keychain):
        store = block_real_keychain
        s = _macos_switcher()
        s._write_credentials(API_KEY)
        acct = macos_keychain.keychain_account_name()
        assert store.get_password(CLAUDE_CODE_MANAGED_KEYCHAIN_SERVICE, acct) == API_KEY

        s._write_credentials(OAUTH_JSON)
        # managed keychain cleared, OAuth keychain populated, approved kept.
        assert store.get_password(CLAUDE_CODE_MANAGED_KEYCHAIN_SERVICE, acct) is None
        assert store.get_password(CLAUDE_CODE_KEYCHAIN_SERVICE, acct) == OAUTH_JSON
        cfg = _read_global_config()
        assert API_KEY[-20:] in cfg["customApiKeyResponses"]["approved"]

    def test_read_credentials_from_managed_keychain(self, temp_home, block_real_keychain):
        store = block_real_keychain
        s = _macos_switcher()
        acct = macos_keychain.keychain_account_name()
        store.set_password(CLAUDE_CODE_MANAGED_KEYCHAIN_SERVICE, acct, API_KEY)
        assert s._read_credentials() == API_KEY


# ---------------------------------------------------------------------------
# Usage display ("API key — no quota")
# ---------------------------------------------------------------------------


class TestUsageDisplay:
    def test_usage_fields_maps_api_key(self):
        assert usage_fields(USAGE_API_KEY) == ("api_key", None)

    @pytest.mark.parametrize("key", [API_KEY, PERSONAL_KEY])
    def test_collect_usage_short_circuits(self, temp_home: Path, key):
        s = _linux_switcher()
        info = [(2, "api-key-2@token.local", "", "", False, key, "")]
        entries = s._collect_usage_entries(info)
        assert entries["2"].sentinel == USAGE_API_KEY
        assert entries["2"].decision_value() == USAGE_API_KEY

    @pytest.mark.parametrize("key", [API_KEY, PERSONAL_KEY])
    def test_active_account_usage_short_circuits(self, temp_home: Path, key):
        s = _linux_switcher()
        get_global_config_path().write_text(
            json.dumps({"primaryApiKey": key}), encoding="utf-8"
        )
        entry, _login_expires_at = s._active_account_usage("2", "api-key-2@token.local", "")
        assert entry.sentinel == USAGE_API_KEY
        assert entry.decision_value() == USAGE_API_KEY


class TestStrategyBehaviour:
    """API-key accounts are never *rate-limited* (next-available can fall back to
    them), but `best` must NOT auto-prefer them — they have no measurable quota and
    jumping to one would silently spend paid per-token credits."""

    def test_api_key_headroom_is_unknown(self):
        # None headroom == "unknown" == never auto-skipped by next-available.
        from claude_swap import oauth

        assert oauth.account_headroom(USAGE_API_KEY) is None

    def test_best_does_not_jump_to_api_key_even_when_exhausted(
        self, temp_home: Path, monkeypatch
    ):
        s = _linux_switcher()
        s.add_account_from_token("sk-ant-oat01-x", slot=1)  # OAuth, switchable
        s.add_account_from_token(API_KEY, slot=2)  # API key, switchable
        # Current OAuth account (1) is fully exhausted; the only other account is
        # the no-quota API key. `best` must stay put rather than burn API credits.
        monkeypatch.setattr(
            s,
            "_usage_by_account",
            lambda: {"1": {"five_hour": {"pct": 100.0}}, "2": USAGE_API_KEY},
        )
        target, _ = s._select_best_switchable("1")
        assert target is None


# ---------------------------------------------------------------------------
# add_account guard against capturing a live API-key login
# ---------------------------------------------------------------------------


class TestAddAccountGuard:
    @pytest.mark.parametrize("key", [API_KEY, PERSONAL_KEY])
    def test_rejects_live_api_key_login(self, temp_home: Path, key):
        s = _linux_switcher()
        # Lingering oauthAccount identity + an active managed key in config. For a
        # personal key this is the #465 hazard on the capture side: an unrecognised
        # live key would be snapshotted as a kindless OAuth slot.
        get_global_config_path().write_text(
            json.dumps(
                {
                    "oauthAccount": {"emailAddress": "stale@example.com"},
                    "primaryApiKey": key,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError, match="Active login is an API-key account"):
            s.add_account()


# ---------------------------------------------------------------------------
# Session-mode guard
# ---------------------------------------------------------------------------


class _ExecCalled(Exception):
    def __init__(self, binary, argv, env):
        self.binary, self.argv, self.env = binary, argv, env


class _ProbeState:
    """What the fake `claude auth status --json` answers, as Claude Code 2.1.326
    was measured to (a saved claude.ai login outranks the managed key for
    ``authMethod``; an ``apiKeyHelper`` outranks both)."""

    def __init__(self) -> None:
        self.calls = 0
        # The environment of each probe, in order.
        self.envs: list[dict[str, str]] = []
        self.helper = False
        self.third_party = False
        self.omit_email = False
        self.email_override: str | None = None
        self.raises: Exception | None = None
        self.force_logged_out = False
        self.key_source: str | None = None
        # A claude.ai login the seed could not remove (its Keychain item).
        self.oauth_left_behind = False


@pytest.fixture
def fake_status(monkeypatch, block_real_keychain):
    state = _ProbeState()
    store = block_real_keychain

    def fake_run(cmd, env=None, **kwargs):
        state.calls += 1
        state.envs.append(dict(env))
        if state.raises is not None:
            raise state.raises
        config_dir = Path(env["CLAUDE_CONFIG_DIR"])
        try:
            cfg = json.loads((config_dir / ".claude.json").read_text())
        except (OSError, ValueError):
            cfg = {}
        has_key = bool(cfg.get("primaryApiKey")) or (
            Platform.detect() == Platform.MACOS
            and (
                session_mod.managed_key_service_name(config_dir),
                session_mod._keychain_account_name(),
            )
            in store.data
        )
        email = (cfg.get("oauthAccount") or {}).get("emailAddress")
        if state.email_override is not None:
            email = state.email_override
        payload: dict
        if state.force_logged_out:
            payload = {"loggedIn": False, "authMethod": "none"}
        elif state.helper:
            payload = {
                "loggedIn": True,
                "authMethod": "api_key_helper",
                "apiKeySource": "apiKeyHelper",
            }
        elif state.third_party:
            payload = {"loggedIn": True, "authMethod": "third_party"}
        elif (
            state.oauth_left_behind or (config_dir / ".credentials.json").exists()
        ):
            payload = {"loggedIn": True, "authMethod": "claude.ai", "email": email}
            if has_key:
                payload["apiKeySource"] = "/login managed key"
        elif has_key:
            payload = {
                "loggedIn": True,
                "authMethod": "api_key",
                "apiKeySource": state.key_source or "/login managed key",
                "email": email,
            }
        else:
            payload = {"loggedIn": False, "authMethod": "none"}
        if state.omit_email:
            payload.pop("email", None)
        rc = 0 if payload["loggedIn"] else 1
        return SimpleNamespace(returncode=rc, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(session_mod.subprocess, "run", fake_run)
    return state


def _api_manager(monkeypatch, platform: Platform) -> SessionManager:
    monkeypatch.setattr(Platform, "detect", classmethod(lambda cls: platform))
    s = ClaudeAccountSwitcher()
    s.platform = platform
    s._setup_directories()
    s._init_sequence_file()
    s.add_account_from_token(API_KEY, slot=2)
    return SessionManager(s)


@pytest.fixture
def mac_manager(temp_home, monkeypatch) -> SessionManager:
    return _api_manager(monkeypatch, Platform.MACOS)


@pytest.fixture
def linux_manager(temp_home, monkeypatch) -> SessionManager:
    return _api_manager(monkeypatch, Platform.LINUX)


@pytest.fixture(params=["macos", "linux"])
def any_manager(request, temp_home, monkeypatch) -> SessionManager:
    platform = Platform.MACOS if request.param == "macos" else Platform.LINUX
    return _api_manager(monkeypatch, platform)


def _email(mgr: SessionManager) -> str:
    return mgr.switcher.account_email("2")


def _profile(mgr: SessionManager) -> Path:
    return session_mod.session_dir_for(mgr.switcher.backup_dir, "2", _email(mgr))


def _setup(mgr: SessionManager):
    return mgr.setup_session("2", share=False, share_history=False)


def _profile_config(mgr: SessionManager) -> dict:
    return json.loads((_profile(mgr) / ".claude.json").read_text(encoding="utf-8"))


def _key_item(store, session_dir: Path) -> str | None:
    return store.data.get(
        (
            session_mod.managed_key_service_name(session_dir),
            session_mod._keychain_account_name(),
        )
    )


def _oauth_item_key(session_dir: Path) -> tuple[str, str]:
    return (
        session_mod.keychain_service_name(session_dir),
        session_mod._keychain_account_name(),
    )


def _make_live(session_dir: Path, pid: int | None = None) -> int:
    pid = pid or os.getpid()
    pid_dir = session_dir / "sessions"
    pid_dir.mkdir(parents=True, exist_ok=True)
    (pid_dir / f"{pid}.json").write_text(json.dumps({"pid": pid}))
    return pid


def _rekey(mgr: SessionManager, key: str) -> None:
    mgr.switcher.add_account_from_token(key, slot=2, email=_email(mgr))


class TestApiKeySeed:
    def test_macos_seed_keeps_the_key_in_the_keychain_only(
        self, mac_manager, fake_status, block_real_keychain
    ):
        profile = _profile(mac_manager)
        profile.mkdir(parents=True)
        (profile / ".claude.json").write_text(
            json.dumps({"primaryApiKey": OTHER_KEY, "projects": {"/x": {}}, "theme": "light"})
        )
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON

        assert _setup(mac_manager)[0] == profile

        assert _key_item(block_real_keychain, profile) == API_KEY
        cfg = _profile_config(mac_manager)
        assert "primaryApiKey" not in cfg
        assert cfg["oauthAccount"]["emailAddress"] == _email(mac_manager)
        assert cfg["hasCompletedOnboarding"] is True
        assert cfg["theme"] == "light"
        assert cfg["projects"] == {"/x": {}}
        assert approved_form(API_KEY) in cfg["customApiKeyResponses"]["approved"]
        assert cfg["customApiKeyResponses"]["rejected"] == []
        assert not (profile / ".credentials.json").exists()
        assert _oauth_item_key(profile) not in block_real_keychain.data

    def test_macos_keychain_refusal_writes_no_plaintext(
        self, mac_manager, fake_status, block_real_keychain, monkeypatch, capsys, caplog
    ):
        caplog.set_level(logging.DEBUG)
        real_set = macos_keychain.set_password

        def locked(service, account, value, *a, **k):
            raise macos_keychain.KeychainError(f"refused {value}")

        monkeypatch.setattr(macos_keychain, "set_password", locked)
        with pytest.raises(SessionError, match="did not accept Account-2's API key") as exc:
            _setup(mac_manager)

        profile = _profile(mac_manager)
        assert "primaryApiKey" not in _profile_config(mac_manager)
        assert _key_item(block_real_keychain, profile) is None
        assert profile.is_dir()
        out = capsys.readouterr()
        trace = "".join(traceback.format_exception(exc.value))
        assert API_KEY not in out.out + out.err + caplog.text + str(exc.value) + trace
        assert API_KEY not in (profile / ".claude.json").read_text()

        monkeypatch.setattr(macos_keychain, "set_password", real_set)
        _setup(mac_manager)
        assert _key_item(block_real_keychain, profile) == API_KEY

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_linux_seed_writes_primary_api_key_privately(
        self, linux_manager, fake_status, monkeypatch
    ):
        def boom(*a, **k):
            raise AssertionError("Keychain touched off macOS")

        for name in ("get_password", "set_password", "delete_password"):
            monkeypatch.setattr(macos_keychain, name, boom)
        _setup(linux_manager)
        cfg_path = _profile(linux_manager) / ".claude.json"
        assert json.loads(cfg_path.read_text())["primaryApiKey"] == API_KEY
        assert cfg_path.stat().st_mode & 0o777 == 0o600

    def test_linux_seed_records_the_approved_form(self, linux_manager, fake_status):
        _setup(linux_manager)
        cfg = _profile_config(linux_manager)
        assert cfg["primaryApiKey"] == API_KEY
        assert approved_form(API_KEY) in cfg["customApiKeyResponses"]["approved"]

    def test_config_splice_takes_the_claude_config_lock(
        self, any_manager, fake_status, monkeypatch
    ):
        taken: list[Path] = []
        real = session_mod.proper_lockfile

        def spy(path, *a, **k):
            taken.append(Path(path))
            return real(path, *a, **k)

        monkeypatch.setattr(session_mod, "proper_lockfile", spy)
        _setup(any_manager)
        assert _profile(any_manager) / ".claude.json.lock" in taken

    def test_unparseable_config_is_refused_and_untouched(
        self, any_manager, fake_status, block_real_keychain
    ):
        profile = _profile(any_manager)
        profile.mkdir(parents=True)
        (profile / ".claude.json").write_bytes(b"{not json")
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        with pytest.raises(SessionError, match="could not be read"):
            _setup(any_manager)
        assert (profile / ".claude.json").read_bytes() == b"{not json"
        assert (profile / ".credentials.json").read_text() == OAUTH_JSON
        assert block_real_keychain.data[_oauth_item_key(profile)] == OAUTH_JSON
        assert _key_item(block_real_keychain, profile) is None

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
    def test_symlinked_config_is_refused_and_untouched(
        self, any_manager, fake_status, tmp_path
    ):
        profile = _profile(any_manager)
        profile.mkdir(parents=True)
        target = tmp_path / "elsewhere.json"
        target.write_text("{}")
        (profile / ".claude.json").symlink_to(target)
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        with pytest.raises(SessionError, match="could not be read"):
            _setup(any_manager)
        assert target.read_text() == "{}"
        assert (profile / ".credentials.json").exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_profile_directory_is_made_private(self, any_manager, fake_status):
        profile = _profile(any_manager)
        profile.mkdir(parents=True)
        os.chmod(profile, 0o755)
        _setup(any_manager)
        assert profile.stat().st_mode & 0o777 == 0o700

    def test_windows_seed_writes_primary_api_key_without_the_keychain(
        self, temp_home, monkeypatch, fake_status
    ):
        mgr = _api_manager(monkeypatch, Platform.WINDOWS)

        def boom(*a, **k):
            raise AssertionError("Keychain touched off macOS")

        for name in ("get_password", "set_password", "delete_password"):
            monkeypatch.setattr(macos_keychain, name, boom)
        _setup(mgr)
        cfg = _profile_config(mgr)
        assert cfg["primaryApiKey"] == API_KEY
        assert approved_form(API_KEY) in cfg["customApiKeyResponses"]["approved"]

    def test_config_lock_timeout_raises_and_leaves_no_item(
        self, mac_manager, fake_status, block_real_keychain, monkeypatch
    ):
        def timeout(*a, **k):
            raise ClaudeCodeLockTimeout("held")

        monkeypatch.setattr(session_mod, "proper_lockfile", timeout)
        with pytest.raises(SessionError, match="is locked by a running Claude"):
            _setup(mac_manager)
        assert _key_item(block_real_keychain, _profile(mac_manager)) is None

    def test_config_lock_timeout_leaves_the_oauth_login_in_place(
        self, any_manager, fake_status, block_real_keychain, monkeypatch
    ):
        profile = _profile(any_manager)
        profile.mkdir(parents=True)
        (profile / ".credentials.json").write_text(NEWER_OAUTH)
        oauth_key = _oauth_item_key(profile)
        if Platform.detect() == Platform.MACOS:
            block_real_keychain.data[oauth_key] = NEWER_OAUTH

        def timeout(*a, **k):
            raise ClaudeCodeLockTimeout("held")

        monkeypatch.setattr(session_mod, "proper_lockfile", timeout)
        with pytest.raises(SessionError, match="is locked by a running Claude"):
            _setup(any_manager)
        assert (profile / ".credentials.json").read_text() == NEWER_OAUTH
        if Platform.detect() == Platform.MACOS:
            assert block_real_keychain.data[oauth_key] == NEWER_OAUTH
            assert _key_item(block_real_keychain, profile) is None

    def test_keychain_unreadable_at_state_check_writes_nothing(
        self, mac_manager, fake_status, monkeypatch
    ):
        real_get = macos_keychain.get_password
        key_service = session_mod.managed_key_service_name(_profile(mac_manager))

        def locked(service, account, *a, **k):
            if service == key_service:
                raise macos_keychain.KeychainError("locked")
            return real_get(service, account, *a, **k)

        def no_write(*a, **k):
            raise AssertionError("must not write")

        monkeypatch.setattr(macos_keychain, "get_password", locked)
        monkeypatch.setattr(macos_keychain, "set_password", no_write)
        with pytest.raises(SessionError, match="Keychain could not be read"):
            _setup(mac_manager)
        assert not (_profile(mac_manager) / ".claude.json").exists()

    def test_missing_config_backup_asks_to_register_again(
        self, any_manager, fake_status
    ):
        any_manager.switcher._write_account_config("2", _email(any_manager), "{}")
        with pytest.raises(
            SessionError,
            match=r"no stored config backup.*cswap add-token <key> --slot 2",
        ):
            _setup(any_manager)

    def test_stored_oauth_material_is_not_a_key(self, any_manager, fake_status):
        any_manager.switcher._write_account_credentials(
            "2", _email(any_manager), OAUTH_JSON
        )
        with pytest.raises(SessionError, match="no stored API key"):
            _setup(any_manager)

    def test_stored_key_changing_mid_setup_ends_on_the_newer_key(
        self, mac_manager, fake_status, block_real_keychain, monkeypatch
    ):
        real = SessionManager._stored_api_key
        calls: list[int] = []

        def changing(self, num, email):
            calls.append(1)
            return OTHER_KEY if len(calls) >= 3 else real(self, num, email)

        monkeypatch.setattr(SessionManager, "_stored_api_key", changing)
        _setup(mac_manager)
        assert _key_item(block_real_keychain, _profile(mac_manager)) == OTHER_KEY

    def test_consume_backup_grant_is_never_called(
        self, any_manager, fake_status, monkeypatch
    ):
        def boom(*a, **k):
            raise AssertionError("an API key has no grant to consume")

        monkeypatch.setattr(ClaudeAccountSwitcher, "consume_backup_grant", boom)
        _setup(any_manager)
        _setup(any_manager)


class TestApiKeyReuseAndRekey:
    def test_second_setup_reuses_the_profile(
        self, mac_manager, fake_status, monkeypatch
    ):
        _setup(mac_manager)
        cfg_path = _profile(mac_manager) / ".claude.json"
        before = (cfg_path.read_bytes(), cfg_path.stat().st_mtime_ns)

        def no_write(*a, **k):
            raise AssertionError("a reused profile is not rewritten")

        monkeypatch.setattr(macos_keychain, "set_password", no_write)
        _setup(mac_manager)
        assert (cfg_path.read_bytes(), cfg_path.stat().st_mtime_ns) == before

    def test_rekey_with_nothing_live_holds_the_new_key(
        self, any_manager, fake_status
    ):
        _setup(any_manager)
        _rekey(any_manager, OTHER_KEY)
        _setup(any_manager)
        profile = _profile(any_manager)
        assert session_mod.profile_api_key_state(profile, OTHER_KEY) == "current"
        assert session_mod.profile_api_key_state(profile, API_KEY) == "differs"

    def test_rekey_where_invalidation_left_the_old_item_behind(
        self, any_manager, fake_status, monkeypatch
    ):
        _setup(any_manager)
        monkeypatch.setattr(
            ClaudeAccountSwitcher, "_invalidate_session_credentials", lambda *a, **k: None
        )
        _rekey(any_manager, OTHER_KEY)
        profile = _profile(any_manager)
        assert session_mod.profile_api_key_state(profile, OTHER_KEY) == "differs"
        _setup(any_manager)
        assert session_mod.profile_api_key_state(profile, OTHER_KEY) == "current"

    def test_rekey_while_live_updates_in_place_and_deletes_nothing(
        self, mac_manager, fake_status, block_real_keychain, capsys
    ):
        _setup(mac_manager)
        profile = _profile(mac_manager)
        cfg = _profile_config(mac_manager)
        cfg["oauthAccount"]["accountUuid"] = "uuid-from-a-live-login"
        (profile / ".claude.json").write_text(json.dumps(cfg))
        pid = _make_live(profile)
        _rekey(mac_manager, OTHER_KEY)
        assert session_mod.is_session_stale(profile)

        _setup(mac_manager)

        assert _key_item(block_real_keychain, profile) == OTHER_KEY
        assert (
            _profile_config(mac_manager)["oauthAccount"]["accountUuid"]
            == "uuid-from-a-live-login"
        )
        assert not session_mod.is_session_stale(profile)
        out = capsys.readouterr().out
        assert f"PID {pid}" in out and "keep the key they started with" in out

    def test_rekey_while_live_keeps_the_oauth_axis_and_names_the_live_hint(
        self, mac_manager, fake_status, block_real_keychain
    ):
        # A saved claude.ai login outranks the managed key for authMethod
        # (Claude Code 2.1.326, measured), so a live profile that still holds
        # one reports claude.ai: validation fails, but nothing is deleted.
        _setup(mac_manager)
        profile = _profile(mac_manager)
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        _make_live(profile)
        _rekey(mac_manager, OTHER_KEY)

        with pytest.raises(SessionError, match="Sessions are running in this profile"):
            _setup(mac_manager)

        assert _key_item(block_real_keychain, profile) == OTHER_KEY
        assert (profile / ".credentials.json").read_text() == OAUTH_JSON
        assert _oauth_item_key(profile) in block_real_keychain.data
        assert not session_mod.is_session_stale(profile)

    def test_in_session_claude_ai_login_is_cleared_on_the_next_setup(
        self, any_manager, fake_status, block_real_keychain
    ):
        _setup(any_manager)
        profile = _profile(any_manager)
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        if Platform.detect() == Platform.MACOS:
            block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        cfg = _profile_config(any_manager)
        cfg["oauthAccount"] = {"emailAddress": "login@example.com"}
        (profile / ".claude.json").write_text(json.dumps(cfg))

        _setup(any_manager)

        assert not (profile / ".credentials.json").exists()
        assert _oauth_item_key(profile) not in block_real_keychain.data
        assert _profile_config(any_manager)["oauthAccount"]["emailAddress"] == _email(
            any_manager
        )


class TestApiKeyValidation:
    def _assert_left_in_place(self, mgr):
        profile = _profile(mgr)
        assert profile.is_dir()
        assert session_mod.profile_api_key_state(profile, API_KEY) == "current"

    def test_status_without_email_is_accepted(self, any_manager, fake_status):
        fake_status.omit_email = True
        _setup(any_manager)

    def test_other_email_fails_and_leaves_the_profile(self, any_manager, fake_status):
        fake_status.email_override = "someone@else.example"
        with pytest.raises(SessionError, match="failed validation") as exc:
            _setup(any_manager)
        assert "authMethod=api_key, apiKeySource=/login managed key" in str(exc.value)
        assert "cswap may need an update" in str(exc.value)
        self._assert_left_in_place(any_manager)

    def test_api_key_helper_hint(self, any_manager, fake_status):
        fake_status.helper = True
        with pytest.raises(SessionError, match="apiKeyHelper setting outranks") as exc:
            _setup(any_manager)
        assert "--no-share" in str(exc.value)
        self._assert_left_in_place(any_manager)

    def test_third_party_hint(self, any_manager, fake_status):
        fake_status.third_party = True
        with pytest.raises(SessionError, match="third-party provider"):
            _setup(any_manager)
        self._assert_left_in_place(any_manager)

    def test_claude_ai_login_left_behind_hint(self, any_manager, fake_status):
        fake_status.oauth_left_behind = True
        with pytest.raises(SessionError, match="failed validation") as exc:
            _setup(any_manager)
        assert "claude.ai login left in the profile outranks the key" in str(
            exc.value
        )
        assert "cswap may need an update" not in str(exc.value)
        self._assert_left_in_place(any_manager)

    def test_logged_out_probe_reports_not_logged_in(self, any_manager, fake_status):
        fake_status.force_logged_out = True
        with pytest.raises(SessionError, match="reports not logged in for it"):
            _setup(any_manager)
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_after_seed_proceeds(self, any_manager, fake_status):
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)
        _setup(any_manager)
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_with_drifted_identity_raises_and_leaves_the_profile(
        self, any_manager, fake_status, monkeypatch
    ):
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)
        monkeypatch.setattr(session_mod, "session_identity_drifted", lambda *a: True)
        with pytest.raises(SessionError, match="could not be verified") as exc:
            _setup(any_manager)
        assert "profile is left in place" in str(exc.value)
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_does_not_reuse_a_profile_that_holds_a_claude_ai_login(
        self, any_manager, fake_status, block_real_keychain
    ):
        """The profile holds a claude.ai login while its recorded identity
        is still the account's, so the identity alone cannot vouch for the
        profile when the probe does not answer. With nothing running in it,
        the login is taken out and the launch goes ahead on the key."""
        _setup(any_manager)
        profile = _profile(any_manager)
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        if Platform.detect() == Platform.MACOS:
            block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)

        _setup(any_manager)

        assert not (profile / ".credentials.json").exists()
        assert _oauth_item_key(profile) not in block_real_keychain.data
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_with_a_claude_ai_login_under_a_live_session_raises(
        self, any_manager, fake_status, block_real_keychain
    ):
        """A running session keeps the login from being taken out, so
        nothing vouches for the profile and nothing is launched."""
        _setup(any_manager)
        profile = _profile(any_manager)
        (profile / ".credentials.json").write_text(OAUTH_JSON)
        if Platform.detect() == Platform.MACOS:
            block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        _make_live(profile)
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)

        with pytest.raises(SessionError, match="could not be verified"):
            _setup(any_manager)

        assert (profile / ".credentials.json").read_text() == OAUTH_JSON
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_with_a_claude_ai_login_the_keychain_keeps_raises(
        self, mac_manager, fake_status, block_real_keychain, monkeypatch
    ):
        """The seed could not remove the login's Keychain item, so the
        profile still holds the login and nothing is launched."""
        _setup(mac_manager)
        profile = _profile(mac_manager)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        real_delete = macos_keychain.delete_password
        login_service = session_mod.keychain_service_name(profile)

        def locked(service, account, *a, **k):
            if service == login_service:
                raise macos_keychain.KeychainError("locked")
            return real_delete(service, account, *a, **k)

        monkeypatch.setattr(macos_keychain, "delete_password", locked)
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)

        with pytest.raises(SessionError, match="could not be verified"):
            _setup(mac_manager)

        assert block_real_keychain.data[_oauth_item_key(profile)] == OAUTH_JSON
        self._assert_left_in_place(mac_manager)

    def test_probe_timeout_reuses_a_profile_that_holds_no_login(
        self, any_manager, fake_status, monkeypatch
    ):
        _setup(any_manager)
        probes = fake_status.calls
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)

        def seeded_again(*a, **k):
            raise AssertionError("a reused profile is not seeded again")

        monkeypatch.setattr(SessionManager, "_seed_api_key_profile", seeded_again)
        _setup(any_manager)

        # One probe, on the path without the lock.
        assert fake_status.calls == probes + 1
        self._assert_left_in_place(any_manager)

    def test_probe_timeout_reuses_a_profile_whose_login_was_emptied(
        self, any_manager, fake_status, block_real_keychain
    ):
        _setup(any_manager)
        profile = _profile(any_manager)
        emptied = json.dumps(
            {"claudeAiOauth": {"accessToken": "", "refreshToken": ""}}
        )
        (profile / ".credentials.json").write_text(emptied)
        fake_status.raises = subprocess.TimeoutExpired("claude", 10)

        _setup(any_manager)

        assert (profile / ".credentials.json").read_text() == emptied

    def test_a_profile_that_does_not_hold_the_key_after_setup_is_refused(
        self, any_manager, fake_status, monkeypatch
    ):
        monkeypatch.setattr(
            SessionManager, "_seed_api_key_profile", lambda *a, **k: None
        )
        with pytest.raises(
            SessionError, match="does not hold the stored key after setup"
        ) as exc:
            _setup(any_manager)
        assert "--debug" in str(exc.value)
        assert API_KEY not in str(exc.value)

    def test_an_unreadable_keychain_after_setup_is_not_reported_as_a_missing_key(
        self, mac_manager, fake_status, monkeypatch
    ):
        real_get = macos_keychain.get_password
        key_service = session_mod.managed_key_service_name(_profile(mac_manager))
        written = []
        real_set = macos_keychain.set_password

        def tracking_set(*a, **k):
            written.append(True)
            return real_set(*a, **k)

        def locked_after_write(service, account, *a, **k):
            if service == key_service and written:
                raise macos_keychain.KeychainError("locked")
            return real_get(service, account, *a, **k)

        monkeypatch.setattr(macos_keychain, "set_password", tracking_set)
        monkeypatch.setattr(macos_keychain, "get_password", locked_after_write)
        with pytest.raises(SessionError, match="Keychain could not be read") as exc:
            _setup(mac_manager)
        assert "does not hold" not in str(exc.value)
        assert API_KEY not in str(exc.value)

    def test_env_key_source_fails_validation(self, any_manager, fake_status):
        fake_status.key_source = "ANTHROPIC_API_KEY"
        with pytest.raises(SessionError, match="failed validation") as exc:
            _setup(any_manager)
        assert "apiKeySource=ANTHROPIC_API_KEY" in str(exc.value)
        self._assert_left_in_place(any_manager)

    def test_unspawnable_claude_raises_and_leaves_the_profile(
        self, any_manager, fake_status
    ):
        fake_status.raises = FileNotFoundError("claude")
        with pytest.raises(SessionError, match="could not be verified"):
            _setup(any_manager)
        self._assert_left_in_place(any_manager)


@pytest.fixture
def capture_exec(monkeypatch):
    def fake_exec(self, claude_bin, claude_args, env):
        raise _ExecCalled(claude_bin, [claude_bin, *claude_args], env)

    monkeypatch.setattr(SessionManager, "_exec", fake_exec)
    monkeypatch.setattr(session_mod.shutil, "which", lambda n: f"/fake/bin/{n}")


class TestApiKeyRun:
    def test_default_login_still_gets_its_own_profile(
        self, any_manager, fake_status, capture_exec, monkeypatch, capsys
    ):
        monkeypatch.setattr(
            any_manager.switcher,
            "_get_current_account",
            lambda: (_email(any_manager), ""),
        )
        monkeypatch.setattr(any_manager, "_default_login_signed_out", lambda: False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-from-the-env")
        with pytest.raises(_ExecCalled) as exc:
            any_manager.run("2", [], share=False, share_history=False, require_session=True)
        assert exc.value.env["CLAUDE_CONFIG_DIR"] == str(_profile(any_manager))
        assert "ANTHROPIC_API_KEY" not in exc.value.env
        assert "[session mode, API key]" in capsys.readouterr().out

    @pytest.mark.parametrize("empty", [False, True])
    def test_credential_store_override_dropped_from_session_env(
        self, any_manager, fake_status, capture_exec, monkeypatch, tmp_path, capsys, empty
    ):
        # Defined is what counts: an empty value selects the default login's
        # store, a path names another one.
        value = "" if empty else str(tmp_path / "another-store")
        monkeypatch.setenv("CLAUDE_SECURESTORAGE_CONFIG_DIR", value)
        with pytest.raises(_ExecCalled) as exc:
            any_manager.run("2", [], share=False, share_history=False)

        # `cswap run 2` means the key in account 2's own profile, for the
        # launch and for every probe that validated the profile before it.
        profile = _profile(any_manager)
        assert exc.value.env["CLAUDE_CONFIG_DIR"] == str(profile)
        assert "CLAUDE_SECURESTORAGE_CONFIG_DIR" not in exc.value.env
        assert fake_status.envs
        assert not [
            env for env in fake_status.envs if "CLAUDE_SECURESTORAGE_CONFIG_DIR" in env
        ]
        assert session_mod.profile_api_key_state(profile, API_KEY) == "current"
        out = capsys.readouterr().out
        assert "Ignoring CLAUDE_SECURESTORAGE_CONFIG_DIR" in out
        assert "[session mode, API key]" in out
        # Only the child's environment changes: cswap's own reads of the
        # default login still follow the variable.
        assert os.environ["CLAUDE_SECURESTORAGE_CONFIG_DIR"] == value

    @pytest.mark.parametrize("preset", [False, True])
    def test_the_default_login_is_not_read(
        self, any_manager, fake_status, capture_exec, monkeypatch, capsys, tmp_path, preset
    ):
        """An API-key account has no same-account fast path, so its launch
        reads neither the account the default profile's config names nor the
        login that profile holds, whether or not CLAUDE_CONFIG_DIR is set."""

        def read(*a, **k):
            raise AssertionError("the default login was read")

        for name in (
            "_default_login_identity",
            "_default_login_account",
            "_default_login_signed_out",
        ):
            monkeypatch.setattr(any_manager, name, read)
        monkeypatch.setattr(any_manager.switcher, "_get_current_account", read)
        other_profile = tmp_path / "another-profile"
        if preset:
            monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(other_profile))

        with pytest.raises(_ExecCalled) as exc:
            any_manager.run("2", [], share=False, share_history=False)

        assert exc.value.env["CLAUDE_CONFIG_DIR"] == str(_profile(any_manager))
        out = capsys.readouterr().out
        assert "[session mode, API key]" in out
        assert ("CLAUDE_CONFIG_DIR is already set" in out) is preset


# What a launch that found another account under its slot tells the user.
RETRY = "run the command again"

OAUTH_SLOT = "1"
EMPTY_SLOT = "3"


def _swap(mgr: SessionManager) -> None:
    """`cswap swap 1 2`: slot 2 comes to hold the OAuth account."""
    mgr.switcher.swap_accounts(OAUTH_SLOT, "2")


def _move(mgr: SessionManager) -> None:
    """`cswap move 2 3`: slot 2 comes to hold no account."""
    mgr.switcher.move_account("2", EMPTY_SLOT)


def _remove(mgr: SessionManager) -> None:
    """`cswap remove 2`: slot 2 comes to hold no account, and the key is gone."""
    mgr.switcher.remove_account("2", assume_yes=True)


# Each way another terminal renumbers slot 2, with the slot the API-key
# account is in afterwards.
RENUMBERINGS = [
    pytest.param(_swap, OAUTH_SLOT, id="swap"),
    pytest.param(_move, EMPTY_SLOT, id="move"),
]


def _lands_after(monkeypatch, target, name: str, change, mgr) -> None:
    """Let ``change`` land right after the first ``target.name`` returned."""
    real = getattr(target, name)
    pending = [change]

    def then_change(*args, **kwargs):
        result = real(*args, **kwargs)
        while pending:
            pending.pop()(mgr)
        return result

    monkeypatch.setattr(target, name, then_change)


def _profile_items(store) -> list[str]:
    """Keychain services of the items a Claude Code profile keeps: a session
    profile's API key or login."""
    return [service for service, _ in store.data if service.startswith("Claude Code-")]


class TestApiKeyLaunchKeepsToTheAccountItResolved:
    """An API-key launch settles on one account like any other launch.

    `cswap swap` and `cswap move` renumber slots, and the stored key and the
    profile path are both keyed by the slot number. Each test lets slot 2
    change at one point of a launch that reads it more than once."""

    @pytest.fixture
    def manager(self, any_manager) -> SessionManager:
        """The API-key account in slot 2 beside an OAuth account in slot 1."""
        _oauth_slot(any_manager)
        return any_manager

    @pytest.mark.parametrize("renumber, _new_slot", RENUMBERINGS)
    def test_slot_renumbered_between_run_and_setup_session(
        self,
        manager,
        fake_status,
        capture_exec,
        block_real_keychain,
        monkeypatch,
        renumber,
        _new_slot,
    ):
        email = _email(manager)
        _lands_after(monkeypatch, manager.switcher, "resolve_account", renumber, manager)

        # SessionError, not _ExecCalled: nothing may launch.
        with pytest.raises(SessionError, match=RETRY) as exc:
            manager.run("2", [], share=False, share_history=False)

        assert email in str(exc.value)
        assert not (manager.switcher.backup_dir / "sessions").exists()
        assert _profile_items(block_real_keychain) == []

    @pytest.mark.parametrize("renumber, new_slot", RENUMBERINGS)
    def test_an_email_follows_its_account_to_the_new_slot(
        self,
        manager,
        fake_status,
        capture_exec,
        monkeypatch,
        capsys,
        renumber,
        new_slot,
    ):
        """An email names the account, so the renumbering changes only the
        slot number. The launch is still an API-key one: the kind is the
        account's, and slot 2 holds an OAuth account or nothing by then."""
        email = _email(manager)
        _lands_after(monkeypatch, manager.switcher, "resolve_account", renumber, manager)

        with pytest.raises(_ExecCalled) as exc:
            manager.run(email, [], share=False, share_history=False)

        profile = session_mod.session_dir_for(
            manager.switcher.backup_dir, new_slot, email
        )
        assert exc.value.env["CLAUDE_CONFIG_DIR"] == str(profile)
        assert session_mod.profile_api_key_state(profile, API_KEY) == "current"
        out = capsys.readouterr().out
        assert f"Account-{new_slot} ({email})" in out
        assert "[session mode, API key]" in out

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(_swap, id="swap"),
            pytest.param(_move, id="move"),
            pytest.param(_remove, id="remove"),
        ],
    )
    def test_slot_changed_before_the_stored_key_is_read(
        self, manager, fake_status, block_real_keychain, monkeypatch, change
    ):
        """setup_session resolved the account and found it to be an API-key
        one. Slot 2 then holds no key under its email any more, which reads
        like a key that needs registering again. The account is fine, the
        slot is not its."""
        _lands_after(monkeypatch, manager.switcher, "is_api_key_account", change, manager)

        with pytest.raises(SessionError, match=RETRY) as exc:
            _setup(manager)

        assert "add-token" not in str(exc.value)
        assert not (manager.switcher.backup_dir / "sessions").exists()
        assert _profile_items(block_real_keychain) == []

    @pytest.mark.parametrize("renumber, _new_slot", RENUMBERINGS)
    def test_slot_renumbered_before_the_bootstrap_lock(
        self,
        manager,
        fake_status,
        capture_exec,
        block_real_keychain,
        monkeypatch,
        renumber,
        _new_slot,
    ):
        """The key was read and the profile found not to hold it yet. The
        renumbering lands before the lock under which it would be seeded."""
        _lands_after(monkeypatch, session_mod, "profile_api_key_state", renumber, manager)

        with pytest.raises(SessionError, match=RETRY) as exc:
            manager.run("2", [], share=False, share_history=False)

        assert "add-token" not in str(exc.value)
        assert not (manager.switcher.backup_dir / "sessions").exists()
        assert _profile_items(block_real_keychain) == []

    @pytest.mark.parametrize("renumber, new_slot", RENUMBERINGS)
    def test_slot_renumbered_under_the_reuse_check(
        self,
        manager,
        fake_status,
        capture_exec,
        monkeypatch,
        renumber,
        new_slot,
    ):
        """The profile exists and passes, so the launch takes the path
        without the lock. The renumbering moves the profile to the account's
        new slot right after the probe accepted it, and the path the launch
        was about to hand to claude is no profile any more."""
        _setup(manager)
        email = _email(manager)
        reused = _profile(manager)
        probes = fake_status.calls
        _lands_after(monkeypatch, manager, "_session_validity", renumber, manager)

        with pytest.raises(SessionError, match=RETRY):
            manager.run("2", [], share=False, share_history=False)

        # One probe, on the path without the lock, and nothing put back at
        # the path the profile left.
        assert fake_status.calls == probes + 1
        assert not reused.exists()
        assert session_mod.session_dir_for(
            manager.switcher.backup_dir, new_slot, email
        ).is_dir()

    def test_expected_identity_that_matches_launches(
        self, manager, fake_status, capture_exec
    ):
        with pytest.raises(_ExecCalled) as exc:
            manager.run(
                "2",
                [],
                share=False,
                share_history=False,
                expected_identity=(_email(manager), ""),
            )

        assert exc.value.env["CLAUDE_CONFIG_DIR"] == str(_profile(manager))

    def test_setup_session_refuses_another_identity(
        self, manager, fake_status, block_real_keychain
    ):
        with pytest.raises(SessionError, match=RETRY):
            manager.setup_session(
                "2",
                share=False,
                share_history=False,
                expected_identity=("someone@else.example", ""),
            )

        assert not _profile(manager).exists()
        assert _profile_items(block_real_keychain) == []


# ---------------------------------------------------------------------------
# Switcher: invalidation, drift guard, switch guard, relocation, cleanup
# ---------------------------------------------------------------------------

NEWER_OAUTH = json.dumps(
    {
        "claudeAiOauth": {
            "accessToken": "sk-ant-oat01-newer",
            "refreshToken": "sk-ant-ort01-newer",
            "expiresAt": 9999999999000,
        }
    }
)


def _oauth_slot(mgr: SessionManager) -> None:
    """Add an OAuth setup-token account as slot 1 beside the API-key slot 2."""
    mgr.switcher.add_account_from_token(SETUP_TOKEN, slot=1)


def _oauth_profile(mgr: SessionManager) -> Path:
    s = mgr.switcher
    return session_mod.session_dir_for(s.backup_dir, "1", s.account_email("1"))


def _stored_credential(mgr: SessionManager) -> str:
    return mgr.switcher.read_account_credentials("2", _email(mgr))


def _plant_login_in_profile(mgr: SessionManager, store) -> Path:
    """An in-session claude.ai /login: a newer-looking OAuth credential and an
    `oauthAccount` carrying the slot's own email."""
    profile = _profile(mgr)
    (profile / ".credentials.json").write_text(NEWER_OAUTH)
    if Platform.detect() == Platform.MACOS:
        store.data[_oauth_item_key(profile)] = NEWER_OAUTH
    cfg = _profile_config(mgr)
    cfg["oauthAccount"] = {"emailAddress": _email(mgr), "accountUuid": "u"}
    (profile / ".claude.json").write_text(json.dumps(cfg))
    return profile


class TestInvalidationOfAnApiKeyProfile:
    def test_removes_the_key_and_both_items_but_keeps_history(
        self, mac_manager, fake_status, block_real_keychain
    ):
        _setup(mac_manager)
        profile = _profile(mac_manager)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        cfg = _profile_config(mac_manager)
        cfg.update({"primaryApiKey": API_KEY, "projects": {"/x": {}}})
        (profile / ".claude.json").write_text(json.dumps(cfg))

        mac_manager.switcher._invalidate_session_credentials("2", _email(mac_manager))

        kept = _profile_config(mac_manager)
        assert "primaryApiKey" not in kept and kept["projects"] == {"/x": {}}
        assert _key_item(block_real_keychain, profile) is None
        assert _oauth_item_key(profile) not in block_real_keychain.data

    def test_linux_removes_primary_api_key(self, linux_manager, fake_status):
        _setup(linux_manager)
        linux_manager.switcher._invalidate_session_credentials(
            "2", _email(linux_manager)
        )
        assert "primaryApiKey" not in _profile_config(linux_manager)
        assert session_mod.profile_api_key_state(_profile(linux_manager), API_KEY) == "differs"

    def test_takes_no_config_lock_without_a_primary_api_key(
        self, mac_manager, fake_status, monkeypatch
    ):
        _setup(mac_manager)

        def boom(*a, **k):
            raise AssertionError("config lock taken")

        monkeypatch.setattr(session_mod, "proper_lockfile", boom)
        mac_manager.switcher._invalidate_session_credentials("2", _email(mac_manager))

    def test_raises_nothing_when_the_config_is_missing_or_locked(
        self, linux_manager, fake_status, monkeypatch
    ):
        _setup(linux_manager)
        switcher = linux_manager.switcher
        profile = _profile(linux_manager)

        def timeout(*a, **k):
            raise ClaudeCodeLockTimeout("busy")

        monkeypatch.setattr(session_mod, "proper_lockfile", timeout)
        switcher._invalidate_session_credentials("2", _email(linux_manager))
        assert _profile_config(linux_manager)["primaryApiKey"] == API_KEY

        (profile / ".claude.json").unlink()
        switcher._invalidate_session_credentials("2", _email(linux_manager))


class TestSessionProfileAheadIgnoresApiKeySlots:
    def test_an_in_session_login_is_not_a_newer_generation(
        self, mac_manager, fake_status, block_real_keychain
    ):
        _setup(mac_manager)
        _plant_login_in_profile(mac_manager, block_real_keychain)
        assert (
            mac_manager.switcher._session_profile_ahead("2", _email(mac_manager), "")
            is None
        )

    @pytest.mark.parametrize("op", ["switch", "swap", "move"])
    def test_switch_swap_and_move_leave_the_stored_key_alone(
        self, mac_manager, fake_status, block_real_keychain, op
    ):
        _oauth_slot(mac_manager)
        _setup(mac_manager)
        _plant_login_in_profile(mac_manager, block_real_keychain)
        s = mac_manager.switcher
        email = _email(mac_manager)

        if op == "switch":
            s.switch_to("2")
            s.switch_to("1")
            s.switch_to("2")
            slot = "2"
        elif op == "swap":
            s.swap_accounts("1", "2")
            slot = "1"
        else:
            s.move_account("2", "3")
            slot = "3"

        assert s.read_account_credentials(slot, email) == API_KEY


class TestSwitchGuardForApiKeyTargets:
    def test_a_live_session_neither_warns_nor_refuses(
        self, mac_manager, fake_status, capsys
    ):
        _setup(mac_manager)
        _make_live(_profile(mac_manager))

        mac_manager.switcher.switch_to("2")

        assert "go stale" not in capsys.readouterr().out

    def test_an_oauth_slot_with_a_live_session_still_warns(
        self, mac_manager, fake_status, capsys
    ):
        _oauth_slot(mac_manager)
        profile = _oauth_profile(mac_manager)
        profile.mkdir(parents=True)
        _make_live(profile)

        mac_manager.switcher.switch_to("1")

        assert "go stale" in capsys.readouterr().out


class TestApiKeyProfilesAreCleanedUp:
    def test_remove_account_leaves_neither_item(
        self, mac_manager, fake_status, block_real_keychain
    ):
        _setup(mac_manager)
        profile = _profile(mac_manager)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON

        mac_manager.switcher.remove_account("2", assume_yes=True)

        assert not profile.exists()
        assert _key_item(block_real_keychain, profile) is None
        assert _oauth_item_key(profile) not in block_real_keychain.data

    def test_purge_leaves_neither_item(
        self, mac_manager, fake_status, block_real_keychain, monkeypatch
    ):
        _setup(mac_manager)
        profile = _profile(mac_manager)
        block_real_keychain.data[_oauth_item_key(profile)] = OAUTH_JSON
        monkeypatch.setattr("builtins.input", lambda *a: "y")

        mac_manager.switcher.purge()

        assert _key_item(block_real_keychain, profile) is None
        assert _oauth_item_key(profile) not in block_real_keychain.data

    @pytest.mark.parametrize("op", ["move", "swap"])
    def test_relocation_clears_the_old_path_and_the_next_setup_seeds_the_new_one(
        self, mac_manager, fake_status, block_real_keychain, op
    ):
        _oauth_slot(mac_manager)
        _setup(mac_manager)
        old = _profile(mac_manager)
        email = _email(mac_manager)
        s = mac_manager.switcher

        if op == "move":
            s.move_account("2", "3")
            new_num = "3"
        else:
            s.swap_accounts("1", "2")
            new_num = "1"

        assert _key_item(block_real_keychain, old) is None
        new = session_mod.session_dir_for(s.backup_dir, new_num, email)
        mac_manager.setup_session(new_num, share=False, share_history=False)
        assert _key_item(block_real_keychain, new) == API_KEY


# ---------------------------------------------------------------------------
# Export / import of raw keys
# ---------------------------------------------------------------------------


class TestExportImport:
    @pytest.mark.parametrize("key", [API_KEY, PERSONAL_KEY])
    def test_round_trip_preserves_key_and_kind(self, tmp_path: Path, key):
        src_home = tmp_path / "src"
        (src_home / ".claude").mkdir(parents=True)
        with _patched_home(src_home):
            src = _linux_switcher()
            src.add_account_from_token(key, slot=1)
            out = tmp_path / "b.cswap"
            export_accounts(src, str(out))
            payload = json.loads(out.read_text(encoding="utf-8"))
            # exported as a raw string, tagged api_key — not a JSON object.
            assert payload["accounts"][0]["credentials"] == key
            assert payload["accounts"][0]["kind"] == "api_key"

        dst_home = tmp_path / "dst"
        (dst_home / ".claude").mkdir(parents=True)
        with _patched_home(dst_home):
            dst = _linux_switcher()
            import_accounts(dst, str(out))
            assert dst._account_kind("1") == "api_key"
            assert dst._read_account_credentials("1", "api-key-1@token.local") == key


class _patched_home:
    """Redirect HOME/Path.home() to ``home`` for export/import on two homes."""

    def __init__(self, home: Path):
        self.home = home
        self._patches: list = []

    def __enter__(self):
        import os
        from unittest.mock import patch

        self._patches = [
            patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home)}),
            patch("pathlib.Path.home", return_value=self.home),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


class TestAnUnreadableGlobalConfigIsNotAnEmptyOne:
    """``~/.claude.json`` carries the user's whole Claude Code state.

    ``_read_global_config`` answers ``None`` for two different facts — the file
    is ABSENT, and the file is THERE but cannot be parsed. ``or {}`` at the
    write collapses them, and the atomic replace then writes that ``{}`` over
    a file it never read. Absent is a genuine empty start; unreadable is the
    same value/None conflation this branch exists to close, on the highest-
    value file in the install.
    """

    def test_a_torn_config_is_not_overwritten_with_an_empty_one(
        self, temp_home: Path
    ):
        """A crash mid-write leaves valid-prefix JSON. It must not be erased.

        No keychain and no patched reader — a truncated file is what the OS
        leaves behind, and it is the whole premise. Asserts on the keys the
        user would LOSE rather than on the exception type: the point is the
        data, and a refusal that still wrote ``{}`` would pass a type check.
        """
        s = _linux_switcher()
        cfg = get_global_config_path()
        real = {
            "oauthAccount": {"emailAddress": "me@example.com"},
            "projects": {"/a": {"allowedTools": []}},
            "mcpServers": {"x": {"command": "y"}},
        }
        cfg.write_text(json.dumps(real, indent=2)[:-12], encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            json.loads(cfg.read_text(encoding="utf-8"))

        with pytest.raises(CredentialWriteError):
            s._store._update_global_config(
                lambda d: d.__setitem__("primaryApiKey", API_KEY)
            )

        assert cfg.read_text(encoding="utf-8") == json.dumps(real, indent=2)[:-12], (
            "the torn file was rewritten; the user's config is gone"
        )

    def test_an_absent_config_still_writes(self, temp_home: Path):
        """The other half of the same predicate: absent is a real empty start.

        Without this, the refusal above would be indistinguishable from
        breaking first-run: a box with no ``~/.claude.json`` must still be
        able to record a key.
        """
        s = _linux_switcher()
        cfg = get_global_config_path()
        if cfg.exists():
            cfg.unlink()

        s._store._update_global_config(
            lambda d: d.__setitem__("primaryApiKey", API_KEY)
        )
        assert json.loads(cfg.read_text(encoding="utf-8"))["primaryApiKey"] == API_KEY

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0,
        reason="needs POSIX permission semantics (non-root)",
    )
    def test_clear_managed_key_does_not_silently_skip_on_unreadable_config(
        self, temp_home: Path, caplog
    ):
        """I-2: ``_clear_managed_key`` reads through the plain (non-strict)
        ``_read_global_config``, which collapses ABSENT and UNREADABLE into
        the same ``None``. ``if cfg is not None and cfg.get("primaryApiKey")
        is not None:`` then treats an unreadable config exactly like one
        that never had a key -- it skips the clear AND returns normally, so
        the caller (``_write_credentials``, on an OAuth activation) sees no
        error. A stale ``primaryApiKey`` survives in a file that becomes
        readable again moments later, and Claude Code authenticates with a
        live cross-account key that bills per token while it lies.

        The fix must not raise (this stays best-effort, matching the
        Keychain-delete arm two lines above), but it must not look
        IDENTICAL in the logs to "there was no key to clear" either.
        """
        import logging

        s = _linux_switcher()
        cfg = get_global_config_path()
        cfg.write_text(json.dumps({"primaryApiKey": API_KEY}), encoding="utf-8")
        cfg.chmod(0o000)
        try:
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="claude-swap"):
                s._store._clear_managed_key()  # must not raise
        finally:
            cfg.chmod(0o600)

        assert json.loads(cfg.read_text(encoding="utf-8"))["primaryApiKey"] == API_KEY, (
            "premise: the unreadable config's primaryApiKey must survive "
            "untouched (never overwrite a file we could not read)"
        )
        assert any(
            "unreadable" in r.message.lower() or "could not be read" in r.message.lower()
            for r in caplog.records
        ), (
            "DEFECT: an unreadable global config at clear-time produced no "
            "warning distinguishing it from a genuinely keyless profile -- "
            "the caller cannot tell 'nothing to clear' from 'could not check'"
        )

    def test_clear_managed_key_control_absent_config_is_a_true_no_op(
        self, temp_home: Path, caplog
    ):
        """CONTROL (opposite direction): a genuinely absent config must stay
        a silent no-op -- no warning, no config file materialized."""
        import logging

        s = _linux_switcher()
        cfg = get_global_config_path()
        if cfg.exists():
            cfg.unlink()

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="claude-swap"):
            s._store._clear_managed_key()

        assert not cfg.exists(), "a genuinely absent config must not be created"
        assert not any(
            "unreadable" in r.message.lower() or "could not be read" in r.message.lower()
            for r in caplog.records
        ), "CONTROL FAILED: a genuinely absent config must not warn"


class TestATornConfigSurvivesAnOrdinarySwitch:
    """The write path was guarded; the READ path one function over was not.

    `_update_global_config` now refuses on an unreadable config. The switch
    itself reads `~/.claude.json` through `_read_json`, which answers None for
    ABSENT and for TORN alike — so the `if existing_config:` splice falls to
    its else branch and writes the 1-key backup config over the user's whole
    file, reporting `switched: True`.

    Strictly worse than the bug the refusal closed: it needs no API-key slot,
    it is what a plain `cswap switch` does, and the success line is what makes
    it invisible.
    """

    def test_a_plain_switch_does_not_flatten_a_torn_config(
        self, temp_home: Path
    ):
        """Asserts on the KEYS the user keeps, not on the exception.

        A refusal that still truncated the file would satisfy `pytest.raises`;
        only the surviving keys answer the question the user cares about.
        """
        s = _linux_switcher()
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            s._write_account_credentials(str(num), email, OAUTH_JSON)
            s._write_account_config(str(num), email, json.dumps({
                "oauthAccount": {"emailAddress": email,
                                 "accountUuid": f"uuid-{num}"}}))
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            data["accounts"][str(num)] = {
                "email": email, "uuid": f"uuid-{num}",
                "organizationUuid": "", "organizationName": "",
                "added": "2024-01-01T00:00:00Z",
            }
            if num not in data["sequence"]:
                data["sequence"].append(num)
        data["sequence"].sort()
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

        cfg = get_global_config_path()
        real = {
            "oauthAccount": {"emailAddress": "a@example.com",
                             "accountUuid": "uuid-1"},
            "projects": {"/work": {"allowedTools": []}},
            "mcpServers": {"x": {"command": "y"}},
            "userID": "uid-123",
        }
        cfg.write_text(json.dumps(real, indent=2)[:-14], encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            json.loads(cfg.read_text(encoding="utf-8"))

        torn_bytes = cfg.read_text(encoding="utf-8")
        s.switch_to("2", json_output=True)

        # The switch lands — upstream replaces a malformed config here on
        # purpose. What must not happen is the bytes being GONE.
        salvage = [
            p for p in cfg.parent.iterdir()
            if p.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert len(salvage) == 1, (
            f"no salvage copy beside {cfg}; the torn config was replaced and "
            "projects/mcpServers/userID are unrecoverable"
        )
        assert salvage[0].read_text(encoding="utf-8") == torn_bytes


    def test_config_torn_between_the_switch_start_and_step_4_survives(
        self, temp_home: Path
    ):
        """I1: the normal-switch branch's OWN re-read at step 4, not the
        pre-existing torn-at-the-start case above.

        A config that is ALREADY torn when the switch starts makes
        ``_get_current_account()`` return None, which routes the whole
        switch through the direct-activation branch (:6148-6165) — which
        already carries the ``is not None`` guard, the salvage copy, and the
        warning (see the class above). The branch this test targets is only
        reached when the config is READABLE at the start (so
        ``current_identity`` resolves and the normal branch is taken) and
        THEN tears before step 4's own re-read — e.g. a concurrent writer,
        or a crash mid-write racing the switch. Step 4 reads the file a
        SECOND time (``current_config_data = self._read_json(config_path)``
        at :6428) rather than reusing the earlier snapshot, so this window
        is real, not contrived.

        Before the fix this raised a raw
        ``'NoneType' object does not support item assignment`` (from
        ``current_config_data["oauthAccount"] = ...`` on a None) with no
        salvage copy — the user's torn config was gone for good, worse than
        the bug the direct-activation branch's guard already closed.
        """
        s = _linux_switcher()
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            s._write_account_credentials(str(num), email, OAUTH_JSON)
            s._write_account_config(str(num), email, json.dumps({
                "oauthAccount": {"emailAddress": email,
                                 "accountUuid": f"uuid-{num}"}}))
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            data["accounts"][str(num)] = {
                "email": email, "uuid": f"uuid-{num}",
                "organizationUuid": "", "organizationName": "",
                "added": "2024-01-01T00:00:00Z",
            }
            if num not in data["sequence"]:
                data["sequence"].append(num)
        data["sequence"].sort()
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

        cfg = get_global_config_path()
        real = {
            "oauthAccount": {"emailAddress": "a@example.com",
                             "accountUuid": "uuid-1"},
            "projects": {"/work": {"allowedTools": []}},
            "mcpServers": {"x": {"command": "y"}},
            "userID": "uid-123",
        }
        cfg.write_text(json.dumps(real), encoding="utf-8")
        get_credentials_path().parent.mkdir(parents=True, exist_ok=True)
        get_credentials_path().write_text(OAUTH_JSON, encoding="utf-8")

        # CONTROL: an ordinary switch with the config intact the whole way
        # through lands cleanly, with no salvage — proves the instrument
        # says "fine" on the healthy case, not just "broken" on the torn one.
        out_control = s.switch_to("2", json_output=True)
        assert out_control["switched"] is True
        assert out_control["warnings"] == []
        no_salvage = [
            p for p in cfg.parent.iterdir()
            if p.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert no_salvage == [], "control: a clean switch must not salvage"

        # Reset back to account 1's identity directly (bypassing another
        # switch, whose own reads would consume the patched call count
        # below), then reproduce the race: the config reads fine when
        # `_get_current_account()` resolves identity, and only tears by the
        # time step 4 re-reads it.
        real["oauthAccount"] = {"emailAddress": "a@example.com",
                                 "accountUuid": "uuid-1"}
        cfg.write_text(json.dumps(real), encoding="utf-8")
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

        orig_read_json = type(s)._read_json
        calls = {"n": 0}

        def read_json_that_tears_at_step_4(self, path, **kw):
            if path == cfg:
                calls["n"] += 1
                if calls["n"] == 4:
                    # Simulates the file being torn/unreadable at exactly
                    # this re-read — `_read_json` already answers None for
                    # both ABSENT and UNREADABLE, so returning None here
                    # reproduces the real failure mode without needing a
                    # second on-disk write mid-call.
                    return None
            return orig_read_json(self, path, **kw)

        with patch.object(
            type(s), "_read_json", read_json_that_tears_at_step_4
        ):
            out = s.switch_to("2", json_output=True)

        assert out["switched"] is True, (
            "the switch must still land — a torn config must not abort a "
            "switch that upstream would otherwise complete"
        )
        assert out["warnings"], (
            "no warning surfaced — the user is not told their config could "
            "not be parsed"
        )
        salvage = [
            p for p in cfg.parent.iterdir()
            if p.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert len(salvage) == 1, (
            f"no salvage copy beside {cfg} after step 4's own re-read saw a "
            "torn file — the user's config bytes are unrecoverable"
        )

    def test_valid_empty_config_at_step_4_is_spliced_not_salvaged(
        self, temp_home: Path
    ):
        """I1 sibling to M-2 (``test_a_valid_empty_config_is_spliced_not_
        called_unparseable`` in test_transfer.py, which covers the
        DIRECT-ACTIVATION branch only): the normal-switch branch's OWN
        ``is not None`` check at step 4 needs the same control.

        A valid but EMPTY ``{}`` config is readable and loses nothing by
        being spliced. Under a truthiness test it falls to the salvage
        branch, copies the file aside, and tells the user their config
        "could not be parsed" — wrong, since it parsed fine and was simply
        empty. This is the control in the OTHER direction from the torn-
        config test above: proves the guard says "fine, splice it" on a
        readable-but-empty file, not just "salvage" on a torn one.
        """
        s = _linux_switcher()
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            s._write_account_credentials(str(num), email, OAUTH_JSON)
            s._write_account_config(str(num), email, json.dumps({
                "oauthAccount": {"emailAddress": email,
                                 "accountUuid": f"uuid-{num}"}}))
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            data["accounts"][str(num)] = {
                "email": email, "uuid": f"uuid-{num}",
                "organizationUuid": "", "organizationName": "",
                "added": "2024-01-01T00:00:00Z",
            }
            if num not in data["sequence"]:
                data["sequence"].append(num)
        data["sequence"].sort()
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

        cfg = get_global_config_path()
        real = {"oauthAccount": {"emailAddress": "a@example.com",
                                  "accountUuid": "uuid-1"}}
        cfg.write_text(json.dumps(real), encoding="utf-8")
        get_credentials_path().parent.mkdir(parents=True, exist_ok=True)
        get_credentials_path().write_text(OAUTH_JSON, encoding="utf-8")

        orig_read_json = type(s)._read_json
        calls = {"n": 0}

        def read_json_empty_at_step_4(self, path, **kw):
            if path == cfg:
                calls["n"] += 1
                if calls["n"] == 4:
                    # A valid, empty, PARSED config — not a read failure.
                    return {}
            return orig_read_json(self, path, **kw)

        with patch.object(type(s), "_read_json", read_json_empty_at_step_4):
            out = s.switch_to("2", json_output=True)

        assert out["switched"] is True
        assert out["warnings"] == [], (
            "an empty-but-valid config triggered a salvage warning — "
            "it was never unreadable"
        )
        salvage = [
            p for p in cfg.parent.iterdir()
            if p.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert salvage == [], (
            "a valid empty {} config was salvaged and reported as "
            "unparseable — is-not-None was tested as truthiness"
        )
        assert json.loads(cfg.read_text(encoding="utf-8"))["oauthAccount"][
            "emailAddress"
        ] == "b@example.com"

    def test_a_failed_salvage_aborts_instead_of_flattening_the_config(
        self, temp_home: Path
    ):
        """M-1: the abort is the salvage's whole license to proceed.

        `_salvage_unreadable` turns an OSError into SwitchError precisely so
        the switch stops before `_write_json` replaces the torn config. Its
        four sibling promises (mode, collision, name, visibility) each have a
        test; the abort did not. Swallowing it would replace the user's file
        with the 1-key backup config and still return `switched: True` — the
        exact invisible data loss the salvage exists to prevent, with the
        guard that prevents it deleted.
        """
        s = _linux_switcher()
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            s._write_account_credentials(str(num), email, OAUTH_JSON)
            s._write_account_config(str(num), email, json.dumps({
                "oauthAccount": {"emailAddress": email,
                                 "accountUuid": f"uuid-{num}"}}))
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            data["accounts"][str(num)] = {
                "email": email, "uuid": f"uuid-{num}",
                "organizationUuid": "", "organizationName": "",
                "added": "2024-01-01T00:00:00Z",
            }
            if num not in data["sequence"]:
                data["sequence"].append(num)
        data["sequence"].sort()
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

        cfg = get_global_config_path()
        real = {
            "oauthAccount": {"emailAddress": "a@example.com",
                             "accountUuid": "uuid-1"},
            "projects": {"/work": {"allowedTools": []}},
            "mcpServers": {"x": {"command": "y"}},
            "userID": "uid-123",
        }
        cfg.write_text(json.dumps(real, indent=2)[:-14], encoding="utf-8")
        torn_bytes = cfg.read_text(encoding="utf-8")

        # The salvage copy cannot be written (ENOSPC, a read-only dir, ...).
        def no_space(*_a, **_kw):
            raise OSError(28, "No space left on device")

        with patch("claude_swap.switcher.atomic_write_bytes", side_effect=no_space):
            with pytest.raises(SwitchError):
                s.switch_to("2", json_output=True)

        assert cfg.read_text(encoding="utf-8") == torn_bytes, (
            "the salvage failed and the switch replaced the config anyway — "
            "projects/mcpServers/userID are unrecoverable"
        )


class TestATornRosterDoesNotDestroyBackups:
    """`_get_sequence_data` answers None for ABSENT and for TORN alike.

    27 sites write the result back through `or {}`, so a torn `sequence.json`
    read as "no accounts" and the next write rebuilt the roster from nothing.
    """

    def test_add_account_refuses_instead_of_overwriting_a_live_backup(
        self, temp_home: Path
    ):
        """Measured: the backup was destroyed BEFORE the crash, not by it.

        `_get_next_account_number` collapsed to 1, `_write_account_credentials`
        landed at switcher.py:2934, and only THEN did `data["accounts"][num]`
        raise `TypeError` at :2941 — which `cli.py`'s `except
        ClaudeSwitchError` does not catch, so `--json` emitted no envelope.

            before  sha256:296e3
            raised  TypeError    is_ClaudeSwitchError=False
            after   sha256:6aabc

        Asserts the BACKUP survives, not the exception type: a refusal that
        still overwrote it would satisfy `pytest.raises` and lose the token.
        """
        s = _linux_switcher()
        s._write_account_credentials("1", "shared@example.com", OAUTH_JSON)
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        data["accounts"]["1"] = {
            "email": "shared@example.com", "uuid": "u1",
            "organizationUuid": "org-A", "organizationName": "A",
            "added": "2024-01-01T00:00:00Z",
        }
        data["sequence"] = [1]
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)
        before = s._read_account_credentials("1", "shared@example.com")
        assert before, "premise: slot 1 has a credential backup"

        s.sequence_file.write_text(
            s.sequence_file.read_text(encoding="utf-8")[:-12], encoding="utf-8"
        )
        with pytest.raises(json.JSONDecodeError):
            json.loads(s.sequence_file.read_text(encoding="utf-8"))

        # A live login for the SAME email under a different org — what makes
        # the collapsed slot number land on top of the resident one.
        get_credentials_path().parent.mkdir(parents=True, exist_ok=True)
        get_credentials_path().write_text(OAUTH_JSON, encoding="utf-8")
        get_global_config_path().write_text(json.dumps({
            "oauthAccount": {"emailAddress": "shared@example.com",
                             "accountUuid": "u2",
                             "organizationUuid": "org-B"},
        }), encoding="utf-8")

        with pytest.raises(ClaudeSwitchError):
            s.add_account()

        assert s._read_account_credentials("1", "shared@example.com") == before, (
            "slot 1's credential backup was overwritten before the failure; "
            "the torn roster read as an empty one"
        )


class TestTheSalvageKeepsItsPromise:
    """"The bytes survive and the user knows" — three ways it did not."""

    def _torn(self, s):
        cfg = get_global_config_path()
        real = {
            "oauthAccount": {"emailAddress": "a@example.com",
                             "accountUuid": "uuid-1"},
            "projects": {"/work": {"allowedTools": []}},
            "primaryApiKey": API_KEY,
        }
        cfg.write_text(json.dumps(real, indent=2)[:-14], encoding="utf-8")
        return cfg

    def _seed_two(self, s):
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            s._write_account_credentials(str(num), email, OAUTH_JSON)
            s._write_account_config(str(num), email, json.dumps({
                "oauthAccount": {"emailAddress": email,
                                 "accountUuid": f"uuid-{num}"}}))
        data = s._get_sequence_data() or {
            "activeAccountNumber": None, "lastUpdated": "",
            "sequence": [], "accounts": {},
        }
        for num, email in ((1, "a@example.com"), (2, "b@example.com")):
            data["accounts"][str(num)] = {
                "email": email, "uuid": f"uuid-{num}",
                "organizationUuid": "", "organizationName": "",
                "added": "2024-01-01T00:00:00Z",
            }
            if num not in data["sequence"]:
                data["sequence"].append(num)
        data["sequence"].sort()
        data["activeAccountNumber"] = 1
        s._write_json(s.sequence_file, data)

    @pytest.mark.skipif(
        sys.platform == "win32", reason="File permissions work differently on Windows"
    )
    def test_the_salvage_does_not_widen_the_config_mode(self, temp_home: Path):
        """`copy2` preserves the SOURCE mode, and the source is often 0644.

        Measured before this: the replacement got 0600 from `_write_json` while
        the salvage kept 0644 and held `primaryApiKey` — cswap created a
        world-readable copy of the user's secret. Asserts the MODE, because a
        salvage that exists and leaks is worse than none.

        POSIX only, matching the six sibling mode assertions in this suite
        (test_session, test_switcher, test_settings, test_transfer,
        test_swap_accounts, test_paths). `_salvage_unreadable` skips the chmod
        off POSIX for the same reason those skip the assertion: Windows has no
        mode bits to set, and CI reported the salvage at 0o666.
        """
        s = _linux_switcher()
        self._seed_two(s)
        cfg = self._torn(s)
        cfg.chmod(0o644)

        s.switch_to("2", json_output=True)

        salvage = [
            q for q in cfg.parent.iterdir()
            if q.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert len(salvage) == 1
        # The torn file is truncated mid-key, so the FULL key is not in it.
        # Match the prefix instead: what matters is that secret material is
        # present, not that it survived intact.
        assert "sk-ant-api03-" in salvage[0].read_text(encoding="utf-8"), (
            "premise: the salvage holds secret material"
        )
        assert salvage[0].stat().st_mode & 0o777 == 0o600, (
            f"salvage is {oct(salvage[0].stat().st_mode & 0o777)} — the secret "
            "is readable by anyone on the box"
        )

    def test_the_salvage_name_is_creatable_on_every_supported_platform(
        self, temp_home: Path
    ):
        """A salvage that cannot be CREATED saves nothing.

        `get_timestamp()` renders `2026-08-03T00:26:55Z`, and `:` is forbidden
        in a Windows filename. Measured on CI (run 30774451162, job
        test-windows): five tests died with `SwitchError: ... the salvage copy
        failed ([Errno 22] Invalid argument:
        '...\\.claude.json.unreadable-2026-08-03T00:25:49Z')`. The copy raised,
        the guard re-raised, and the switch ABORTED — so on Windows this branch
        turned "your config was replaced but a copy was kept" into "the switch
        will not run at all", which is strictly worse than the bug it fixes.

        Asserts the NAME, not that the copy succeeds: `:` is a perfectly good
        filename character on Linux, so a behavioural test is green here and
        red only on the platform nobody runs locally. The forbidden set is
        Windows', a superset of POSIX's — a name legal there is legal
        everywhere cswap runs.

        The codebase already had two answers and neither was reused:
        `credentials.py:1372`'s `.corrupt-{int(time.time())}` and
        `session.py:145`'s `slugify_email`. This asserts the property both
        satisfy, so a third format cannot be invented without a test noticing.
        """
        s = _linux_switcher()
        self._seed_two(s)
        cfg = self._torn(s)

        s.switch_to("2", json_output=True)

        salvage = [
            q for q in cfg.parent.iterdir()
            if q.name.startswith(f"{cfg.name}.unreadable-")
        ]
        assert len(salvage) == 1, "premise: a salvage was made"
        bad = set(salvage[0].name) & set('<>:"/\\|?*')
        assert not bad, (
            f"salvage name {salvage[0].name!r} holds {sorted(bad)}, which "
            "Windows refuses — the copy raises OSError and the switch aborts"
        )

    def test_a_second_failure_does_not_overwrite_the_first_salvage(
        self, temp_home: Path
    ):
        """`get_timestamp()` is second-resolution and `copy2` overwrites.

        Two failed switches inside one second left ONE file, so the FIRST
        user's data was unrecoverable — and a retry is exactly what a user does
        next. Both copies must survive.
        """
        s = _linux_switcher()
        self._seed_two(s)
        cfg = self._torn(s)
        first_bytes = cfg.read_text(encoding="utf-8")

        s.switch_to("2", json_output=True)
        cfg.write_text(json.dumps({"second": True})[:-2], encoding="utf-8")
        s.switch_to("1", json_output=True)

        salvage = sorted(
            q for q in cfg.parent.iterdir()
            if q.name.startswith(f"{cfg.name}.unreadable-")
        )
        assert len(salvage) == 2, (
            f"{len(salvage)} salvage file(s) — the retry overwrote the first"
        )
        assert any(
            q.read_text(encoding="utf-8") == first_bytes for q in salvage
        ), "the FIRST failure's bytes are gone"

    def test_human_mode_is_told_the_config_was_salvaged(
        self, temp_home: Path, capsys
    ):
        """`warnings_out` is rendered only by the JSON envelope.

        In human mode the user saw "Activated Account-2" and nothing else while
        `projects` was gone from the live config. Every other
        `warnings_out.append` in `_perform_switch` is paired with an
        `if emit_output: warning(msg)`.
        """
        s = _linux_switcher()
        self._seed_two(s)
        self._torn(s)

        s.switch_to("2")                      # human mode: json_output False
        out = capsys.readouterr()
        assert "could not be parsed" in (out.out + out.err), (
            f"stdout={out.out!r} stderr={out.err!r} — nothing told the user a "
            "copy was kept"
        )


class TestADeniedKeychainSurvivesAnUnreadableFallbackFile:
    """Keychain denied AND the fallback file unreadable is the MOST unreadable
    state there is, and it reported as a clean slot.

    ``_read_active_credentials`` returns ``ActiveCredentials(None, False,
    keychain_failed)`` on that path — ``degraded`` travels, but
    ``keychain_unavailable`` is hardcoded ``False``, so the sentinel says "no
    credentials" instead of "keychain unavailable" and the user is pointed at
    a re-login that cannot help.
    """

    def test_the_keychain_verdict_is_not_dropped_by_an_unreadable_file(
        self, temp_home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        s = _macos_switcher()
        store = s._store
        cred_file = get_credentials_path()
        cred_file.write_text(OAUTH_JSON, encoding="utf-8")

        monkeypatch.setattr(store, "_use_keychain", lambda: True)
        monkeypatch.setattr(
            store, "_read_active_oauth_keychain", lambda: (None, True)
        )
        monkeypatch.setattr(store, "_read_managed_key", lambda: "")

        def _boom(*a, **k):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "read_text", _boom)

        ac = store._read_active_credentials()
        assert ac.value is None
        assert ac.degraded is True
        assert ac.keychain_unavailable is True, (
            "the keychain WAS denied; an unreadable fallback cannot clear that"
        )
