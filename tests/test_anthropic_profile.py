"""Tests for Anthropic-profile slots (``claude_swap.anthropic_profile``).

Covers the module's own reads (config dir, name rule, active profile, login
state without tokens), ``cswap add --profile``, the ``cswap run`` launch
environment, the switch and rotation refusals, ``list`` and ``--json``
output, the ``cswap add`` guard against a capture with no login, export and
import of the record, and that ``remove`` leaves the Anthropic config dir
alone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from claude_swap import anthropic_profile
from claude_swap import session as session_mod
from claude_swap.cli import main
from claude_swap.exceptions import (
    ClaudeSwitchError,
    ConfigError,
    SessionError,
    SwitchError,
    ValidationError,
)
from claude_swap.json_output import USAGE_ANTHROPIC_PROFILE, usage_fields
from claude_swap.models import Platform
from claude_swap.paths import get_anthropic_config_dir
from claude_swap.session import SessionManager, session_dir_for
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.transfer import export_accounts, import_accounts
from tests.test_session import RETRY, _after_first_resolve, _profiles

PROFILE_LABEL = "mythos@anthropic-profile.local"
ACCESS = "sk-ant-oat01-profile-access-SECRET"
REFRESH = "sk-ant-ort01-profile-refresh-SECRET"
OAUTH_CREDS = json.dumps(
    {"claudeAiOauth": {"accessToken": "tok", "refreshToken": "rtok", "expiresAt": 9}}
)


def _write_profile(name: str = "mythos", **overrides) -> Path:
    """Write ``credentials/<name>.json`` the way Claude Code 2.1.332 does."""
    data = {
        "type": "oauth_token",
        "access_token": ACCESS,
        "refresh_token": REFRESH,
        "expires_at": 4102444800,  # 2100-01-01
        "scope": "user:inference",
        "organization_uuid": "org-console",
        "organization_name": "Console Org",
        "account_email": "person@example.com",
        "workspace_id": "wrk",
        "workspace_name": "Mythos",
    }
    data.update(overrides)
    path = get_anthropic_config_dir() / "credentials" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def switcher(temp_home: Path, monkeypatch) -> ClaudeAccountSwitcher:
    monkeypatch.setattr(Platform, "detect", classmethod(lambda cls: Platform.LINUX))
    s = ClaudeAccountSwitcher()
    s.platform = Platform.LINUX
    s._setup_directories()
    s._init_sequence_file()
    return s


def _seed_oauth_slot(s: ClaudeAccountSwitcher, num: str, email: str) -> None:
    data = s._get_sequence_data()
    data["accounts"][num] = {
        "email": email,
        "uuid": f"uuid-{num}",
        "organizationUuid": "",
        "organizationName": "",
        "added": "2024-01-01T00:00:00Z",
    }
    data["sequence"] = sorted({*data["sequence"], int(num)})
    s._write_json(s.sequence_file, data)
    s._write_account_credentials(num, email, OAUTH_CREDS)
    s._write_account_config(
        num, email, json.dumps({"oauthAccount": {"emailAddress": email}})
    )


# ---------------------------------------------------------------------------
# The module's own reads
# ---------------------------------------------------------------------------


class TestConfigDir:
    def test_default_is_dot_config_anthropic(self, temp_home: Path):
        assert get_anthropic_config_dir() == temp_home / ".config" / "anthropic"

    def test_xdg_config_home(self, temp_home: Path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(temp_home / "xdg"))
        assert get_anthropic_config_dir() == temp_home / "xdg" / "anthropic"

    def test_anthropic_config_dir_wins(self, temp_home: Path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(temp_home / "xdg"))
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(temp_home / "explicit"))
        assert get_anthropic_config_dir() == temp_home / "explicit"


class TestProfileName:
    @pytest.mark.parametrize("name", ["mythos", "a.b-c_d", "Default9"])
    def test_valid(self, name):
        assert anthropic_profile.validate_profile_name(name) == name

    @pytest.mark.parametrize(
        "name", ["", "a/b", "a b", "..", ".", "../x", "naïve", "a\\b"]
    )
    def test_invalid(self, name):
        with pytest.raises(ValueError):
            anthropic_profile.validate_profile_name(name)

    def test_active_profile_env_wins(self, temp_home: Path, monkeypatch):
        (get_anthropic_config_dir()).mkdir(parents=True)
        (get_anthropic_config_dir() / "active_config").write_text("work\n")
        monkeypatch.setenv("ANTHROPIC_PROFILE", "mythos")
        assert anthropic_profile.active_profile_name() == "mythos"

    def test_active_profile_from_file(self, temp_home: Path):
        get_anthropic_config_dir().mkdir(parents=True)
        (get_anthropic_config_dir() / "active_config").write_text("work\n")
        assert anthropic_profile.active_profile_name() == "work"

    def test_active_profile_default(self, temp_home: Path):
        assert anthropic_profile.active_profile_name() == "default"

    def test_invalid_active_config_reads_default(self, temp_home: Path):
        get_anthropic_config_dir().mkdir(parents=True)
        (get_anthropic_config_dir() / "active_config").write_text("../evil\n")
        assert anthropic_profile.active_profile_name() == "default"


class TestProfileState:
    def test_signed_in_carries_org_and_expiry_but_no_token(self, temp_home: Path):
        _write_profile()
        state = anthropic_profile.read_profile_state("mythos")
        assert state.signed_in is True
        assert state.organization_uuid == "org-console"
        assert state.organization_name == "Console Org"
        assert state.expires_at == 4102444800.0
        assert ACCESS not in repr(state) and REFRESH not in repr(state)

    def test_missing_file_is_not_signed_in(self, temp_home: Path):
        assert anthropic_profile.read_profile_state("mythos").signed_in is False

    def test_empty_tokens_are_not_signed_in(self, temp_home: Path):
        _write_profile(access_token="", refresh_token="")
        assert anthropic_profile.read_profile_state("mythos").signed_in is False

    @pytest.mark.parametrize("text", ["not json", "[]", '"x"'])
    def test_other_shapes_are_not_signed_in(self, temp_home: Path, text):
        path = get_anthropic_config_dir() / "credentials" / "mythos.json"
        path.parent.mkdir(parents=True)
        path.write_text(text)
        assert anthropic_profile.read_profile_state("mythos").signed_in is False

    def test_invalid_name_is_not_signed_in(self, temp_home: Path):
        assert anthropic_profile.read_profile_state("../x").signed_in is False


# ---------------------------------------------------------------------------
# cswap add --profile
# ---------------------------------------------------------------------------


class TestAddProfile:
    def test_registers_record_without_credentials(self, switcher, capsys):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6, alias="myth")

        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["kind"] == "profile"
        assert record["profile"] == "mythos"
        assert record["email"] == "mythos@anthropic-profile.local"
        assert record["organizationUuid"] == "org-console"
        assert record["organizationName"] == "Console Org"
        assert record["alias"] == "myth"
        assert 6 in switcher._get_sequence_data()["sequence"]
        # Nothing secret is stored for the slot.
        assert switcher._read_account_credentials("6", record["email"]) in ("", None)
        assert switcher._read_account_config("6", record["email"]) == ""
        assert ACCESS not in switcher.sequence_file.read_text()
        out = capsys.readouterr().out
        assert "cswap run only" in out
        assert ACCESS not in out and REFRESH not in out

    def test_not_signed_in_yet_is_allowed(self, switcher, capsys):
        switcher.add_profile_account("mythos", slot=6)
        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["organizationUuid"] == ""
        assert "Not signed in yet" in capsys.readouterr().out

    def test_email_overrides_label(self, switcher):
        switcher.add_profile_account("mythos", email="me@example.com")
        accounts = switcher._get_sequence_data()["accounts"]
        assert [r["email"] for r in accounts.values()] == ["me@example.com"]

    def test_invalid_name_is_refused(self, switcher):
        with pytest.raises(ValidationError, match="Invalid Anthropic profile"):
            switcher.add_profile_account("../evil")
        assert switcher._get_sequence_data()["accounts"] == {}

    def test_name_already_registered_elsewhere_is_refused(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(ValidationError, match="already Account-6"):
            switcher.add_profile_account("mythos", slot=7)
        with pytest.raises(ValidationError, match="already Account-6"):
            switcher.add_profile_account("mythos")

    def test_readd_to_own_slot_keeps_settings(self, switcher):
        switcher.add_profile_account("mythos", slot=6, alias="myth")
        switcher.set_account_disabled("6", True)
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["alias"] == "myth"
        assert record["disabled"] is True
        assert record["organizationUuid"] == "org-console"

    def test_occupied_slot_prompts_and_displaces(self, switcher, monkeypatch):
        _seed_oauth_slot(switcher, "6", "old@example.com")
        monkeypatch.setattr("builtins.input", lambda _prompt: "y")
        switcher.add_profile_account("mythos", slot=6)
        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["kind"] == "profile"
        assert not switcher._read_account_credentials("6", "old@example.com")

    def test_occupied_slot_declined_changes_nothing(self, switcher, monkeypatch):
        _seed_oauth_slot(switcher, "6", "old@example.com")
        monkeypatch.setattr("builtins.input", lambda _prompt: "n")
        switcher.add_profile_account("mythos", slot=6)
        assert switcher._get_sequence_data()["accounts"]["6"]["email"] == "old@example.com"

    @pytest.mark.parametrize("error", [EOFError, RuntimeError])
    def test_occupied_slot_without_an_answer_is_an_error(
        self, switcher, monkeypatch, error
    ):
        _seed_oauth_slot(switcher, "6", "old@example.com")

        def no_answer(_prompt):
            raise error

        monkeypatch.setattr("builtins.input", no_answer)
        with pytest.raises(ClaudeSwitchError, match="Nothing was changed"):
            switcher.add_profile_account("mythos", slot=6)
        assert switcher._get_sequence_data()["accounts"]["6"]["email"] == "old@example.com"
        assert switcher._read_account_credentials("6", "old@example.com")

    def test_slot_refilled_during_the_question_is_refused(self, switcher, monkeypatch):
        """The yes was about the account the question named."""
        _seed_oauth_slot(switcher, "6", "old@example.com")

        def refill(_prompt):
            _seed_oauth_slot(switcher, "6", "new@example.com")
            return "y"

        monkeypatch.setattr("builtins.input", refill)
        with pytest.raises(ClaudeSwitchError, match="Slot 6 now holds new@example.com"):
            switcher.add_profile_account("mythos", slot=6)
        assert switcher._get_sequence_data()["accounts"]["6"]["email"] == "new@example.com"
        assert switcher._read_account_credentials("6", "new@example.com")

    def test_failed_list_write_keeps_the_occupants_login(self, switcher, monkeypatch):
        _seed_oauth_slot(switcher, "6", "old@example.com")
        write = switcher._write_json

        def fail_on_profile(path, data):
            if data.get("accounts", {}).get("6", {}).get("kind") == "profile":
                raise OSError("disk full")
            return write(path, data)

        monkeypatch.setattr(switcher, "_write_json", fail_on_profile)
        with pytest.raises(OSError, match="disk full"):
            switcher.add_profile_account("mythos", slot=6, assume_yes=True)
        assert switcher._get_sequence_data()["accounts"]["6"]["email"] == "old@example.com"
        assert switcher._read_account_credentials("6", "old@example.com")

    def test_failed_mapping_cleanup_does_not_fail_the_add(
        self, switcher, monkeypatch, capsys
    ):
        _seed_oauth_slot(switcher, "6", "old@example.com")

        def fail(*_a):
            raise OSError("read-only")

        monkeypatch.setattr(switcher, "_prune_mappings", fail)
        switcher.add_profile_account("mythos", slot=6, assume_yes=True)
        assert switcher._get_sequence_data()["accounts"]["6"]["kind"] == "profile"
        assert "Added" in capsys.readouterr().out

    def test_label_colliding_with_another_slot_is_refused(self, switcher):
        _seed_oauth_slot(switcher, "1", "me@example.com")
        with pytest.raises(ValidationError, match="distinct --email"):
            switcher.add_profile_account("mythos", slot=6, email="me@example.com")

    def test_cli_add_profile(self, switcher, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["cswap", "add", "--profile", "mythos", "--slot", "6", "--alias", "myth"],
        )
        main()
        record = ClaudeAccountSwitcher()._get_sequence_data()["accounts"]["6"]
        assert (record["kind"], record["profile"], record["alias"]) == (
            "profile", "mythos", "myth",
        )

    def test_cli_profile_needs_add(self, temp_home: Path, monkeypatch):
        monkeypatch.setattr("sys.argv", ["cswap", "list", "--profile", "mythos"])
        with pytest.raises(SystemExit):
            main()

    def test_add_token_cannot_overwrite_a_profile_slot_by_email(self, switcher):
        switcher.add_profile_account("mythos", slot=6, email="me@example.com")
        with pytest.raises(ValidationError, match="Anthropic-profile"):
            switcher.add_account_from_token(
                "sk-ant-oat01-" + "x" * 40, email="me@example.com"
            )


# ---------------------------------------------------------------------------
# cswap run
# ---------------------------------------------------------------------------


class _ExecCalled(Exception):
    def __init__(self, argv, env):
        self.argv, self.env = argv, env


@pytest.fixture
def capture_exec(monkeypatch):
    def fake_exec(self, claude_bin, claude_args, env):
        raise _ExecCalled([claude_bin, *claude_args], env)

    monkeypatch.setattr(session_mod.SessionManager, "_exec", fake_exec)
    monkeypatch.setattr(session_mod.shutil, "which", lambda name: f"/fake/bin/{name}")


class TestRun:
    def test_env_names_profile_and_session_dir(
        self, switcher, capture_exec, monkeypatch, capsys
    ):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-should-be-scrubbed")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "should-be-scrubbed")
        monkeypatch.setenv("ANTHROPIC_PROFILE", "other")

        with pytest.raises(_ExecCalled) as exc:
            SessionManager(switcher).run("6", ["--resume"])

        env = exc.value.env
        session_dir = session_dir_for(
            switcher.backup_dir, "6", "mythos@anthropic-profile.local"
        )
        assert env["CLAUDE_CONFIG_DIR"] == str(session_dir)
        assert env["ANTHROPIC_PROFILE"] == "mythos"
        assert "ANTHROPIC_API_KEY" not in env
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
        assert exc.value.argv == ["/fake/bin/claude", "--resume"]
        # No credential is seeded; only onboarding keys.
        assert not (session_dir / ".credentials.json").exists()
        seeded = json.loads((session_dir / ".claude.json").read_text())
        assert seeded["hasCompletedOnboarding"] is True
        assert seeded["theme"]
        assert "oauthAccount" not in seeded
        captured = capsys.readouterr()
        assert "not signed in" not in captured.err
        assert ACCESS not in captured.out + captured.err

    def test_launch_is_declared_for_a_relaunch(
        self, switcher, capture_exec, monkeypatch
    ):
        """A supervisor restarting the session relaunches it through cswap,
        into the profile slot, and not as a plain claude."""
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        monkeypatch.setattr(session_mod, "_launch_prog", lambda: "cswap")
        monkeypatch.setenv(
            "CSWAP_LAUNCH", '{"v":1,"argv":["cswap","run","9","--"],"pid":1}'
        )

        with pytest.raises(_ExecCalled) as exc:
            SessionManager(switcher).run(
                "6", ["--resume", "x"], share=False, share_history=False,
                require_session=True,
            )

        assert json.loads(exc.value.env["CSWAP_LAUNCH"]) == {
            "v": 1,
            "argv": [
                "cswap", "run", PROFILE_LABEL, "--no-share",
                "--no-share-history", "--require-session", "--",
            ],
            "pid": os.getpid(),
        }

    def test_seed_keeps_existing_keys(self, switcher, capture_exec):
        switcher.add_profile_account("mythos", slot=6)
        session_dir = session_dir_for(
            switcher.backup_dir, "6", "mythos@anthropic-profile.local"
        )
        session_dir.mkdir(parents=True)
        (session_dir / ".claude.json").write_text(
            json.dumps({"theme": "light", "projects": {"x": 1}})
        )
        with pytest.raises(_ExecCalled):
            SessionManager(switcher).run("6", [])
        seeded = json.loads((session_dir / ".claude.json").read_text())
        assert seeded == {
            "theme": "light", "projects": {"x": 1}, "hasCompletedOnboarding": True,
        }

    def test_not_signed_in_notice(self, switcher, capture_exec, capsys):
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(_ExecCalled):
            SessionManager(switcher).run("6", [])
        out = capsys.readouterr()
        text = out.out + out.err
        assert "not signed in" in text
        assert "/login" in text and "Anthropic Console account" in text

    def test_no_fast_path_seed_or_refresh(self, switcher, capture_exec, monkeypatch):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        # Even when the profile slot's identity looks like the default login,
        # it still launches in its session profile.
        monkeypatch.setattr(
            switcher, "_get_current_account",
            lambda: ("mythos@anthropic-profile.local", "org-console"),
        )

        def boom(*_a, **_k):
            raise AssertionError("must not seed or refresh a profile slot")

        monkeypatch.setattr(SessionManager, "setup_session", boom)
        monkeypatch.setattr(switcher, "consume_backup_grant", boom)
        with pytest.raises(_ExecCalled) as exc:
            SessionManager(switcher).run("6", [])
        assert exc.value.env["ANTHROPIC_PROFILE"] == "mythos"
        assert "CLAUDE_CONFIG_DIR" in exc.value.env

    def test_invalid_stored_name_is_refused(self, switcher, capture_exec):
        switcher.add_profile_account("mythos", slot=6)
        data = switcher._get_sequence_data()
        data["accounts"]["6"]["profile"] = "../x"
        switcher._write_json(switcher.sequence_file, data)
        with pytest.raises(SessionError, match="no valid profile name"):
            SessionManager(switcher).run("6", [])

    def test_oauth_slot_is_untouched_by_the_hook(self, switcher, capture_exec):
        _seed_oauth_slot(switcher, "2", "two@example.com")
        hook = SessionManager._run_if_anthropic_profile
        manager = SessionManager(switcher)
        # Returns (no exec) for an ordinary slot.
        assert hook(
            manager, "2", ("two@example.com", ""), "/fake/bin/claude", [], True, True,
            None, False,
        ) is None

    @pytest.mark.parametrize("empty", [False, True])
    def test_credential_store_override_is_dropped_from_the_launch(
        self, switcher, capture_exec, monkeypatch, tmp_path, capsys, empty
    ):
        """As for every session launch, and defined is what counts: an empty
        value selects the default login's store."""
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        value = "" if empty else str(tmp_path / "another-store")
        monkeypatch.setenv("CLAUDE_SECURESTORAGE_CONFIG_DIR", value)

        with pytest.raises(_ExecCalled) as exc:
            SessionManager(switcher).run("6", [])

        env = exc.value.env
        assert "CLAUDE_SECURESTORAGE_CONFIG_DIR" not in env
        assert env["CLAUDE_CONFIG_DIR"] == str(
            session_dir_for(switcher.backup_dir, "6", PROFILE_LABEL)
        )
        assert env["ANTHROPIC_PROFILE"] == "mythos"
        out = capsys.readouterr()
        assert "Ignoring CLAUDE_SECURESTORAGE_CONFIG_DIR" in out.out + out.err
        # Only the child's environment changes.
        assert os.environ["CLAUDE_SECURESTORAGE_CONFIG_DIR"] == value

    def test_no_credential_store_warning_without_the_override(
        self, switcher, capture_exec, capsys
    ):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(_ExecCalled):
            SessionManager(switcher).run("6", [])
        out = capsys.readouterr()
        assert "CLAUDE_SECURESTORAGE_CONFIG_DIR" not in out.out + out.err

    def test_the_slots_record_is_read_once(self, switcher, capture_exec, monkeypatch):
        """Its kind and its profile name come from one read of the account
        list, so they are one account's."""
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        read = switcher._get_sequence_data
        reads: list[int] = []

        def counted():
            reads.append(1)
            return read()

        monkeypatch.setattr(switcher, "_get_sequence_data", counted)
        # The launch declaration resolves the account again on its own, so
        # the count is taken when it starts.
        words = SessionManager._launch_words
        reads_before_declaring: list[int] = []

        def declaring(self, *args):
            reads_before_declaring.append(len(reads))
            return words(self, *args)

        monkeypatch.setattr(SessionManager, "_launch_words", declaring)
        with pytest.raises(_ExecCalled):
            SessionManager(switcher)._run_if_anthropic_profile(
                "6", (PROFILE_LABEL, "org-console"), "/fake/bin/claude", [],
                True, True, None, False,
            )
        assert reads_before_declaring == [1]


class TestRunLaunchesTheSlotItResolved:
    """A launch settles on one account. `cswap swap` and `cswap move` renumber
    slots, so a profile slot can come to sit under a number that named a
    login a moment ago, and the reverse."""

    @pytest.fixture
    def slots(self, switcher) -> ClaudeAccountSwitcher:
        """Slot 1 holds a login and slot 6 the profile."""
        _write_profile()
        _seed_oauth_slot(switcher, "1", "one@example.com")
        switcher.add_profile_account("mythos", slot=6)
        return switcher

    def test_expected_identity_that_matches_launches(self, slots, capture_exec):
        with pytest.raises(_ExecCalled) as exc:
            SessionManager(slots).run(
                "6", [], expected_identity=(PROFILE_LABEL, "org-console")
            )
        assert exc.value.env["ANTHROPIC_PROFILE"] == "mythos"

    @pytest.mark.parametrize(
        "expected",
        [("one@example.com", ""), (PROFILE_LABEL, ""), (PROFILE_LABEL, "org-x")],
    )
    def test_expected_identity_of_another_account_launches_nothing(
        self, slots, capture_exec, expected
    ):
        """The caller settled on another account than the profile slot's:
        the profile does not start in its place."""
        with pytest.raises(SessionError, match=RETRY):
            SessionManager(slots).run("6", [], expected_identity=expected)
        assert _profiles(slots) == []

    def test_mapped_directory_whose_slot_came_to_hold_the_profile(
        self, slots, temp_home, capture_exec, monkeypatch, capsys
    ):
        """`cswap run` in a directory mapped to the login in slot 1. The
        swap lands after the mapping gave its slot number, and slot 1 holds
        the profile by the time the launch reads it."""
        import argparse

        from claude_swap import cli
        from claude_swap.mappings import MappingStore

        repo = temp_home / "work"
        repo.mkdir()
        MappingStore(slots.backup_dir).set(repo, "one@example.com", "")
        monkeypatch.chdir(repo)
        monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)

        run = SessionManager.run

        def swap_then_run(self, *args, **kwargs):
            self.switcher.swap_accounts("1", "6")
            return run(self, *args, **kwargs)

        monkeypatch.setattr(SessionManager, "run", swap_then_run)
        args = argparse.Namespace(
            account=None,
            no_share=True,
            share_history=None,
            require_session=False,
            debug=False,
        )

        # SystemExit, not _ExecCalled: nothing may launch.
        with pytest.raises(SystemExit) as exc:
            cli._run_launch(args, [])

        assert exc.value.code == 1
        assert RETRY in capsys.readouterr().err
        assert _profiles(slots) == []

    def test_profile_put_under_the_slot_after_it_was_resolved(
        self, slots, capture_exec, monkeypatch
    ):
        """run() resolved the login in slot 1. After the swap slot 1 holds
        the profile, which is not the account the launch settled on."""
        _after_first_resolve(
            monkeypatch, slots, lambda s: s.swap_accounts("1", "6")
        )
        with pytest.raises(SessionError, match=RETRY):
            SessionManager(slots).run("1", [])
        assert _profiles(slots) == []

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda s: s.swap_accounts("1", "6"), id="swap"),
            pytest.param(lambda s: s.move_account("6", "7"), id="move"),
            pytest.param(
                lambda s: s.remove_account("6", assume_yes=True), id="remove"
            ),
        ],
    )
    def test_profile_slot_renumbered_after_it_was_resolved(
        self, slots, capture_exec, monkeypatch, change
    ):
        """run() resolved the profile in slot 6, and the slot holds a login
        or nothing by the time its record is read."""
        _after_first_resolve(monkeypatch, slots, change)
        with pytest.raises(SessionError, match=RETRY):
            SessionManager(slots).run("6", [])
        assert not any(name.startswith("6-") for name in _profiles(slots))

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda s: s.swap_accounts("1", "6"), id="swap"),
            pytest.param(lambda s: s.move_account("6", "7"), id="move"),
        ],
    )
    def test_profile_slot_named_by_its_label_renumbered_after_it_was_resolved(
        self, slots, capture_exec, monkeypatch, change
    ):
        """A label still names the slot under its new number. The launch
        stops all the same: the session setup would find the slot again and
        ask for the stored login it never has."""
        _after_first_resolve(monkeypatch, slots, change)
        with pytest.raises(SessionError, match=RETRY) as exc:
            SessionManager(slots).run(PROFILE_LABEL, [])
        assert "--add-account" not in str(exc.value)
        assert _profiles(slots) == []


# ---------------------------------------------------------------------------
# Kept out of switch, rotation and usage
# ---------------------------------------------------------------------------


class TestSwitchRefusal:
    def test_switch_to_refuses(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(SwitchError, match="cswap run"):
            switcher.switch_to("6")

    def test_perform_switch_refuses(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(SwitchError, match="cswap run"):
            switcher._perform_switch("6")

    def test_not_switchable_and_not_in_rotation(self, switcher):
        _seed_oauth_slot(switcher, "1", "one@example.com")
        switcher.add_profile_account("mythos", slot=6)
        assert switcher._account_is_switchable("6") is False
        assert switcher.switchable_account_numbers() == ["1"]
        assert switcher.account_kind_for("6") == "profile"

    def test_rotation_skips_with_reason(self, switcher, monkeypatch, capsys):
        _seed_oauth_slot(switcher, "1", "one@example.com")
        switcher.add_profile_account("mythos", slot=2)
        _seed_oauth_slot(switcher, "3", "three@example.com")
        monkeypatch.setattr(
            switcher, "_get_current_account", lambda: ("one@example.com", "")
        )
        targets = []
        monkeypatch.setattr(
            switcher, "_perform_switch",
            lambda target, **_k: targets.append(target) or {
                "from": None, "to": None, "warnings": [],
            },
        )
        switcher.switch()
        assert targets == ["3"]
        assert "Anthropic profile, cswap run only" in capsys.readouterr().out


class TestUsageAndList:
    def test_static_sentinel(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        info = (6, "mythos@anthropic-profile.local", "", "", False, "", "")
        assert switcher._static_usage_sentinel(info) == USAGE_ANTHROPIC_PROFILE
        assert usage_fields(USAGE_ANTHROPIC_PROFILE) == ("anthropic_profile", None)

    def test_never_fetched(self, switcher, monkeypatch):
        switcher.add_profile_account("mythos", slot=6)

        def boom(*_a, **_k):
            raise AssertionError("profile slots have no usage to fetch")

        monkeypatch.setattr(switcher, "_fetch_account_usage", boom)
        monkeypatch.setattr(switcher, "_fetch_active_usage", boom)
        payload = switcher.list_accounts(json_output=True)
        assert payload["accounts"][0]["usageStatus"] == "anthropic_profile"

    def test_json_row_fields(self, switcher):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        row = switcher.list_accounts(json_output=True)["accounts"][0]
        assert row["kind"] == "profile"
        assert row["profile"] == "mythos"
        assert row["profileSignedIn"] is True
        assert row["profileTokenExpiresAt"] == "2100-01-01T00:00:00Z"
        assert row["active"] is False
        assert row["usage"] is None
        assert ACCESS not in json.dumps(row) and REFRESH not in json.dumps(row)

    def test_json_rows_of_other_slots_unchanged(self, switcher):
        _seed_oauth_slot(switcher, "1", "one@example.com")
        row = switcher.list_accounts(json_output=True)["accounts"][0]
        assert not {"kind", "profile", "profileSignedIn"} & set(row)

    def test_human_list(self, switcher, capsys):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        capsys.readouterr()
        switcher.list_accounts(show_token_status=True)
        out = capsys.readouterr().out
        assert "Anthropic profile mythos · cswap run only" in out
        assert "signed in · token expires" in out
        assert ACCESS not in out and REFRESH not in out

    def test_human_list_not_signed_in(self, switcher, capsys):
        switcher.add_profile_account("mythos", slot=6)
        capsys.readouterr()
        switcher.list_accounts()
        assert "not signed in · run: cswap run 6, then /login" in capsys.readouterr().out

    def test_snapshot_kind(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        snapshot = switcher.accounts_snapshot()
        (acc,) = snapshot.accounts
        assert acc.kind == "profile"
        assert acc.switchable is False


# ---------------------------------------------------------------------------
# cswap add guard
# ---------------------------------------------------------------------------


class TestAddGuard:
    def _live_identity(self, temp_home: Path) -> None:
        (temp_home / ".claude.json").write_text(json.dumps({
            "oauthAccount": {
                "emailAddress": "person@example.com",
                "accountUuid": "uuid-p",
                "organizationUuid": "org-p",
            }
        }))

    def test_mcp_only_capture_is_refused_with_profile_hint(
        self, switcher, temp_home: Path, monkeypatch
    ):
        self._live_identity(temp_home)
        _write_profile("mythos")
        get_anthropic_config_dir().joinpath("active_config").write_text("mythos\n")
        monkeypatch.setattr(
            switcher, "_read_capture_credentials",
            lambda: json.dumps({"mcpOAuth": {"server": {"accessToken": "m"}}}),
        )
        with pytest.raises(ConfigError, match="cswap add --profile mythos"):
            switcher.add_account(slot=6, assume_yes=True)
        assert switcher._get_sequence_data()["accounts"] == {}

    def test_mcp_only_capture_without_profile(
        self, switcher, temp_home: Path, monkeypatch
    ):
        self._live_identity(temp_home)
        monkeypatch.setattr(
            switcher, "_read_capture_credentials",
            lambda: json.dumps({"mcpOAuth": {}}),
        )
        with pytest.raises(ConfigError, match="no Claude Code OAuth tokens") as exc:
            switcher.add_account()
        assert "--profile" not in str(exc.value)
        assert switcher._get_sequence_data()["accounts"] == {}

    def test_legacy_top_level_tokens_still_register(
        self, switcher, temp_home: Path, monkeypatch
    ):
        self._live_identity(temp_home)
        monkeypatch.setattr(
            switcher, "_read_capture_credentials",
            lambda: json.dumps({"accessToken": "t", "refreshToken": "r"}),
        )
        switcher.add_account(slot=3, assume_yes=True)
        assert "3" in switcher._get_sequence_data()["accounts"]

    def test_refresh_in_place_refuses_a_profile_slot(
        self, switcher, temp_home: Path, monkeypatch
    ):
        self._live_identity(temp_home)
        _write_profile(organization_uuid="org-p")
        switcher.add_profile_account("mythos", slot=6, email="person@example.com")
        monkeypatch.setattr(
            switcher, "_read_capture_credentials", lambda: OAUTH_CREDS
        )
        with pytest.raises(ValidationError, match="Anthropic profile 'mythos'"):
            switcher.add_account()
        assert switcher._get_sequence_data()["accounts"]["6"]["kind"] == "profile"

    @pytest.mark.parametrize("slot", [6, 7])
    def test_add_to_a_named_slot_refuses_a_profile_identity_clash(
        self, switcher, temp_home: Path, monkeypatch, slot
    ):
        """With --slot, neither the profile slot itself nor another slot can
        take a login under the profile slot's address and organization: the
        first would overwrite the profile record, the second would move it."""
        self._live_identity(temp_home)
        _write_profile(organization_uuid="org-p")
        switcher.add_profile_account("mythos", slot=6, email="person@example.com")
        before = switcher._get_sequence_data()["accounts"]
        monkeypatch.setattr(
            switcher, "_read_capture_credentials", lambda: OAUTH_CREDS
        )
        with pytest.raises(ValidationError, match="--profile mythos --slot 6"):
            switcher.add_account(slot=slot, assume_yes=True)
        assert switcher._get_sequence_data()["accounts"] == before


# ---------------------------------------------------------------------------
# export / import / remove
# ---------------------------------------------------------------------------


class TestTransferAndRemove:
    def test_export_import_round_trip(self, switcher, temp_home: Path, capsys):
        _write_profile()
        switcher.add_profile_account("mythos", slot=6, alias="myth")
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        envelope = json.loads(out.read_text())
        assert envelope["accounts"] == []
        (entry,) = envelope["profiles"]
        assert entry["kind"] == "profile" and entry["profile"] == "mythos"
        assert "credentials" not in entry and "config" not in entry
        assert ACCESS not in out.read_text()

        data = switcher._get_sequence_data()
        del data["accounts"]["6"]
        data["sequence"] = []
        switcher._write_json(switcher.sequence_file, data)

        import_accounts(switcher, str(out))
        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["kind"] == "profile"
        assert record["profile"] == "mythos"
        assert record["alias"] == "myth"
        assert not switcher._read_account_credentials("6", record["email"])

    def test_import_rejects_invalid_profile_name(self, switcher, temp_home: Path):
        src = temp_home / "bad.json"
        src.write_text(json.dumps({
            "version": 1, "accounts": [], "profiles": [{
                "number": 6, "email": "x@anthropic-profile.local",
                "kind": "profile", "profile": "../evil",
            }],
        }))
        from claude_swap.exceptions import TransferError

        with pytest.raises(TransferError, match="profile"):
            import_accounts(switcher, str(src))

    def test_export_keeps_profiles_out_of_the_accounts_list(
        self, switcher, temp_home: Path
    ):
        """A cswap without profile support reads only ``version``,
        ``encrypted``, ``accounts`` and ``activeAccountNumber``, and needs every
        ``accounts`` entry to carry a ``config`` object and a ``credentials``
        object or API-key string. A mixed export must still meet that."""
        _seed_oauth_slot(switcher, "1", "me@example.com")
        _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        envelope = json.loads(out.read_text())

        assert envelope["version"] == 1
        assert [a["number"] for a in envelope["accounts"]] == [1]
        for entry in envelope["accounts"]:
            assert entry.get("kind") != "profile"
            assert isinstance(entry["config"], dict)
            assert isinstance(entry["credentials"], (dict, str))
        assert [p["profile"] for p in envelope["profiles"]] == ["mythos"]

    def test_export_without_profiles_has_no_profiles_key(
        self, switcher, temp_home: Path
    ):
        _seed_oauth_slot(switcher, "1", "me@example.com")
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        assert "profiles" not in json.loads(out.read_text())

    def test_mixed_round_trip(self, switcher, temp_home: Path):
        _seed_oauth_slot(switcher, "1", "me@example.com")
        switcher.add_profile_account("mythos", slot=6)
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        data = switcher._get_sequence_data()
        data["accounts"] = {}
        data["sequence"] = []
        switcher._write_json(switcher.sequence_file, data)

        import_accounts(switcher, str(out))
        accounts = switcher._get_sequence_data()["accounts"]
        assert accounts["1"]["email"] == "me@example.com"
        assert "kind" not in accounts["1"]
        assert accounts["6"]["kind"] == "profile"
        assert accounts["6"]["profile"] == "mythos"

    def test_import_rejects_a_login_in_the_profiles_list(
        self, switcher, temp_home: Path
    ):
        from claude_swap.exceptions import TransferError

        src = temp_home / "bad.json"
        src.write_text(json.dumps({
            "version": 1, "accounts": [], "profiles": [{
                "number": 6, "email": "x@example.com", "kind": "api_key",
                "credentials": "sk-ant-api03-x", "config": {},
            }],
        }))
        with pytest.raises(TransferError, match="must be an Anthropic profile"):
            import_accounts(switcher, str(src))
        assert "6" not in switcher._get_sequence_data()["accounts"]

    def test_import_rejects_profiles_that_is_not_a_list(
        self, switcher, temp_home: Path
    ):
        from claude_swap.exceptions import TransferError

        src = temp_home / "bad.json"
        src.write_text(json.dumps({"version": 1, "accounts": [], "profiles": {}}))
        with pytest.raises(TransferError, match="profiles"):
            import_accounts(switcher, str(src))

    def test_remove_leaves_anthropic_config_alone(self, switcher, capture_exec):
        cred = _write_profile()
        switcher.add_profile_account("mythos", slot=6)
        with pytest.raises(_ExecCalled):
            SessionManager(switcher).run("6", [])
        session_dir = session_dir_for(
            switcher.backup_dir, "6", "mythos@anthropic-profile.local"
        )
        assert session_dir.exists()

        switcher.remove_account("6", assume_yes=True)

        assert "6" not in switcher._get_sequence_data()["accounts"]
        assert not session_dir.exists()
        assert cred.exists()
        assert json.loads(cred.read_text())["access_token"] == ACCESS


# ---------------------------------------------------------------------------
# Review follow-ups
# ---------------------------------------------------------------------------


class TestProfileEnvDoesNotLeak:
    def test_probe_env_drops_anthropic_profile(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ANTHROPIC_PROFILE", "mythos")
        assert "ANTHROPIC_PROFILE" not in session_mod._probe_env(tmp_path)

    def test_oauth_session_launch_drops_anthropic_profile(
        self, switcher, capture_exec, monkeypatch
    ):
        """A `cswap run N` from inside a profile session inherits
        ANTHROPIC_PROFILE; the OAuth session must not run on the profile."""
        _seed_oauth_slot(switcher, "1", "me@example.com")
        session_dir = session_dir_for(switcher.backup_dir, "1", "me@example.com")
        monkeypatch.setattr(
            SessionManager,
            "setup_session",
            lambda self, identifier, share, share_history=None, expected_identity=None: (
                session_dir, "1", "me@example.com"
            ),
        )
        monkeypatch.setattr(ClaudeAccountSwitcher, "_get_current_account", lambda self: None)
        monkeypatch.setenv("ANTHROPIC_PROFILE", "mythos")
        with pytest.raises(_ExecCalled) as exc:
            SessionManager(switcher).run("1", [])
        assert "ANTHROPIC_PROFILE" not in exc.value.env


class TestReviewFixes:
    def test_seed_leaves_unreadable_config_alone(self, switcher, capture_exec):
        switcher.add_profile_account("mythos", slot=6)
        session_dir = session_dir_for(
            switcher.backup_dir, "6", "mythos@anthropic-profile.local"
        )
        session_dir.mkdir(parents=True)
        (session_dir / ".claude.json").write_text('{"projects": {"x": 1}')
        with pytest.raises(_ExecCalled):
            SessionManager(switcher).run("6", [])
        assert (session_dir / ".claude.json").read_text() == '{"projects": {"x": 1}'

    @pytest.mark.parametrize("value", [float("nan"), 1e20, -1e20])
    def test_unrepresentable_expiry_reads_as_unrecorded(
        self, switcher, capsys, value
    ):
        _write_profile(expires_at=value)
        assert anthropic_profile.read_profile_state("mythos").expires_at is None
        switcher.add_profile_account("mythos", slot=6)
        row = switcher._profile_row_fields("6")
        assert "profileTokenExpiresAt" not in row
        switcher.list_accounts()
        assert "signed in" in capsys.readouterr().out

    def test_readd_keeps_label_and_mappings(self, switcher):
        from claude_swap.mappings import MappingStore

        switcher.add_profile_account("mythos", slot=6, email="me@mythos.example")
        store = MappingStore(switcher.backup_dir)
        store.set("/work/a", "me@mythos.example", "")
        _write_profile()  # first sign-in records the organization
        switcher.add_profile_account("mythos", slot=6)
        record = switcher._get_sequence_data()["accounts"]["6"]
        assert record["email"] == "me@mythos.example"
        assert record["organizationUuid"] == "org-console"
        entry = store.get("/work/a")
        assert entry["email"] == "me@mythos.example"
        assert entry["organizationUuid"] == "org-console"

    @pytest.mark.parametrize("key", ["profiles", "accounts"])
    def test_import_skips_a_profile_already_in_another_slot(
        self, switcher, temp_home: Path, capsys, key
    ):
        switcher.add_profile_account("mythos", slot=6)
        src = temp_home / "dup.json"
        envelope = {"version": 1, "accounts": []}
        envelope[key] = [{
            "number": 7, "email": "other@anthropic-profile.local",
            "kind": "profile", "profile": "mythos",
        }]
        src.write_text(json.dumps(envelope))
        import_accounts(switcher, str(src))
        assert "7" not in switcher._get_sequence_data()["accounts"]
        assert "already slot 6" in capsys.readouterr().err


class TestIdentityClash:
    """A profile slot labelled with a real address can carry the same address
    and organization as a claude.ai login."""

    def _clash(self, switcher, temp_home: Path) -> None:
        (temp_home / ".claude.json").write_text(json.dumps({
            "oauthAccount": {
                "emailAddress": "person@example.com",
                "accountUuid": "uuid-p",
                "organizationUuid": "org-console",
            }
        }))
        _write_profile()
        _seed_oauth_slot(switcher, "1", "one@example.com")
        switcher.add_profile_account("mythos", slot=6, email="person@example.com")

    IDENTITY = ("person@example.com", "org-console")

    @staticmethod
    def _live_login(temp_home: Path, creds: str | None = None, **ids: str) -> None:
        """Put ``creds`` in the live store, by default a login no slot
        stores; ``ids`` are the account ids Claude Code writes beside the
        tokens."""
        if creds is None:
            creds = json.dumps({"claudeAiOauth": {
                "accessToken": "live-tok", "refreshToken": "live-rtok",
                "expiresAt": 9, **ids,
            }})
        live = temp_home / ".claude" / ".credentials.json"
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text(creds)

    def test_the_live_login_is_not_the_profile_slot(self, switcher, temp_home):
        self._clash(switcher, temp_home)
        assert switcher.current_account_number() is None
        info = {row[0]: row[4] for row in switcher._build_accounts_info()}
        assert info[6] is False

    def test_a_live_login_no_slot_stores_is_not_the_profile_slot(
        self, switcher, temp_home
    ):
        """The label is the last thing asked when neither the login's ids nor
        a backup name a slot, and it names the profile slot."""
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        assert switcher.current_account_number() is None

    def test_ids_in_the_live_login_do_not_name_the_profile_slot(
        self, switcher, temp_home
    ):
        """An imported profile record keeps whatever ``uuid`` the file gave
        it, so the login's own ids can fit it."""
        self._clash(switcher, temp_home)
        data = switcher._get_sequence_data()
        data["accounts"]["6"]["uuid"] = "uuid-p"
        switcher._write_json(switcher.sequence_file, data)
        self._live_login(
            temp_home, accountUuid="uuid-p", organizationUuid="org-console"
        )
        assert switcher._slot_for_login_ids(data, "uuid-p", "org-console") is None
        assert switcher.current_account_number() is None

    def test_another_credential_store_does_not_make_it_the_live_login(
        self, switcher, temp_home, monkeypatch
    ):
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        monkeypatch.setenv("CLAUDE_SECURESTORAGE_CONFIG_DIR", "/elsewhere")
        assert switcher.current_account_number() is None

    def test_the_slot_that_stores_the_live_login_is_still_found(
        self, switcher, temp_home
    ):
        """The label names the profile slot while the live store holds slot
        1's login: slot 1 is the active one."""
        self._clash(switcher, temp_home)
        self._live_login(temp_home, OAUTH_CREDS)
        assert switcher.current_account_number() == "1"
        assert switcher.live_login_account(self.IDENTITY) == ("one@example.com", "")

    def test_cswap_run_does_not_take_it_for_the_default_login(
        self, switcher, temp_home
    ):
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        assert switcher.live_login_account(self.IDENTITY) is None

    def test_status_reports_an_unmanaged_login(self, switcher, temp_home, capsys):
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        assert switcher.status(json_output=True)["active"] == {
            "email": "person@example.com", "managed": False,
        }
        switcher.status()
        out = capsys.readouterr().out
        assert "person@example.com (not managed)" in out
        assert "Account-6" not in out

    def test_rotation_starts_from_the_recorded_active_slot(
        self, switcher, temp_home, monkeypatch
    ):
        """Anchored on the profile slot, the rotation would wrap round to
        slot 1, the slot the user is already on."""
        self._clash(switcher, temp_home)
        _seed_oauth_slot(switcher, "2", "two@example.com")
        data = switcher._get_sequence_data()
        data["activeAccountNumber"] = 1
        switcher._write_json(switcher.sequence_file, data)
        self._live_login(temp_home)
        targets = []
        monkeypatch.setattr(
            switcher, "_perform_switch",
            lambda target, **_k: targets.append(target) or {
                "from": None, "to": None, "warnings": [],
            },
        )
        switcher.switch()
        assert targets == ["2"]

    def test_switch_to_it_is_refused_not_taken_for_already_there(
        self, switcher, temp_home
    ):
        """The refusal comes before the question of which slot is active, so
        a config that names the profile slot's label does not turn the
        switch into a silent no-op."""
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        with pytest.raises(SwitchError, match="cswap run"):
            switcher.switch_to("6", json_output=True)

    def test_export_puts_the_live_login_in_no_entry(self, switcher, temp_home):
        self._clash(switcher, temp_home)
        self._live_login(temp_home)
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        envelope = json.loads(out.read_text())
        (entry,) = envelope["profiles"]
        assert "credentials" not in entry and "config" not in entry
        (login,) = envelope["accounts"]
        assert login["credentials"] == json.loads(OAUTH_CREDS)
        assert "live-tok" not in out.read_text()

    def test_import_does_not_call_it_the_live_login(
        self, switcher, temp_home, capsys
    ):
        """The note about the live login names the command that activates a
        stored login, which a profile slot has none of."""
        (temp_home / ".claude.json").write_text(json.dumps({
            "oauthAccount": {
                "emailAddress": "person@example.com",
                "accountUuid": "uuid-p",
                "organizationUuid": "org-console",
            }
        }))
        src = temp_home / "profile.json"
        src.write_text(json.dumps({
            "version": 1, "accounts": [], "profiles": [{
                "number": 6, "email": "person@example.com",
                "organizationUuid": "org-console",
                "kind": "profile", "profile": "mythos",
            }],
        }))
        import_accounts(switcher, str(src))
        assert switcher._get_sequence_data()["accounts"]["6"]["kind"] == "profile"
        err = capsys.readouterr().err
        assert "Imported person@example.com" in err
        assert "current live login" not in err

    def test_a_switch_does_not_back_the_live_login_up_into_it(
        self, switcher, temp_home, monkeypatch
    ):
        self._clash(switcher, temp_home)
        live = temp_home / ".claude" / ".credentials.json"
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text(OAUTH_CREDS.replace("tok", "live-tok"))
        before = switcher._get_sequence_data()["accounts"]["6"]
        switcher.switch_to("1")
        assert switcher._get_sequence_data()["accounts"]["6"] == before
        assert switcher._read_account_credentials("6", "person@example.com") == ""
        assert switcher._read_account_config("6", "person@example.com") == ""

    def test_a_switch_does_not_store_the_live_login_in_it_by_account_id(
        self, switcher, temp_home, monkeypatch
    ):
        """The config names slot 1 and the live login is looked up as the
        account whose id the profile record carries (an imported record keeps
        whatever ``uuid`` its file gave it). The login is nobody's, not the
        profile slot's to be saved in."""
        self._clash(switcher, temp_home)
        _seed_oauth_slot(switcher, "2", "two@example.com")
        data = switcher._get_sequence_data()
        data["accounts"]["6"]["uuid"] = "uuid-p"
        switcher._write_json(switcher.sequence_file, data)
        (temp_home / ".claude.json").write_text(json.dumps({
            "oauthAccount": {
                "emailAddress": "one@example.com", "accountUuid": "uuid-1",
            }
        }))
        live = json.dumps({"claudeAiOauth": {
            "accessToken": "live-tok", "refreshToken": "live-rtok",
            "expiresAt": 9999999999999,
        }})
        self._live_login(temp_home, live)
        resolved = {
            "email": "person@example.com",
            "organizationUuid": "org-console",
            "uuid": "uuid-p",
        }
        monkeypatch.setattr(
            "claude_swap.oauth.fetch_oauth_profile", lambda token: resolved
        )

        assert switcher._attribute_live_credential(
            "1", "one@example.com", live,
            {"live": live, "resolved": resolved}, data,
        ) == ("alien", None)
        switcher.switch_to("2")
        assert switcher._read_account_credentials("6", "person@example.com") == ""


class TestRelabel:
    def test_relabel_keeps_the_session_profile(self, switcher):
        switcher.add_profile_account("mythos", slot=6)
        old_label = anthropic_profile.default_label("mythos")
        old_dir = session_dir_for(switcher.backup_dir, "6", old_label)
        (old_dir / "projects").mkdir(parents=True)
        (old_dir / "projects" / "chat.jsonl").write_text("history")

        switcher.add_profile_account("mythos", slot=6, email="me@corp.example")

        new_dir = session_dir_for(switcher.backup_dir, "6", "me@corp.example")
        assert (new_dir / "projects" / "chat.jsonl").read_text() == "history"
        assert not old_dir.exists()

    @pytest.mark.parametrize(
        "old_label, label",
        [
            pytest.param(
                "first+last@corp.example", "first_last@corp.example", id="same-name"
            ),
            pytest.param("Me@corp.example", "me@corp.example", id="case-only"),
        ],
    )
    def test_relabel_keeps_a_session_profile_both_labels_name(
        self, switcher, old_label, label
    ):
        """The directory name keeps only the characters that are safe in a
        file name, and a filesystem may ignore case, so two labels can name
        one directory."""
        switcher.add_profile_account("mythos", slot=6, email=old_label)
        old_dir = session_dir_for(switcher.backup_dir, "6", old_label)
        (old_dir / "projects").mkdir(parents=True)
        (old_dir / "projects" / "chat.jsonl").write_text("history")

        switcher.add_profile_account("mythos", slot=6, email=label)

        assert switcher._get_sequence_data()["accounts"]["6"]["email"] == label
        new_dir = session_dir_for(switcher.backup_dir, "6", label)
        assert (new_dir / "projects" / "chat.jsonl").read_text() == "history"


class TestExportDamagedProfile:
    def _damage(self, switcher) -> None:
        _seed_oauth_slot(switcher, "1", "one@example.com")
        switcher.add_profile_account("mythos", slot=6)
        data = switcher._get_sequence_data()
        data["accounts"]["6"]["profile"] = ""
        switcher._write_json(switcher.sequence_file, data)

    def test_export_all_skips_it(self, switcher, temp_home: Path, capsys):
        self._damage(switcher)
        out = temp_home / "export.json"
        export_accounts(switcher, str(out))
        payload = json.loads(out.read_text())
        assert "profiles" not in payload
        assert "Skipping Account-6" in capsys.readouterr().err
        import_accounts(switcher, str(out), force=True)

    def test_export_of_that_account_is_refused(self, switcher, temp_home: Path):
        from claude_swap.exceptions import TransferError

        self._damage(switcher)
        with pytest.raises(TransferError, match="no usable Anthropic profile"):
            export_accounts(switcher, str(temp_home / "x.json"), account="6")


def test_menubar_gives_a_profile_row_no_switch():
    from claude_swap.menubar import is_run_only
    from claude_swap.switcher import sentinel_note

    assert is_run_only(sentinel_note(USAGE_ANTHROPIC_PROFILE))
    assert not is_run_only(None)
    assert not is_run_only({"five_hour": {"pct": 1}})


@pytest.mark.parametrize("tokens", [("", ""), ("new", "rnew")])
def test_switch_does_not_leave_from_a_profile_put_over_the_active_slot(
    switcher, monkeypatch, tokens
):
    """The recorded active slot can be a profile slot; it stores no login, so
    nothing is backed up under it and no advice names it."""
    from claude_swap import oauth

    for num in "123":
        _seed_oauth_slot(switcher, num, f"u{num}@example.com")
    data = switcher._get_sequence_data()
    data["activeAccountNumber"] = 2
    switcher._write_json(switcher.sequence_file, data)
    switcher.add_profile_account("mythos", slot=2, assume_yes=True)
    config = switcher._get_claude_config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(
        {"oauthAccount": {"emailAddress": "u1@example.com", "organizationUuid": ""}}
    ))
    access, refresh = tokens
    switcher._write_credentials(json.dumps({"claudeAiOauth": {
        "accessToken": access, "refreshToken": refresh, "expiresAt": 9,
    }}))
    monkeypatch.setattr(oauth, "fetch_oauth_profile", lambda _token: None)

    result = switcher.switch_to("3", json_output=True)

    assert switcher._get_sequence_data()["activeAccountNumber"] == 3
    assert "Account-2" not in json.dumps(result)
    assert switcher._read_account_config("2", PROFILE_LABEL) == ""
    assert not switcher._read_account_credentials("2", PROFILE_LABEL)


def test_import_does_not_record_a_profile_slot_as_active(switcher, tmp_path):
    switcher.add_profile_account("mythos", slot=6, email="me@example.com")
    source = tmp_path / "export.json"
    source.write_text(json.dumps({
        "version": 1, "encrypted": False, "activeAccountNumber": 1,
        "accounts": [{
            "number": 1, "email": "me@example.com", "uuid": "u",
            "organizationUuid": "", "organizationName": "", "added": "x",
            "credentials": json.loads(OAUTH_CREDS),
            "config": {"oauthAccount": {"emailAddress": "me@example.com"}},
        }],
    }))
    import_accounts(switcher, str(source))
    assert not switcher._get_sequence_data()["activeAccountNumber"]
