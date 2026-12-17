"""Tests for the Hermes smoke-test evaluators and CLI (the Hermes-driving runner is covered by the pre-flight).

Covers:
- evaluate_search — pass, keyless-rescue detection, failure, empty, incomplete rows, missing DeepSeek metadata
- evaluate_extract — pass (with/without rescue caveat), per-URL error, empty, envelope failure
- evaluate_search_error / evaluate_extract_error — expected message, rescued response, wrong message
- evaluate_notice — present, absent, rescued
- summarize / Check.line — counts, exit codes, formatting
- isolated_config_text — selects deepseek, enables the plugin, disables rescue
- parse_args — defaults and every flag
- main — exits 2 with guidance when Hermes is not importable
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hermes_deepseek_search import smoke
from hermes_deepseek_search.smoke import (
    Check,
    evaluate_extract,
    evaluate_extract_error,
    evaluate_notice,
    evaluate_search,
    evaluate_search_error,
    isolated_config_text,
    parse_args,
    summarize,
)

_ROW = {
    "title": "DeepSeek V4 model released",
    "url": "https://example.com/deepseek-v4",
    "description": "Summary.\n[Example News · 2026-06-01 · relevance 2.4/3 · authority 3/4]",
    "position": 1,
}
_RESCUED = {
    "success": True,
    "data": {
        "web": [{"title": "t", "url": "u", "description": "exa text", "position": 1}],
        "served_by": "exa",
        "rescued_from": "deepseek",
        "backend_error": "Configured backend 'deepseek' failed this call (DEEPSEEK_API_KEY is not set)",
    },
}

# ---------------------------------------------------------------------------
# evaluate_search
# ---------------------------------------------------------------------------


class TestEvaluateSearch:
    def test_pass(self):
        check = evaluate_search({"success": True, "data": {"web": [_ROW, {**_ROW, "position": 2}]}})
        assert check.status == "PASS"
        assert check.detail.startswith("2 results; top: 'DeepSeek V4 model released'")

    def test_rescued_response_fails(self):
        check = evaluate_search(_RESCUED)
        assert check.status == "FAIL"
        assert "'exa'" in check.detail
        assert "DEEPSEEK_API_KEY is not set" in check.detail

    def test_failure_envelope(self):
        check = evaluate_search({"success": False, "error": "boom"})
        assert (check.status, check.detail) == ("FAIL", "error: boom")

    @pytest.mark.parametrize("payload", [{"success": True, "data": {"web": []}}, {"success": True}])
    def test_no_results(self, payload):
        check = evaluate_search(payload)
        assert check.status == "FAIL"
        assert "no results" in check.detail

    def test_incomplete_row(self):
        row = {k: v for k, v in _ROW.items() if k != "position"}
        check = evaluate_search({"success": True, "data": {"web": [row]}})
        assert check.status == "FAIL"
        assert "missing one of" in check.detail

    def test_missing_deepseek_metadata(self):
        row = {**_ROW, "description": "plain text from another vendor"}
        check = evaluate_search({"success": True, "data": {"web": [row]}})
        assert check.status == "FAIL"
        assert "another backend" in check.detail


# ---------------------------------------------------------------------------
# evaluate_extract
# ---------------------------------------------------------------------------


class TestEvaluateExtract:
    def test_pass(self):
        check = evaluate_extract({"results": [{"url": "u", "content": "abc", "error": None}]})
        assert (check.status, check.detail) == ("PASS", "3 chars")

    def test_pass_with_rescue_caveat(self):
        check = evaluate_extract({"results": [{"content": "abc"}]}, rescue_possible=True)
        assert check.status == "PASS"
        assert "unverified" in check.detail

    def test_per_url_error(self):
        check = evaluate_extract({"results": [{"content": "", "error": "DeepSeek Fetch returned HTTP 404"}]})
        assert check.status == "FAIL"
        assert "HTTP 404" in check.detail

    @pytest.mark.parametrize(
        "payload",
        [{"results": []}, {}, {"results": [{"content": ""}]}, {"results": ["junk"]}],
    )
    def test_empty(self, payload):
        assert evaluate_extract(payload).status == "FAIL"

    def test_envelope_failure(self):
        check = evaluate_extract({"success": False, "error": "no provider"})
        assert (check.status, check.detail) == ("FAIL", "error: no provider")


# ---------------------------------------------------------------------------
# Expected-error evaluators and notice
# ---------------------------------------------------------------------------


class TestEvaluateErrors:
    def test_search_error_pass(self):
        payload = {"success": False, "error": "DEEPSEEK_API_KEY is not set"}
        assert evaluate_search_error(payload, "DEEPSEEK_API_KEY is not set", "n").status == "PASS"

    def test_search_error_rescued_fails(self):
        check = evaluate_search_error(_RESCUED, "DEEPSEEK_API_KEY is not set", "n")
        assert check.status == "FAIL"
        assert check.detail.startswith("expected a deepseek error but served by 'exa'")

    def test_search_error_wrong_message(self):
        check = evaluate_search_error({"success": False, "error": "other"}, "HTTP 401", "n")
        assert check.status == "FAIL"
        assert "'HTTP 401'" in check.detail

    def test_search_error_unexpected_success(self):
        assert evaluate_search_error({"success": True, "data": {"web": []}}, "HTTP 401", "n").status == "FAIL"

    def test_extract_error_pass_from_entry(self):
        payload = {"results": [{"url": "u", "title": "", "content": "", "error": "DEEPSEEK_API_KEY is not set"}]}
        assert evaluate_extract_error(payload, "DEEPSEEK_API_KEY is not set", "n").status == "PASS"

    def test_extract_error_pass_from_envelope(self):
        payload = {"success": False, "error": "DEEPSEEK_API_KEY is not set"}
        assert evaluate_extract_error(payload, "DEEPSEEK_API_KEY is not set", "n").status == "PASS"

    def test_extract_error_rescued_content_fails(self):
        payload = {"results": [{"url": "u", "title": "Example Domain", "content": "# Example", "error": None}]}
        assert evaluate_extract_error(payload, "DEEPSEEK_API_KEY is not set", "n").status == "FAIL"


class TestEvaluateNotice:
    def test_present(self):
        payload = {"success": True, "data": {"web": []}, "notice": "Query was ... shortened to: 'x'"}
        assert evaluate_notice(payload).status == "PASS"

    def test_absent(self):
        assert evaluate_notice({"success": True, "data": {"web": []}}).status == "FAIL"

    def test_rescued(self):
        assert evaluate_notice({**_RESCUED, "notice": "x"}).status == "FAIL"


# ---------------------------------------------------------------------------
# Summary, formatting, config, CLI
# ---------------------------------------------------------------------------


class TestSummaryAndFormatting:
    def test_summarize_all_good(self):
        assert summarize([Check("a", "PASS"), Check("b", "SKIP")]) == ("1 passed, 0 failed, 1 skipped", 0)

    def test_summarize_with_failure(self):
        assert summarize([Check("a", "PASS"), Check("b", "FAIL")]) == ("1 passed, 1 failed, 0 skipped", 1)

    def test_line_with_and_without_detail(self):
        assert Check("n", "PASS", "d").line() == "[PASS] n — d"
        assert Check("n", "SKIP").line() == "[SKIP] n"

    def test_long_query_exceeds_limit(self):
        assert len(smoke._LONG_QUERY) > 128
        assert " " in smoke._LONG_QUERY


class TestIsolatedConfig:
    def test_selects_deepseek_enables_plugin_disables_rescue(self):
        lines = isolated_config_text().splitlines()
        assert "web:" in lines
        assert "  backend: deepseek" in lines
        assert "  keyless_fallback: false" in lines
        assert "  keyless_rescue: false" in lines
        assert "plugins:" in lines
        assert "    - web-deepseek" in lines


class TestCli:
    def test_defaults(self):
        args = parse_args([])
        assert (args.current_home, args.register, args.skip_live, args.quick, args.keep_home) == (
            False,
            False,
            False,
            False,
            False,
        )
        assert args.query == "DeepSeek API release notes"
        assert args.url == "https://example.com"

    def test_all_flags(self):
        args = parse_args(
            [
                "--current-home",
                "--register",
                "--skip-live",
                "--quick",
                "--keep-home",
                "--query",
                "q",
                "--url",
                "https://u",
            ]
        )
        assert (args.current_home, args.register, args.skip_live, args.quick, args.keep_home) == (
            True,
            True,
            True,
            True,
            True,
        )
        assert (args.query, args.url) == ("q", "https://u")

    def test_main_with_hermes_delegates_to_report(self, monkeypatch):
        for name in ("tools", "tools.web_tools", "agent", "agent.web_search_registry"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        seen = []
        monkeypatch.setattr(smoke, "_report", lambda args: seen.append(args) or 0)
        assert smoke.main(["--skip-live"]) == 0
        assert seen[0].skip_live is True

    def test_main_without_hermes_exits_2(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "tools.web_tools", None)  # force ImportError regardless of test order
        assert smoke.main([]) == 2
        assert "Hermes Agent is not importable" in capsys.readouterr().out

    def test_main_missing_parent_package_exits_2(self, monkeypatch, capsys):
        monkeypatch.delitem(sys.modules, "tools.web_tools", raising=False)
        monkeypatch.setitem(sys.modules, "tools", None)
        assert smoke.main([]) == 2
        assert "Hermes Agent is not importable" in capsys.readouterr().out

    def test_main_missing_submodule_under_stub_pkg_exits_2(self, monkeypatch, capsys):
        monkeypatch.delitem(sys.modules, "tools.web_tools", raising=False)
        pkg = types.ModuleType("tools")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "tools", pkg)
        assert smoke.main([]) == 2
        assert "Hermes Agent is not importable" in capsys.readouterr().out

    def test_main_uninstalled_tools_exits_2(self, monkeypatch, capsys):
        monkeypatch.delitem(sys.modules, "tools.web_tools", raising=False)
        monkeypatch.delitem(sys.modules, "tools", raising=False)
        monkeypatch.setattr(smoke.importlib.util, "find_spec", lambda name: None)
        assert smoke.main([]) == 2
        assert "Hermes Agent is not importable" in capsys.readouterr().out

    def test_main_sets_isolated_hermes_home_before_importing_hermes(self, monkeypatch, tmp_path, capsys):
        """Regression test: isolated HERMES_HOME must be active before tools/agent modules are first imported."""
        fake_site = tmp_path / "site"
        (fake_site / "tools").mkdir(parents=True)
        (fake_site / "agent").mkdir(parents=True)
        seen_home_at_import: list[str | None] = []
        (fake_site / "tools" / "__init__.py").write_text("", encoding="utf-8")
        (fake_site / "tools" / "web_tools.py").write_text(
            "import json, os\n"
            "def web_search_tool(q, limit=5):\n"
            "    return json.dumps({'success': False, 'error': 'DEEPSEEK_API_KEY is not set'})\n"
            "async def web_extract_tool(urls):\n"
            "    return json.dumps({'results': [{'url': urls[0], 'error': 'DEEPSEEK_API_KEY is not set'}]})\n",
            encoding="utf-8",
        )
        (fake_site / "agent" / "__init__.py").write_text("", encoding="utf-8")
        (fake_site / "agent" / "web_search_provider.py").write_text(
            "import os\ndef get_provider_env(k):\n    return (os.getenv(k, '') or '').strip()\n",
            encoding="utf-8",
        )
        (fake_site / "agent" / "web_search_registry.py").write_text(
            "import os\nIMPORTED_HOME = os.environ.get('HERMES_HOME')\ndef get_provider(name):\n    return object()\n",
            encoding="utf-8",
        )
        # Clear any fake stubs installed by tests/hermes/conftest.py
        for mod in list(sys.modules):
            if mod == "tools" or mod.startswith("tools.") or mod == "agent" or mod.startswith("agent."):
                monkeypatch.delitem(sys.modules, mod, raising=False)
        monkeypatch.syspath_prepend(str(fake_site))
        monkeypatch.setenv("HERMES_HOME", "/real/hermes/home")
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setattr(smoke, "_resolve_key_from_real_home", lambda: "")

        original_import = __import__

        def tracking_import(name, *a, **kw):
            mod = original_import(name, *a, **kw)
            if name == "agent" and hasattr(mod, "web_search_registry"):
                seen_home_at_import.append(mod.web_search_registry.IMPORTED_HOME)
            return mod

        monkeypatch.setattr("builtins.__import__", tracking_import)
        code = smoke.main(["--skip-live"])
        # Note: invalid-key check runs against mocked web_search_tool returning missing-key, so exit 1 is fine,
        # what matters is IMPORTED_HOME was the isolated temp dir, NOT /real/hermes/home!
        assert code in (0, 1)
        assert seen_home_at_import and seen_home_at_import[0] != "/real/hermes/home"
        assert "deepseek-smoke-" in str(seen_home_at_import[0])
        assert smoke.os.environ["HERMES_HOME"] == "/real/hermes/home"


class TestPluginDirToMirror:
    @staticmethod
    def _entry_points(names):
        eps = [types.SimpleNamespace(name=n) for n in names]
        return lambda group: eps if group == "hermes_agent.plugins" else []

    def test_none_when_entry_point_installed(self, monkeypatch):
        monkeypatch.setattr(smoke.importlib.metadata, "entry_points", self._entry_points(["web-deepseek"]))
        assert smoke.plugin_dir_to_mirror() is None

    def test_checkout_root_when_only_directory_install(self, monkeypatch):
        monkeypatch.setattr(smoke.importlib.metadata, "entry_points", self._entry_points(["other-plugin"]))
        root = smoke.plugin_dir_to_mirror()
        assert root is not None
        assert (root / "plugin.yaml").is_file()
        assert (root / "src" / "hermes_deepseek_search" / "smoke.py").is_file()

    def test_none_outside_a_plugin_checkout(self, monkeypatch, tmp_path):
        monkeypatch.setattr(smoke.importlib.metadata, "entry_points", self._entry_points([]))
        monkeypatch.setattr(smoke, "__file__", str(tmp_path / "site-packages" / "hermes_deepseek_search" / "smoke.py"))
        assert smoke.plugin_dir_to_mirror() is None


class TestRunnerAndEnv:
    def test_resolve_key_handles_noise_none_and_errors(self, monkeypatch):
        monkeypatch.setattr(
            smoke.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(
                a[0], 0, stdout='banner line\n__HERMES_DEEPSEEK_KEY__:"sk-ok "\n'
            ),
        )
        assert smoke._resolve_key_from_real_home() == "sk-ok"

        monkeypatch.setattr(
            smoke.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout='__HERMES_DEEPSEEK_KEY__:"sk-bad"\n'),
        )
        assert smoke._resolve_key_from_real_home() == ""

        monkeypatch.setattr(
            smoke.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="noisy stdout without sentinel\n"),
        )
        assert smoke._resolve_key_from_real_home() == ""

        monkeypatch.setattr(
            smoke.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="__HERMES_DEEPSEEK_KEY__:not-json\n"),
        )
        assert smoke._resolve_key_from_real_home() == ""

        monkeypatch.setattr(
            smoke.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="__HERMES_DEEPSEEK_KEY__:123\n"),
        )
        assert smoke._resolve_key_from_real_home() == ""

        def boom(*a, **kw):
            raise OSError("no python")

        monkeypatch.setattr(smoke.subprocess, "run", boom)
        assert smoke._resolve_key_from_real_home() == ""

    def test_report_and_hermes_version(self, monkeypatch, capsys):
        hermes_cli = types.ModuleType("hermes_cli")
        hermes_cli.__version__ = "0.22.2"
        monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
        assert smoke._hermes_version() == "0.22.2"

        monkeypatch.setitem(sys.modules, "hermes_cli", None)
        assert smoke._hermes_version() == "unknown"

        monkeypatch.setattr(smoke, "run", lambda args: [Check("ok", "PASS", "done")])
        assert smoke._report(parse_args(["--current-home"])) == 0
        out = capsys.readouterr().out
        assert "current home" in out
        assert "1 passed, 0 failed, 0 skipped" in out

        def import_fail(_args):
            raise ImportError("missing tools")

        monkeypatch.setattr(smoke, "run", import_fail)
        assert smoke._report(parse_args([])) == 2
        assert "Hermes Agent is not importable" in capsys.readouterr().out

    def test_run_isolated_mirrors_plugin_skips_secrets_and_restores_env(self, monkeypatch, tmp_path):
        checkout = tmp_path / "checkout"
        checkout.mkdir()
        (checkout / "plugin.yaml").write_text("name: web-deepseek\n", encoding="utf-8")
        (checkout / "__init__.py").write_text("", encoding="utf-8")
        (checkout / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (checkout / "bench").mkdir()
        (checkout / "bench" / "big.json").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(smoke, "plugin_dir_to_mirror", lambda: checkout)
        monkeypatch.setattr(smoke, "_resolve_key_from_real_home", lambda: "sk-real")
        monkeypatch.delenv("HERMES_HOME", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

        observed = {}

        def fake_checks(args, *, isolated):
            home = Path(smoke.os.environ["HERMES_HOME"])
            observed["isolated"] = isolated
            observed["key"] = smoke.os.environ.get("DEEPSEEK_API_KEY")
            observed["config"] = (home / "config.yaml").read_text(encoding="utf-8")
            observed["mirrored_init"] = (home / "plugins" / smoke.PLUGIN_ID / "__init__.py").is_file()
            observed["copied_env"] = (home / "plugins" / smoke.PLUGIN_ID / ".env").exists()
            observed["copied_bench"] = (home / "plugins" / smoke.PLUGIN_ID / "bench").exists()
            observed["home"] = home
            return [Check("ok", "PASS")]

        monkeypatch.setattr(smoke, "_run_checks", fake_checks)
        assert smoke.run(parse_args([])) == [Check("ok", "PASS")]
        assert observed["isolated"] is True
        assert observed["key"] == "sk-real"
        assert "backend: deepseek" in observed["config"]
        assert observed["mirrored_init"] is True
        assert observed["copied_env"] is False
        assert observed["copied_bench"] is False
        assert not observed["home"].exists()
        assert "HERMES_HOME" not in smoke.os.environ
        assert "DEEPSEEK_API_KEY" not in smoke.os.environ

        # keep-home preserves the directory and restores pre-existing env vars
        monkeypatch.setenv("HERMES_HOME", "/keep/me")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-orig")
        smoke.run(parse_args(["--keep-home"]))
        assert observed["home"].exists()
        assert smoke.os.environ["HERMES_HOME"] == "/keep/me"
        assert smoke.os.environ["DEEPSEEK_API_KEY"] == "sk-orig"

    def _install_hermes_stubs(self, monkeypatch, *, provider=None, env_key="", missing_mode=False):
        if provider is None:
            provider = object()
        tools_pkg = types.ModuleType("tools")
        tools_pkg.__path__ = []
        web_tools = types.ModuleType("tools.web_tools")

        def search_tool(query, limit=5):
            key = smoke.os.environ.get("DEEPSEEK_API_KEY") or env_key
            if not key:
                return json.dumps({"success": False, "error": "DEEPSEEK_API_KEY is not set"})
            if key == smoke._INVALID_KEY:
                return json.dumps({"success": False, "error": "DeepSeek Search returned HTTP 401: invalid"})
            row = {
                "title": "DeepSeek",
                "url": "https://example.com",
                "description": "Summary\n[Site · 2026-01-01 · relevance 2.5/3]",
                "position": 1,
            }
            out = {"success": True, "data": {"web": [row]}}
            if len(query) > 128:
                out["notice"] = "Query was longer than 128 characters and was shortened"
            return json.dumps(out)

        async def extract_tool(urls):
            key = smoke.os.environ.get("DEEPSEEK_API_KEY") or env_key
            if not key:
                return json.dumps({"results": [{"url": urls[0], "error": "DEEPSEEK_API_KEY is not set"}]})
            return json.dumps({"results": [{"url": urls[0], "content": "# Hello"}]})

        web_tools.web_search_tool = search_tool
        web_tools.web_extract_tool = extract_tool
        web_tools._ensure_web_plugins_loaded = lambda: None

        agent_pkg = types.ModuleType("agent")
        agent_pkg.__path__ = []
        registry = types.ModuleType("agent.web_search_registry")
        registered = []
        registry.register_provider = lambda p: registered.append(p)
        registry.get_provider = lambda name: None if missing_mode else (registered[-1] if registered else provider)

        provider_mod = types.ModuleType("agent.web_search_provider")

        class _Base:
            pass

        provider_mod.ProviderBase = _Base
        provider_mod.WebSearchProvider = _Base
        provider_mod.get_provider_env = lambda name: (smoke.os.environ.get(name, "") or env_key).strip()

        monkeypatch.setitem(sys.modules, "tools", tools_pkg)
        monkeypatch.setitem(sys.modules, "tools.web_tools", web_tools)
        monkeypatch.setitem(sys.modules, "agent", agent_pkg)
        monkeypatch.setitem(sys.modules, "agent.web_search_registry", registry)
        monkeypatch.setitem(sys.modules, "agent.web_search_provider", provider_mod)
        return registered

    def test_run_checks_current_home_uses_get_provider_env_from_dotenv(self, monkeypatch):
        self._install_hermes_stubs(monkeypatch, env_key="sk-from-dotenv")
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        checks = smoke.run(parse_args(["--current-home"]))
        assert all(c.status == "PASS" for c in checks)
        assert [c.name for c in checks] == [
            "plugin registered",
            "API key available",
            "live web_search",
            "live web_extract",
            "long-query notice",
        ]

    def test_run_checks_isolated_paths_and_flags(self, monkeypatch):
        # 1. Missing provider
        self._install_hermes_stubs(monkeypatch, missing_mode=True)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        checks = smoke._run_checks(parse_args([]), isolated=True)
        assert len(checks) == 1 and checks[0].status == "FAIL"

        # 2. Isolated without API key skips live checks after free error checks
        self._install_hermes_stubs(monkeypatch)
        checks = smoke._run_checks(parse_args([]), isolated=True)
        assert [(c.name, c.status) for c in checks] == [
            ("plugin registered", "PASS"),
            ("missing-key error path (search)", "PASS"),
            ("missing-key error path (extract)", "PASS"),
            ("invalid-key error path", "PASS"),
            ("API key available", "SKIP"),
        ]

        # 3. --register + --skip-live with key present
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-live")
        registered = self._install_hermes_stubs(monkeypatch)
        checks = smoke._run_checks(parse_args(["--register", "--skip-live"]), isolated=True)
        assert len(registered) == 1
        assert checks[-1] == Check("live checks", "SKIP", "--skip-live")

        # 4. --quick skips long-query notice
        checks = smoke._run_checks(parse_args(["--quick"]), isolated=True)
        assert [c.name for c in checks][-2:] == ["live web_search", "live web_extract"]
