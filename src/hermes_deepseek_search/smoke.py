"""End-to-end smoke test against a real Hermes Agent install.

It must run with Hermes' own interpreter so Hermes' modules are importable. Once the plugin is enabled, Hermes
picks that interpreter itself::

    hermes web-deepseek smoke                  # isolated (default)
    hermes web-deepseek smoke --current-home

On Hermes 0.21 with a fixed venv, ``~/.hermes/hermes-agent/venv/bin/python -m hermes_deepseek_search.smoke`` also
works.

Isolated mode points ``HERMES_HOME`` at a throwaway directory whose config selects ``deepseek``, enables the
``web-deepseek`` plugin and turns Hermes' keyless rescue OFF — otherwise a failing provider is silently answered
by another vendor. Live checks cost about 3 successful requests (~$0.00225); failed requests are not billed.
Exit codes: 0 all passed, 1 a check failed, 2 Hermes is not importable.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from hermes_deepseek_search import __version__
from hermes_deepseek_search.core import API_KEY_ENV

PLUGIN_ID = "web-deepseek"
PROVIDER_NAME = "deepseek"
_INVALID_KEY = "sk-invalid-hermes-deepseek-smoke"
_LONG_QUERY = " ".join(["deepseek"] * 20)  # 179 chars → forces the 128-char truncation notice
_METADATA_MARK = "relevance "  # every DeepSeek row ends with "[… relevance x.y/3 …]"
_KEY_SENTINEL = "__HERMES_DEEPSEEK_KEY__:"
_HERMES_MISSING = "Hermes Agent is not importable ({exc}). Run it through Hermes instead: hermes web-deepseek smoke"
_MIRROR_IGNORE = (
    ".git",
    ".venv",
    "__pycache__",
    "tests",
    "docs",
    "dist",
    ".env",
    ".env.*",
    "bench",
    ".pytest_cache",
    ".ruff_cache",
)

Status = Literal["PASS", "FAIL", "SKIP"]


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: Status
    detail: str = ""

    def line(self) -> str:
        return f"[{self.status}] {self.name}" + (f" — {self.detail}" if self.detail else "")


def isolated_config_text() -> str:
    """config.yaml for the throwaway home: select deepseek for both tools, enable the plugin, no rescue."""
    return (
        "web:\n"
        f"  backend: {PROVIDER_NAME}\n"
        "  keyless_fallback: false\n"
        "  keyless_rescue: false\n"
        "plugins:\n"
        "  enabled:\n"
        f"    - {PLUGIN_ID}\n"
    )


def plugin_dir_to_mirror() -> Path | None:
    """The directory-plugin checkout this package runs from, when Hermes has no other way to find it.

    Isolated mode uses a throwaway ``HERMES_HOME``, where a directory install (``~/.hermes/plugins/web-deepseek``)
    is invisible unless it is copied in. A copy is not needed when the pip entry point is installed."""
    if any(ep.name == PLUGIN_ID for ep in importlib.metadata.entry_points(group="hermes_agent.plugins")):
        return None
    root = Path(__file__).resolve().parents[2]  # <root>/src/hermes_deepseek_search/smoke.py
    return root if (root / "plugin.yaml").is_file() else None


def _rescued(payload: dict[str, Any]) -> str:
    """Non-empty description when Hermes answered with another backend instead of deepseek."""
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    served, origin = data.get("served_by"), data.get("rescued_from")
    if not (served or origin):
        return ""
    return f"served by {served!r} (rescued from {origin!r}): {data.get('backend_error', '')}".strip()


def evaluate_search(payload: dict[str, Any], name: str = "live web_search") -> Check:
    if payload.get("success") is not True:
        return Check(name, "FAIL", f"error: {payload.get('error')}")
    rescued = _rescued(payload)
    if rescued:
        return Check(name, "FAIL", rescued)
    web = (payload.get("data") or {}).get("web")
    if not isinstance(web, list) or not web:
        return Check(name, "FAIL", "no results returned")
    required = ("title", "url", "description", "position")
    if any(not isinstance(r, dict) or any(k not in r for k in required) for r in web):
        return Check(name, "FAIL", f"a result row is missing one of {required}")
    if not any(_METADATA_MARK in str(r["description"]) for r in web):
        return Check(name, "FAIL", "descriptions lack the DeepSeek metadata line — another backend served this")
    return Check(name, "PASS", f"{len(web)} results; top: {str(web[0]['title'])[:70]!r}")


def evaluate_extract(
    payload: dict[str, Any], name: str = "live web_extract", *, rescue_possible: bool = False
) -> Check:
    if payload.get("success") is False:
        return Check(name, "FAIL", f"error: {payload.get('error')}")
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return Check(name, "FAIL", "no results returned")
    first = results[0] if isinstance(results[0], dict) else {}
    if first.get("error"):
        return Check(name, "FAIL", f"error: {first['error']}")
    content = str(first.get("content") or "")
    if not content:
        return Check(name, "FAIL", "empty content")
    note = " (source unverified: keyless rescue may be on)" if rescue_possible else ""
    return Check(name, "PASS", f"{len(content):,} chars{note}")


def evaluate_search_error(payload: dict[str, Any], needle: str, name: str) -> Check:
    rescued = _rescued(payload)
    if rescued:
        return Check(name, "FAIL", f"expected a deepseek error but {rescued}")
    error = str(payload.get("error", ""))
    if payload.get("success") is False and needle in error:
        return Check(name, "PASS", error[:120])
    return Check(name, "FAIL", f"expected an error containing {needle!r}, got {json.dumps(payload)[:200]}")


def evaluate_extract_error(payload: dict[str, Any], needle: str, name: str) -> Check:
    results = payload.get("results")
    first = results[0] if isinstance(results, list) and results and isinstance(results[0], dict) else {}
    error = str(first.get("error") or payload.get("error") or "")
    if needle in error:
        return Check(name, "PASS", error[:120])
    return Check(name, "FAIL", f"expected an error containing {needle!r}, got {json.dumps(payload)[:200]}")


def evaluate_notice(payload: dict[str, Any], name: str = "long-query notice") -> Check:
    if payload.get("success") is True and not _rescued(payload) and "notice" in payload:
        return Check(name, "PASS", str(payload["notice"])[:120])
    return Check(name, "FAIL", f"no 'notice' in response: {json.dumps(payload)[:200]}")


def summarize(checks: Sequence[Check]) -> tuple[str, int]:
    """``("N passed, M failed, K skipped", exit_code)``; exit 1 when anything failed."""
    counts = {s: sum(c.status == s for c in checks) for s in ("PASS", "FAIL", "SKIP")}
    text = f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
    return text, (1 if counts["FAIL"] else 0)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m hermes_deepseek_search.smoke", description=__doc__.splitlines()[0])
    p.add_argument(
        "--current-home", action="store_true", help="test the real HERMES_HOME/config instead of a throwaway home"
    )
    p.add_argument(
        "--register", action="store_true", help="register the provider directly instead of via entry-point discovery"
    )
    p.add_argument("--skip-live", action="store_true", help="skip billable live checks (search/extract/notice)")
    p.add_argument("--quick", action="store_true", help="skip the long-query notice check (one request fewer)")
    p.add_argument("--query", default="DeepSeek API release notes", help="live search query")
    p.add_argument("--url", default="https://example.com", help="live extract URL")
    p.add_argument("--keep-home", action="store_true", help="do not delete the isolated home afterwards")
    return p.parse_args(argv)


def _check_hermes_importable() -> None:
    """Verify Hermes modules are findable without importing them before isolated ``HERMES_HOME`` is set."""
    for fullname in ("tools.web_tools", "agent.web_search_registry"):
        if fullname in sys.modules:
            if sys.modules[fullname] is None:
                raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
            continue
        pkg, _, _ = fullname.partition(".")
        if pkg in sys.modules:
            mod = sys.modules[pkg]
            if mod is None:
                raise ModuleNotFoundError(f"No module named {pkg!r}", name=pkg)
            search_paths = getattr(mod, "__path__", None)
        else:
            pkg_spec = importlib.util.find_spec(pkg)
            if pkg_spec is None:
                raise ModuleNotFoundError(f"No module named {pkg!r}", name=pkg)
            search_paths = pkg_spec.submodule_search_locations
        if search_paths is None or importlib.machinery.PathFinder.find_spec(fullname, list(search_paths)) is None:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        _check_hermes_importable()
    except ImportError as exc:
        print(_HERMES_MISSING.format(exc=exc))
        return 2
    return _report(args)


def _report(args: argparse.Namespace) -> int:
    try:
        checks = run(args)
    except ImportError as exc:
        print(_HERMES_MISSING.format(exc=exc))
        return 2
    mode = "current home" if args.current_home else "isolated home (keyless rescue off)"
    print(f"Hermes Agent {_hermes_version()} · hermes-deepseek-search {__version__} · {mode}")
    for check in checks:
        print(check.line())
    text, code = summarize(checks)
    print(text)
    return code


def _hermes_version() -> str:
    try:
        import hermes_cli

        return str(getattr(hermes_cli, "__version__", "unknown"))
    except Exception:
        return "unknown"


def _resolve_key_from_real_home() -> str:
    """DEEPSEEK_API_KEY as Hermes sees it in the REAL home (env, then <home>/.env), read in a child process so
    no config cache leaks into the isolated run. Never printed."""
    code = (
        "import json; "
        "from agent.web_search_provider import get_provider_env as g; "
        f"print({_KEY_SENTINEL!r} + json.dumps((g({API_KEY_ENV!r}) or '').strip()))"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    for line in reversed(out.stdout.splitlines()):
        if line.startswith(_KEY_SENTINEL):
            try:
                value = json.loads(line[len(_KEY_SENTINEL) :])
            except ValueError:
                return ""
            return value.strip() if isinstance(value, str) else ""
    return ""


def run(args: argparse.Namespace) -> list[Check]:
    isolated = not args.current_home
    prev_hermes_home = os.environ.get("HERMES_HOME")
    prev_api_key = os.environ.get(API_KEY_ENV)
    home: str | None = None
    try:
        if isolated and not os.environ.get(API_KEY_ENV, "").strip():
            key = _resolve_key_from_real_home()
            if key:
                os.environ[API_KEY_ENV] = key
        if isolated:
            home = tempfile.mkdtemp(prefix="deepseek-smoke-")
            with open(os.path.join(home, "config.yaml"), "w", encoding="utf-8") as fh:
                fh.write(isolated_config_text())
            plugin_dir = plugin_dir_to_mirror()
            if plugin_dir is not None and not args.register:
                shutil.copytree(
                    plugin_dir,
                    os.path.join(home, "plugins", PLUGIN_ID),
                    ignore=shutil.ignore_patterns(*_MIRROR_IGNORE),
                )
            os.environ["HERMES_HOME"] = home
        return _run_checks(args, isolated=isolated)
    finally:
        if prev_hermes_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = prev_hermes_home
        if prev_api_key is None:
            os.environ.pop(API_KEY_ENV, None)
        else:
            os.environ[API_KEY_ENV] = prev_api_key
        if home and not args.keep_home:
            shutil.rmtree(home, ignore_errors=True)


def _run_checks(args: argparse.Namespace, *, isolated: bool) -> list[Check]:
    import tools.web_tools as web_tools
    from agent import web_search_registry as registry
    from agent.web_search_provider import get_provider_env
    from tools.web_tools import web_extract_tool, web_search_tool

    from hermes_deepseek_search.hermes._sync import run_sync

    if args.register:
        from hermes_deepseek_search.hermes.provider import DeepSeekWebSearchProvider

        registry.register_provider(DeepSeekWebSearchProvider())
    checks: list[Check] = []
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key and not isolated:
        key = (get_provider_env(API_KEY_ENV) or "").strip()

    def search(query: str) -> dict[str, Any]:
        return json.loads(web_search_tool(query, limit=5))

    def extract(url: str) -> dict[str, Any]:
        return json.loads(run_sync(lambda: web_extract_tool([url])))

    # The first tool call triggers Hermes plugin discovery; error-path calls are free (nothing billable succeeds).
    missing_search: dict[str, Any] = {}
    missing_extract: dict[str, Any] = {}
    if isolated:
        os.environ.pop(API_KEY_ENV, None)
        missing_search = search("deepseek smoke missing key")
        missing_extract = extract(args.url)
    ensure_discovered = getattr(web_tools, "_ensure_web_plugins_loaded", None)  # Hermes 0.21-0.22, idempotent
    if ensure_discovered is not None:
        ensure_discovered()  # --current-home makes no tool call first, so discovery may not have run yet
    provider = registry.get_provider(PROVIDER_NAME)
    if provider is None:
        checks.append(
            Check(
                "plugin registered",
                "FAIL",
                f"no '{PROVIDER_NAME}' provider — install the plugin into Hermes (see README) and add "
                f"'{PLUGIN_ID}' to plugins.enabled (or pass --register)",
            )
        )
        return checks
    how = "registered directly (--register)" if args.register else "via plugin discovery"
    checks.append(Check("plugin registered", "PASS", f"{PROVIDER_NAME} {how}"))

    if isolated:
        needle = f"{API_KEY_ENV} is not set"
        checks.append(evaluate_search_error(missing_search, needle, "missing-key error path (search)"))
        checks.append(evaluate_extract_error(missing_extract, needle, "missing-key error path (extract)"))
        os.environ[API_KEY_ENV] = _INVALID_KEY
        checks.append(evaluate_search_error(search("deepseek smoke invalid key"), "HTTP 401", "invalid-key error path"))
        if key:
            os.environ[API_KEY_ENV] = key
        else:
            os.environ.pop(API_KEY_ENV, None)

    if not key:
        checks.append(Check("API key available", "SKIP", f"{API_KEY_ENV} not set — live checks skipped"))
        return checks
    checks.append(Check("API key available", "PASS", "present (value not shown)"))
    if args.skip_live:
        checks.append(Check("live checks", "SKIP", "--skip-live"))
        return checks
    checks.append(evaluate_search(search(args.query)))
    checks.append(evaluate_extract(extract(args.url), rescue_possible=not isolated))
    if not args.quick:
        checks.append(evaluate_notice(search(_LONG_QUERY)))
    return checks


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
