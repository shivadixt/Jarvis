"""Command-line interface for running and benchmarking Layer 1 LiveAgent."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from liveagent.accessibility.uia_backend import WindowsUIABackend
from liveagent.actions.executor import ActionExecutor
from liveagent.actions.router import UnifiedBackendRouter
from liveagent.actions.validator import ActionValidator
from liveagent.actions.win32_input import Win32InputDriver
from liveagent.browser.playwright_backend import PlaywrightBrowserBackend
from liveagent.config import AppSettings, configure_logging
from liveagent.core.agent import AgentStepOutcome, DesktopAgent
from liveagent.core.telemetry import get_gpu_memory_mb, get_process_memory_mb
from liveagent.interfaces.backend import ControlSnapshot
from liveagent.reflex.matcher import ReflexMatcher
from liveagent.safety.confirmation import ConsoleConfirmationProvider
from liveagent.safety.kill_switch import KillSwitch
from liveagent.safety.policy import SafetyPolicyEngine
from liveagent.vision.capture import MssScreenCapturer
from liveagent.vision.ollama_adapter import OllamaVisionAdapter


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liveagent",
        description="Layer 1 local-first desktop AI agent (dry-run by default).",
    )
    parser.add_argument(
        "instruction",
        nargs="?",
        help="Single instruction to run (omit to start interactive session).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Disable dry-run mode and allow confirmed execution.",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=1,
        help="Target MSS monitor index (0 = all monitors, 1 = primary). Default: 1.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Display local config, RAM/VRAM usage, and Ollama health, then exit.",
    )
    parser.add_argument(
        "--unload",
        action="store_true",
        help="Unload the configured Ollama model from VRAM (keep_alive=0), then exit.",
    )
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Discover accessible controls from active browser CDP or foreground window, then exit.",
    )
    parser.add_argument(
        "--cdp-url",
        default=None,
        help="Local Chrome/Edge CDP URL (e.g. http://127.0.0.1:9222) for Playwright attach.",
    )
    parser.add_argument(
        "--browser-channel",
        choices=("chrome", "msedge", "chromium"),
        default=None,
        help="Installed browser channel for Playwright (default from config).",
    )
    parser.add_argument(
        "--no-structured",
        action="store_true",
        help="Disable Playwright/UIA structured backends and use pixel fallback only.",
    )
    return parser


def _print_status(settings: AppSettings, vision: OllamaVisionAdapter) -> None:
    health = vision.health_check()
    gpu = get_gpu_memory_mb()
    ram = get_process_memory_mb()
    print(f"Model         : {settings.ollama_model}")
    print(f"Dry-run       : {settings.dry_run}")
    print(f"Local-only    : {settings.local_only}")
    print(f"Kill hotkey   : {settings.emergency_stop_hotkey}")
    print(f"Structured    : {settings.structured_controls_enabled} (uia={settings.uia_backend})")
    print(f"Browser CDP   : {settings.browser_cdp_url or 'not configured'} (channel={settings.browser_channel})")
    print(f"Process RAM   : {ram:.2f} MiB")
    if gpu:
        print(f"GPU VRAM      : {gpu[0]} / {gpu[1]} MiB")
    else:
        print("GPU VRAM      : unavailable")
    print(f"Ollama server : {'reachable' if health.reachable else 'not reachable'}")
    if health.reachable:
        print(f"Model pulled  : {health.model_installed}")
        print(f"Loaded models : {', '.join(health.loaded_models) or 'none'}")
    elif health.error:
        print(f"Ollama detail : {health.error}")


def _print_controls(snapshots: list[ControlSnapshot]) -> None:
    if not snapshots:
        print("No accessible control snapshots available.")
        return
    for snap in snapshots:
        print(
            f"\n[{snap.backend.upper()}] {snap.context_title or '(untitled)'} "
            f"— {len(snap.elements)} controls ({snap.latency_ms:.1f} ms)"
            f"{' [truncated]' if snap.truncated else ''}"
        )
        for el in snap.elements[:30]:
            label = el.name or el.automation_id or "(unnamed)"
            print(f"  - {el.role}: {label!r}" + (f" [id={el.automation_id}]" if el.automation_id else ""))
        if len(snap.elements) > 30:
            print(f"  ... ({len(snap.elements) - 30} more)")


def _print_outcome(outcome: AgentStepOutcome) -> None:
    m = outcome.metrics
    tier = outcome.tier_used.value if outcome.tier_used else "none"
    backend = f" | Backend: {outcome.execution.backend_used}" if (outcome.execution and outcome.execution.backend_used) else ""
    print(f"[{outcome.status.upper()}] (tier={tier}) {outcome.message}")
    if outcome.action is not None:
        a = outcome.action
        print(
            f"  Action : {a.action_type.value} | Risk: {a.risk_category.value}"
            f"{backend} | Target: {a.target_description}"
        )
    print(
        f"  Timing : total={m.total_ms:.2f}ms "
        f"(reflex={m.reflex_ms:.3f}ms, capture={m.capture_ms:.2f}ms, "
        f"vlm={m.inference_ms:.2f}ms, exec={m.execution_ms:.2f}ms) | RAM={m.ram_mb:.1f} MiB"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    base_settings = AppSettings.from_env()
    updates: dict[str, object] = {
        "dry_run": not args.execute,
        "structured_controls_enabled": base_settings.structured_controls_enabled and not args.no_structured,
    }
    if args.cdp_url is not None:
        updates["browser_cdp_url"] = args.cdp_url
    if args.browser_channel is not None:
        updates["browser_channel"] = args.browser_channel
    settings = AppSettings(**{**base_settings.model_dump(), **updates})
    configure_logging(settings.log_level)

    # Fast path for one-shot Tier 1 reflex commands: zero Ollama/MSS/hotkey/Playwright/UIA overhead.
    if (
        args.instruction
        and not args.status
        and not args.unload
        and not args.controls
        and args.cdp_url is None
    ):
        if ReflexMatcher().match(args.instruction) is not None:
            executor = ActionExecutor(Win32InputDriver()) if args.execute else None
            fast_agent = DesktopAgent(settings, executor=executor)
            outcome = fast_agent.handle_instruction(args.instruction, monitor_id=args.monitor)
            _print_outcome(outcome)
            return 0 if outcome.status in {"executed", "dry_run"} else 1

    kill_switch = KillSwitch(hotkey=settings.emergency_stop_hotkey)
    validator = ActionValidator(max_timeout_seconds=max(settings.action_timeout_seconds, 30.0))
    browser_backend = PlaywrightBrowserBackend(
        cdp_url=settings.browser_cdp_url,
        channel=settings.browser_channel,
        local_only=settings.local_only,
        validator=validator,
        kill_switch=kill_switch,
    )
    uia_backend = WindowsUIABackend(
        backend=settings.uia_backend,
        validator=validator,
        kill_switch=kill_switch,
    )

    if args.controls:
        structured = [browser_backend, uia_backend] if settings.structured_controls_enabled else []
        router = UnifiedBackendRouter(
            structured_backends=structured,
            validator=validator,
            kill_switch=kill_switch,
        )
        try:
            _print_controls(router.discover_controls(max_elements=settings.uia_max_elements))
        finally:
            browser_backend.close()
        return 0

    with OllamaVisionAdapter(settings) as vision, browser_backend:
        if args.status:
            _print_status(settings, vision)
            return 0
        if args.unload:
            ok = vision.unload_model()
            print("Unloaded model from Ollama." if ok else "Failed to unload model.")
            return 0 if ok else 1

        capturer = MssScreenCapturer(default_max_dimension=settings.max_screenshot_dimension)
        driver = Win32InputDriver()
        pixel_executor = ActionExecutor(
            driver,
            validator=validator,
            capturer=capturer,
            kill_switch=kill_switch,
        )
        structured = [browser_backend, uia_backend] if settings.structured_controls_enabled else []
        router = UnifiedBackendRouter(
            structured_backends=structured,
            pixel_backend=pixel_executor,
            validator=validator,
            kill_switch=kill_switch,
        )
        agent = DesktopAgent(
            settings,
            capturer=capturer,
            vision_model=vision,
            validator=validator,
            policy=SafetyPolicyEngine(settings, kill_switch=kill_switch),
            confirmation=ConsoleConfirmationProvider(),
            executor=router,
            kill_switch=kill_switch,
            include_gpu_metrics=True,
        )

        with kill_switch:
            if args.instruction:
                outcome = agent.handle_instruction(args.instruction, monitor_id=args.monitor)
                _print_outcome(outcome)
                return 0 if outcome.status in {"executed", "dry_run"} else 1

            mode = "EXECUTE (confirmation enforced)" if args.execute else "DRY-RUN"
            ctrl_mode = "structured (Browser->UIA->Pixel)" if settings.structured_controls_enabled else "pixel-only"
            print(
                f"LiveAgent Layer 2 ready [{mode}, {ctrl_mode}] | "
                f"Emergency stop: {settings.emergency_stop_hotkey}"
            )
            print("Commands: '/status', '/controls', '/unload', '/reset-stop', '/reset-failures', 'quit'")
            while True:
                try:
                    raw = input("\nliveagent> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not raw:
                    continue
                if raw.lower() in {"exit", "quit"}:
                    break
                if raw == "/status":
                    _print_status(settings, vision)
                    continue
                if raw == "/controls":
                    _print_controls(router.discover_controls(max_elements=settings.uia_max_elements))
                    continue
                if raw == "/unload":
                    vision.unload_model()
                    continue
                if raw == "/reset-stop":
                    kill_switch.reset(confirm=True)
                    print("Kill switch reset.")
                    continue
                if raw == "/reset-failures":
                    agent.reset_failures()
                    print("Failure counter reset.")
                    continue

                outcome = agent.handle_instruction(raw, monitor_id=args.monitor)
                _print_outcome(outcome)

    return 0
