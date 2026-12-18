"""Safe whitelisted Windows app and URL launcher (no shell=True, no arbitrary commands)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlparse

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppSpec:
    """Whitelisted application launch target."""

    canonical_name: str
    kind: str  # "exe" | "uri" | "url" | "folder"
    target: str
    window_title: str = ""
    fallback_exes: tuple[str, ...] = ()


APP_REGISTRY: dict[str, AppSpec] = {
    "notepad": AppSpec("notepad", "exe", "notepad.exe", window_title="Notepad"),
    "notes": AppSpec("notepad", "exe", "notepad.exe", window_title="Notepad"),
    "note": AppSpec("notepad", "exe", "notepad.exe", window_title="Notepad"),
    "camera": AppSpec("camera", "uri", "microsoft.windows.camera:", window_title="Camera"),
    "chrome": AppSpec(
        "chrome",
        "exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        window_title="Chrome",
        fallback_exes=(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", "chrome.exe"),
    ),
    "google chrome": AppSpec(
        "chrome",
        "exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        window_title="Chrome",
        fallback_exes=(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", "chrome.exe"),
    ),
    "browser": AppSpec(
        "chrome",
        "exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        window_title="Chrome",
        fallback_exes=(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", "chrome.exe"),
    ),
    "edge": AppSpec(
        "edge",
        "exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        window_title="Edge",
        fallback_exes=("msedge.exe",),
    ),
    "calculator": AppSpec("calculator", "exe", "calc.exe", window_title="Calculator"),
    "calc": AppSpec("calculator", "exe", "calc.exe", window_title="Calculator"),
    "paint": AppSpec("paint", "exe", "mspaint.exe", window_title="Paint"),
    "mspaint": AppSpec("paint", "exe", "mspaint.exe", window_title="Paint"),
    "explorer": AppSpec("explorer", "exe", "explorer.exe", window_title="File Explorer"),
    "files": AppSpec("explorer", "exe", "explorer.exe", window_title="File Explorer"),
    "file explorer": AppSpec("explorer", "exe", "explorer.exe", window_title="File Explorer"),
    "downloads": AppSpec("downloads", "folder", str(Path.home() / "Downloads"), window_title="Downloads"),
    "documents": AppSpec("documents", "folder", str(Path.home() / "Documents"), window_title="Documents"),
    "settings": AppSpec("settings", "uri", "ms-settings:", window_title="Settings"),
    "gmail": AppSpec("gmail", "url", "https://mail.google.com", window_title="Gmail"),
    "email": AppSpec("gmail", "url", "https://mail.google.com", window_title="Gmail"),
    "emails": AppSpec("gmail", "url", "https://mail.google.com", window_title="Gmail"),
    "mail": AppSpec("gmail", "url", "https://mail.google.com", window_title="Gmail"),
}

SITE_SHORTCUTS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "email": "https://mail.google.com",
    "emails": "https://mail.google.com",
    "mail": "https://mail.google.com",
    "outlook": "https://outlook.live.com",
    "chatgpt": "https://chatgpt.com",
    "whatsapp": "https://web.whatsapp.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "classroom": "https://classroom.google.com",
    "linkedin": "https://www.linkedin.com",
}


class AppLaunchError(RuntimeError):
    """Raised when launching a whitelisted app or URL fails validation or execution."""


def validate_web_url(url: str) -> str:
    """Ensure a URL uses http/https with a non-empty host (rejects javascript:/file:/data:)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AppLaunchError(f"Only http/https URLs are allowed, got: {url!r}")
    return cleaned


def resolve_app(name: str) -> AppSpec | None:
    """Look up a normalized whitelisted application name."""
    return APP_REGISTRY.get(name.strip().lower())


def resolve_site_url(name_or_url: str) -> str | None:
    """Resolve a known site shortcut or explicit http/https URL."""
    cleaned = name_or_url.strip()
    lowered = cleaned.lower()
    if lowered in SITE_SHORTCUTS:
        return SITE_SHORTCUTS[lowered]
    if lowered.startswith(("http://", "https://")):
        return validate_web_url(cleaned)
    if "." in cleaned and " " not in cleaned and not cleaned.startswith("."):
        return validate_web_url(f"https://{cleaned}")
    return None


def find_chrome_executable() -> str | None:
    """Locate the user's installed Google Chrome executable if available."""
    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return shutil.which("chrome.exe") or shutil.which("chrome")


def build_gmail_compose_url(
    *,
    subject: str,
    body: str,
    to: str = "",
) -> str:
    """Build a safe, pre-filled Gmail Compose URL that opens in the user's existing Chrome profile."""
    params: dict[str, str] = {
        "view": "cm",
        "fs": "1",
        "su": subject.strip()[:200],
        "body": body.strip()[:1500],
    }
    if to.strip():
        params["to"] = to.strip()[:200]
    return f"https://mail.google.com/mail/?{urlencode(params)}"


def open_url_in_user_browser(url: str) -> str:
    """Open an http/https URL directly in the user's normal Chrome profile (no cookie access)."""
    safe_url = validate_web_url(url)
    chrome_exe = find_chrome_executable()
    if chrome_exe is not None:
        subprocess.Popen([chrome_exe, safe_url], shell=False)
        logger.info("Opened URL in installed Chrome: %s", urlparse(safe_url).hostname)
        return f"Opened {urlparse(safe_url).hostname} in your Chrome"
    webbrowser.open(safe_url)
    logger.info("Opened URL in default browser: %s", urlparse(safe_url).hostname)
    return f"Opened {urlparse(safe_url).hostname} in default browser"


def _resolve_exe_path(spec: AppSpec) -> str:
    if Path(spec.target).is_file() or shutil.which(spec.target):
        return spec.target
    for alt in spec.fallback_exes:
        if Path(alt).is_file() or shutil.which(alt):
            return alt
    raise AppLaunchError(f"Executable not found for '{spec.canonical_name}'")


def open_app(name: str) -> str:
    """Launch a whitelisted Windows application, folder, URI, or website safely."""
    spec = resolve_app(name)
    if spec is None:
        raise AppLaunchError(f"Application '{name}' is not in the safe launcher allowlist")

    if spec.kind == "url":
        return open_url_in_user_browser(spec.target)

    if spec.kind == "uri":
        if sys.platform != "win32":
            raise AppLaunchError(f"Windows URI '{spec.target}' requires Windows")
        os.startfile(spec.target)  # noqa: S606 - strictly whitelisted URI scheme
        return f"Opened {spec.canonical_name}"

    if spec.kind == "folder":
        if not Path(spec.target).exists():
            raise AppLaunchError(f"Folder not found: {spec.target}")
        if sys.platform != "win32":
            raise AppLaunchError("Folder launch requires Windows")
        os.startfile(spec.target)  # noqa: S606 - strictly whitelisted user folder
        return f"Opened {spec.canonical_name} folder"

    exe_path = _resolve_exe_path(spec)
    subprocess.Popen([exe_path], shell=False)
    return f"Opened {spec.canonical_name}"
