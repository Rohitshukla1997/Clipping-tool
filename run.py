"""Clipper single entrypoint runner.

Usage:
    python run.py                 # Start server and open browser
    python run.py youtube-login   # Authorize YouTube OAuth 2.0
"""

import hashlib
import os
import sys
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 14)


def get_venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _is_supported_version(version_tuple: tuple[int, int]) -> bool:
    return MIN_PYTHON <= version_tuple <= MAX_PYTHON


def _get_python_version(python_exe: str) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [python_exe, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        major, minor = out.split(".")
        return (int(major), int(minor))
    except Exception:
        return None


def _find_compatible_python() -> str | None:
    """Locate a Python 3.10-3.14 interpreter on the system."""
    candidates: list[str] = []
    for minor in (13, 12, 11, 14, 10):
        exe = shutil.which(f"python3.{minor}")
        if exe:
            candidates.append(exe)
    if os.name == "nt" and shutil.which("py"):
        for minor in (13, 12, 11, 14, 10):
            try:
                exe = subprocess.check_output(
                    ["py", f"-3.{minor}", "-c", "import sys; print(sys.executable)"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if exe:
                    candidates.append(exe)
            except Exception:
                pass
    for exe in candidates:
        ver = _get_python_version(exe)
        if ver and _is_supported_version(ver):
            return exe
    return None


def _requirements_hash() -> str:
    req_file = ROOT_DIR / "requirements.txt"
    return hashlib.sha256(req_file.read_bytes()).hexdigest()


def ensure_venv_and_reexec() -> None:
    """Ensures a compatible virtual environment exists and re-executes inside it if needed."""
    is_in_venv = (sys.prefix != sys.base_prefix) or ("VIRTUAL_ENV" in os.environ)
    if is_in_venv:
        return

    venv_python = get_venv_python()
    if venv_python.exists():
        venv_ver = _get_python_version(str(venv_python))
        if not venv_ver or not _is_supported_version(venv_ver):
            print(f"Existing .venv uses unsupported Python {venv_ver}; recreating...")
            shutil.rmtree(VENV_DIR, ignore_errors=True)

    if not venv_python.exists():
        if not _is_supported_version(sys.version_info[:2]):
            compat = _find_compatible_python()
            if not compat:
                print(
                    f"ERROR: Python {sys.version_info[0]}.{sys.version_info[1]} is not supported "
                    f"(dependencies like onnxruntime require Python 3.10-3.14).\n"
                    "Please install Python 3.13 (e.g. `pymanager install 3.13` or from python.org) and re-run."
                )
                sys.exit(1)
            print(f"Current Python {sys.version_info[0]}.{sys.version_info[1]} is unsupported; switching to {compat}...")
            sys.exit(subprocess.call([compat] + sys.argv))

        print("Creating virtual environment in .venv...")
        import venv
        venv.create(VENV_DIR, with_pip=True)

    marker = VENV_DIR / ".deps_installed"
    req_hash = _requirements_hash()
    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != req_hash:
        print("Installing requirements from requirements.txt...")
        pip_cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            str(ROOT_DIR / "requirements.txt"),
        ]
        try:
            subprocess.run(pip_cmd, check=True)
        except KeyboardInterrupt:
            print("\nInstallation cancelled.")
            sys.exit(130)
        marker.write_text(req_hash, encoding="utf-8")

    # Re-execute with venv python
    cmd = [str(venv_python)] + sys.argv
    sys.exit(subprocess.call(cmd))

def check_ffmpeg() -> bool:
    """Verify ffmpeg is installed or discoverable."""
    # Add winget package paths to PATH if on Windows
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            if winget_pkgs.exists():
                for p in winget_pkgs.glob("**/ffmpeg.exe"):
                    os.environ["PATH"] = f"{p.parent};{os.environ.get('PATH', '')}"
                    break

    found = shutil.which("ffmpeg")
    if not found:
        print("\n" + "!" * 60)
        print("WARNING: FFmpeg was not found in your system PATH.")
        print("Please install FFmpeg to process videos:")
        print("  Windows: winget install Gyan.FFmpeg")
        print("  macOS:   brew install ffmpeg")
        print("  Linux:   sudo apt install ffmpeg")
        print("!" * 60 + "\n")
        return False
    return True

def open_browser_delayed(url: str, delay: float = 1.5):
    """Opens browser after server has started listening."""
    def _open():
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    t = threading.Thread(target=_open, daemon=True)
    t.start()

def main():
    ensure_venv_and_reexec()

    if len(sys.argv) > 1 and sys.argv[1] == "--setup-only":
        return

    # Subcommand: youtube-login
    if len(sys.argv) > 1 and sys.argv[1] == "youtube-login":
        from clipper.youtube import run_desktop_auth_flow
        success = run_desktop_auth_flow()
        sys.exit(0 if success else 1)

    check_ffmpeg()

    url = "http://127.0.0.1:8000"
    print("\n" + "=" * 60)
    print("  🔥 Clipping Final Boss — Local AI Video & Stream Clipper")
    print(f"  👉 Open {url}")
    print("  🔒 Local only: bound to 127.0.0.1:8000")
    print("  ⌨️  Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    open_browser_delayed(url)

    import uvicorn
    uvicorn.run("clipper.api:app", host="127.0.0.1", port=8000, reload=False, log_level="info")

if __name__ == "__main__":
    main()
