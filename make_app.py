# SPDX-License-Identifier: Apache-2.0
"""Build a local macOS window for an installed C6 model. No downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = "Qwen 35B.app"


def build(output, launcher, python, base, *, window=None, test=False):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("Use native Python on an Apple silicon Mac")
    if (
        platform.mac_ver()[0].split(".")[0].isdigit()
        and int(platform.mac_ver()[0].split(".")[0]) < 14
    ):
        raise ValueError("The optional app requires macOS 14 or newer")
    if output.suffix != ".app" or os.path.lexists(output):
        raise ValueError("Choose a new .app name. This command never replaces an app.")
    if not all(
        p.is_file() and p.is_absolute() and os.access(p, os.X_OK)
        for p in (launcher, python)
    ):
        raise ValueError("Install the chat environment first")
    if launcher.is_symlink():
        raise ValueError("Use the original launcher")
    if subprocess.run(
        ["/usr/bin/xcode-select", "-p"], check=False, capture_output=True
    ).returncode:
        raise ValueError(
            "The optional app requires Apple’s command line developer tools"
        )
    output = output.parent.resolve(strict=True) / output.name
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        folder = Path(scratch)
        app = folder / APP
        contents = app / "Contents"
        binary = contents / "MacOS/QwenChat"
        resources = contents / "Resources"
        resources.mkdir(parents=True)
        binary.parent.mkdir()
        settings = {
            "launcher": str(launcher),
            "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
            "python": str(python),
            "base": str(base) if base else None,
        }
        (resources / "Host.json").write_text(json.dumps(settings))
        shutil.copyfile(ROOT / "app_host.py", resources / "app_host.py")
        plist = {
            "CFBundleDevelopmentRegion": "en",
            "CFBundleDisplayName": "Qwen 35B",
            "CFBundleExecutable": binary.name,
            "CFBundleIconFile": "AppIcon",
            "CFBundleIdentifier": "local.qwen35.c6.chat" + (".qa" if test else ""),
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleName": "Qwen 35B",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": "0.1",
            "CFBundleVersion": "3",
            "LSMinimumSystemVersion": "14.0",
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
            "NSDocumentsFolderUsageDescription": "Read the local Qwen installation you chose.",
            "NSRemovableVolumesUsageDescription": "Read C6 weights from your model drive.",
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
        subprocess.run(
            [
                "/usr/bin/xcrun",
                "swiftc",
                "-swift-version",
                "5",
                "-j",
                "1",
                "-target",
                "arm64-apple-macosx14.0",
                "-framework",
                "AppKit",
                "-framework",
                "WebKit",
                *(["-D", "QWEN_TEST"] if test else []),
                str(window or ROOT / "ChatWindow.swift"),
                "-o",
                str(binary),
            ],
            check=True,
        )
        icons = folder / "AppIcon.iconset"
        icons.mkdir()
        subprocess.run([str(binary), "--iconset", str(icons)], check=True)
        subprocess.run(
            [
                "/usr/bin/iconutil",
                "-c",
                "icns",
                str(icons),
                "-o",
                str(resources / "AppIcon.icns"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "/usr/bin/codesign",
                "--force",
                "--sign",
                "-",
                "--timestamp=none",
                str(app),
            ],
            check=True,
        )
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--strict", str(app)], check=True
        )
        if os.path.lexists(output):
            raise FileExistsError(output)
        app.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base",
        type=Path,
        help="Data folder containing the installed or locally built c6 model",
    )
    parser.add_argument("--out", type=Path, default=ROOT / APP, help="New .app path")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    import prepare

    base = prepare.base_path(args.base)
    catalog, _ = prepare.verified(prepare.KIT)
    prepare.require_file(base / "c6/packed.json", catalog["templates"]["c6"])
    if (base / "c6").is_symlink() or os.path.lexists(base / "c6" / prepare.PENDING):
        raise ValueError("Finish installing C6 in a regular model folder first")
    if args.out.resolve().is_relative_to(base) or args.out.resolve().is_relative_to(
        prepare.KIT
    ):
        raise ValueError("Keep the app outside the model and kit directories")
    target = build(args.out, ROOT / "qwen-mac", prepare.KIT / ".venv/bin/python", base)
    print(f"Built {target}")
    print("Keep the installation in place. Use File → Choose Model Folder to move between C6 copies.")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Could not build Qwen 35B.app. {exc}") from None
