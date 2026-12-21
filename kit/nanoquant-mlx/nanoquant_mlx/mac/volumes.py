"""Optional checkout-local binding of project data to a known mounted volume."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

RESERVE = 12 << 30
CONFIG = ".model-volume.json"


def disk_uuid(mount):
    info = plistlib.loads(
        subprocess.check_output(
            ["/usr/sbin/diskutil", "info", "-plist", str(mount)],
            stderr=subprocess.DEVNULL,
        )
    )
    if info.get("MountPoint") != str(mount) or info.get("Internal") is not False:
        raise ValueError("Expected an external mounted volume")
    return UUID(info["VolumeUUID"])


@dataclass(frozen=True)
class Binding:
    project: Path
    mount: Path
    data: Path
    volume_id: UUID
    device: int

    def verify(self):
        if not self.mount.is_mount() or self.mount.stat().st_dev != self.device:
            raise ValueError("The project SSD was disconnected or replaced")
        for name in ("artifacts", "tmp"):
            link, target = self.project / name, self.data / name
            if not (
                link.is_symlink()
                and link.resolve(strict=True) == target
                and target.is_dir()
                and target.stat().st_dev == self.device
            ):
                raise ValueError(f"Wrong project SSD location for {name}")

    def require_destination(self, path):
        self.verify()
        directory = Path(path).expanduser().resolve(strict=True)
        if not (
            directory.is_dir()
            and directory.is_relative_to(self.mount)
            and directory.stat().st_dev == self.device
        ):
            raise ValueError(
                "Choose an existing destination on the verified project SSD"
            )
        return directory


def binding(project=None):
    """Other checkouts, including standalone wheels, need no machine-specific file."""
    root = Path(project or Path.cwd()).resolve()
    config = root / CONFIG
    if not os.path.lexists(config):
        return None
    try:
        if config.is_symlink() or not config.is_file() or config.stat().st_size > 4096:
            raise ValueError("Invalid volume binding")
        cfg = json.loads(config.read_bytes())
        mount = Path(cfg["mount"])
        data = mount / cfg["directory"]
        uid = UUID(cfg["uuid"])
        if (
            not mount.is_absolute()
            or mount.resolve(strict=True) != mount
            or not mount.is_mount()
            or data.parent != mount
            or data.name != cfg["directory"]
            or data.is_symlink()
            or disk_uuid(mount) != uid
        ):
            raise ValueError("Unexpected drive or project directory")
        item = Binding(root, mount, data, uid, mount.stat().st_dev)
        item.verify()
        return item
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        plistlib.InvalidFileException,
        subprocess.CalledProcessError,
    ) as exc:
        raise ValueError(
            f"Connect the original project SSD and check {CONFIG}. {exc}"
        ) from exc


def check_volumes(paths, *, reserve=RESERVE):
    """Check each distinct filesystem, including the internal swap volume."""
    devices = {}
    for path in paths:
        device = Path(path).stat().st_dev
        if device not in devices:
            free = shutil.disk_usage(path).free
            if free < reserve:
                raise ValueError(
                    f"Disk reserve reached on the volume containing {path}"
                )
            devices[device] = free
    return tuple(devices.values())


if __name__ == "__main__":
    try:
        binding()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
