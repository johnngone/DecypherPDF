"""Single-file 7z originals; verify extracted bytes before removing any source."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .files import sha256


def executable():
    command = shutil.which("7zz") or shutil.which("7z")
    if not command and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "")) / "7-Zip/7z.exe"
        if candidate.is_file():
            command = str(candidate)
    if not command:
        raise ValueError("7z archiving requires the 7zz or 7z executable")
    return command


def run(arguments, check=lambda: None, **kwargs):
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([executable(), *arguments], stderr=errors, **kwargs)
        try:
            while process.poll() is None:
                check()
                time.sleep(0.1)
            if process.returncode:
                raise OSError("7z operation failed; original retained")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def extract(archive, destination, check=lambda: None):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".extracting")
    try:
        # Archives created by this app contain exactly one source member.
        with temporary.open("wb") as stream:
            run(["x", "-so", "-bd", "-y", "--", str(archive)], check, stdout=stream)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def verify(archive, expected, check=lambda: None):
    with tempfile.TemporaryDirectory(
        prefix="archive-verify-", dir=Path(archive).parent
    ) as folder:
        restored = extract(archive, Path(folder) / "original", check)
        if sha256(restored) != expected:
            raise OSError("7z original failed extracted SHA-256 verification")


def prepare(snapshot, archive, level, expected, check=lambda: None, member_name=None):
    if archive.exists():
        verify(archive, expected, check)
        return archive
    temporary = archive.with_name(archive.name + ".partial")
    temporary.unlink(missing_ok=True)
    try:
        with snapshot.open("rb") as source:
            run(
                [
                    "a",
                    "-t7z",
                    f"-mx={level}",
                    "-mmt=1",
                    "-bd",
                    "-y",
                    "-si" + (member_name or snapshot.name),
                    str(temporary),
                ],
                check,
                stdin=source,
                stdout=subprocess.DEVNULL,
            )
        verify(temporary, expected, check)
        os.replace(temporary, archive)
        return archive
    finally:
        temporary.unlink(missing_ok=True)


def verify_set(archive, members, check=lambda: None):
    """Verify a solid archive in one decompression pass, without extracting paths."""
    expected = {f"{i:04d}/{m['name']}": m["sha256"] for i, m in enumerate(members, 1)}
    with tempfile.TemporaryFile(dir=Path(archive).parent) as listing:
        run(["l", "-ba", "-slt", "-sccUTF-8", "--", str(archive)], check, stdout=listing)
        listing.seek(0)
        entries = listing.read().decode("utf-8-sig").replace("\r\n", "\n")
    files = {}
    for block in entries.split("\n\n"):
        fields = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        if not fields or fields.get("Folder") == "+" or fields.get("Attributes", "").startswith("D"):
            continue
        name = fields.get("Path", "").replace("\\", "/")
        size = fields.get("Size", "")
        if name in files or name not in expected or not size.isascii() or not size.isdecimal():
            raise OSError("Unexpected member in original archive")
        files[name] = int(size)
    if files.keys() != expected.keys():
        raise OSError("Original archive is missing source members")
    with tempfile.TemporaryFile(dir=Path(archive).parent) as payload:
        run(["x", "-so", "-bd", "--", str(archive)], check, stdout=payload)
        payload.seek(0)
        for name, size in files.items():
            checksum = hashlib.sha256()
            while size:
                check()
                chunk = payload.read(min(size, 1024 * 1024))
                if not chunk:
                    raise OSError("Original archive data is shorter than expected")
                size -= len(chunk)
                checksum.update(chunk)
            if checksum.hexdigest() != expected[name]:
                raise OSError(f"Archive member {name} failed verification")
        if payload.read(1):
            raise OSError("Original archive has excess data")


def bundle_archive(members, archive, level=9, check=lambda: None):
    with tempfile.TemporaryDirectory(dir=archive.parent) as scratch:
        root = Path(scratch)
        partial = root / "original.7z"
        for i, member in enumerate(members, 1):
            name = member["name"]
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError("Invalid source name")
            directory = root / f"{i:04d}"
            directory.mkdir()
            try:
                os.link(member["path"], directory / name)
            except OSError:
                shutil.copyfile(member["path"], directory / name)
        run(
            [
                "a",
                "-t7z",
                f"-mx={level}",
                "-mmt=1",
                "-bd",
                "--",
                str(partial),
                *[f"{i + 1:04d}" for i in range(len(members))],
            ],
            check,
            cwd=root,
            stdout=subprocess.DEVNULL,
        )
        verify_set(partial, members, check)
        os.replace(partial, archive)
    return archive
