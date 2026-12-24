# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import hashlib
import os
import stat
import sys
from pathlib import Path


def build_checksum(dockerfile: Path, build_args: list[str]) -> str:
    context = dockerfile.parent
    digest = hashlib.sha256()

    def add_field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    def file_digest(path: Path) -> bytes:
        content = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(block)
        return content.digest()

    def add_directory(directory: Path) -> None:
        for path in sorted(directory.iterdir()):
            if path == context / ".git":
                continue
            mode = path.lstat().st_mode
            add_field(os.fsencode(path.relative_to(context).as_posix()))
            add_field(mode.to_bytes(4, "big"))
            if stat.S_ISLNK(mode):
                add_field(os.fsencode(os.readlink(path)))
            elif stat.S_ISREG(mode):
                add_field(file_digest(path))
            elif stat.S_ISDIR(mode):
                add_directory(path)
            else:
                raise ValueError(f"Unsupported Docker context entry: {path}")

    add_field(os.fsencode(dockerfile.name))
    add_field(file_digest(dockerfile))
    add_field(len(build_args).to_bytes(8, "big"))
    for argument in build_args:
        add_field(os.fsencode(argument))
    add_directory(context)
    return digest.hexdigest()


if __name__ == "__main__":
    print(build_checksum(Path(sys.argv[1]), sys.argv[2:]))
