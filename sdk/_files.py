"""No-clobber file publication shared by local and HTTP synthesis."""

from contextlib import contextmanager
import os
from pathlib import Path
import secrets


@contextmanager
def _new_file(path):
    path = Path(path).absolute()
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("write generated artifacts outside the source tree")
    directory = os.open(path.parent.resolve(strict=True), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    name = path.name
    part = ".av-" + secrets.token_hex(16) + ".part"
    identity = None

    def owned():
        try:
            return identity is not None and os.path.samestat(
                identity, os.stat(part, dir_fd=directory, follow_symlinks=False))
        except FileNotFoundError:
            return False

    try:
        try:
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("output already exists")
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as output:
            identity = os.fstat(fd)
            yield output
        if not owned():
            raise OSError("staging file changed")
        os.link(part, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
    finally:
        try:
            if owned():
                os.unlink(part, dir_fd=directory)
        finally:
            os.close(directory)
