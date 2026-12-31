"""Optional per-file page-cache release without changing file contents."""
import logging
import os

_logger = logging.getLogger(__name__)
_warned = False


def release_file_cache(path, sync=False):
    """Advise dropping this file's cached pages after an eager read/write.

    Enabled only by DD_RELEASE_FILE_CACHE=1. For newly written files, sync=True
    flushes dirty pages before DONTNEED; no data is truncated or rewritten.
    Unsupported filesystems/platforms keep the original I/O behavior.
    """
    global _warned
    if os.environ.get("DD_RELEASE_FILE_CACHE") != "1":
        return
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            if sync:
                os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (AttributeError, OSError, NotImplementedError) as error:
        if not _warned:
            _warned = True
            _logger.warning("Per-file page-cache release unavailable; keeping normal I/O: %s", error)
