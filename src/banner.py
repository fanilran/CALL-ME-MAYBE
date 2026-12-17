"""Animated title, pinned at the top while the program runs."""
import shutil
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

BANNER = r"""
  ____    _    _     _       __  __ _____   __  __    _ __   ______  _____
 / ___|  / \  | |   | |     |  \/  | ____| |  \/  |  / \\ \ / / __ )| ____|
| |     / _ \ | |   | |     | |\/| |  _|   | |\/| | / _ \\ V /|  _ \|  _|
| |___ / ___ \| |___| |___  | |  | | |___  | |  | |/ ___ \| | | |_) | |___
 \____/_/   \_\_____|_____| |_|  |_|_____| |_|  |_/_/   \_\_| |____/|_____|
"""
COLORS = ["31", "33", "32", "36", "34", "35"]


def _frame(lines: list[str], color: str) -> str:
    """Return the text drawing the title at the top of the screen."""
    rows = "".join(
        f"\033[{row};1H{line}" for row, line in enumerate(lines, 1))
    return f"\033[1;{color}m{rows}\033[0m"


@contextmanager
def animated_banner(delay: float = 1.0) -> Iterator[None]:
    """Change the title color every delay seconds during the with block."""
    art = BANNER.strip("\n").splitlines()
    width = max(len(line) for line in art)
    size = shutil.get_terminal_size()
    top = len(art) + 2
    if (not sys.stdout.isatty() or size.columns <= width
            or size.lines <= top + 3):
        print(BANNER)
        yield
        return

    pad = " " * ((size.columns - width) // 2)
    lines = [pad + line for line in art]
    stop = threading.Event()

    def animate() -> None:
        i = 0
        while not stop.wait(delay):
            i += 1
            color = COLORS[i % len(COLORS)]
            # save the cursor, draw the title, restore the cursor
            sys.stdout.write(f"\0337{_frame(lines, color)}\0338")
            sys.stdout.flush()

    # clear, draw, then keep scrolling below the title
    sys.stdout.write(
        f"\033[2J{_frame(lines, COLORS[0])}\033[{top}r\033[{top};1H")
    sys.stdout.flush()
    thread = threading.Thread(target=animate, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sys.stdout.write("\0337\033[r\0338")
        sys.stdout.flush()
