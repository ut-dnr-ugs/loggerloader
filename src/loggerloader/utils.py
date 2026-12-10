import logging
from pathlib import Path
from typing import Optional, Union


def _parse_level(lvl: Union[int, str]) -> int:
    """Normalize string or int log level into a numeric logging level."""
    if isinstance(lvl, int):
        return lvl
    numeric = logging.getLevelName(str(lvl).strip().upper())
    if not isinstance(numeric, int):
        raise ValueError(f"Invalid log level: {lvl!r}")
    return numeric


def configure_logging(
    log_file: Optional[Union[str, Path]] = None,
    level: Union[int, str] = logging.INFO,
    console_level: Optional[Union[int, str]] = logging.WARNING,
    root_level: Union[int, str] = logging.WARNING,
    clear_file: bool = True,
    console: bool = True,
) -> logging.Logger:
    """
    Configure console and optional file logging for ``loggerloader`` in scripts and notebooks.

    Parameters
    ----------
    log_file : str or Path, optional
        Path to a log file. If None, logs are written to the console only.
    level : int or str, default logging.INFO
        Logging threshold for ``loggerloader`` modules and the file handler
        (e.g., ``logging.INFO``, ``"DEBUG"``).
    console_level : int or str, optional, default logging.WARNING
        Logging threshold for console output. Defaults to ``logging.WARNING`` so
        ``INFO`` messages stay in ``log_file`` while warnings/errors print to console.
        If None, falls back to ``level``.
    root_level : int or str, default logging.WARNING
        Logging threshold for the root logger to suppress verbose third-party libraries
        (such as ``matplotlib`` or ``urllib3``).
    clear_file : bool, default True
        If True, overwrite (truncate) ``log_file`` on initialization; if False, append.
    console : bool, default True
        If True, attach a console ``StreamHandler`` alongside any file handler.

    Returns
    -------
    logging.Logger
        The configured ``loggerloader`` package logger.
    """
    pkg_lvl = _parse_level(level)
    con_lvl = _parse_level(console_level) if console_level is not None else pkg_lvl
    root_lvl = _parse_level(root_level)

    handlers: list[logging.Handler] = []

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(con_lvl)
        handlers.append(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if clear_file else "a"
        file_handler = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
        file_handler.setLevel(pkg_lvl)
        handlers.append(file_handler)

    if not handlers:
        handlers.append(logging.NullHandler())

    # Root logger must allow records at least as low as root_lvl; loggerloader
    # records bypass root's level filter when propagated directly to root's handlers.
    logging.basicConfig(
        level=root_lvl,
        format="%(levelname)s [%(asctime)s] %(name)s.%(funcName)s() - %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )

    pkg_logger = logging.getLogger("loggerloader")
    pkg_logger.setLevel(min(pkg_lvl, con_lvl))
    return pkg_logger
    