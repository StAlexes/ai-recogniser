"""AI Recogniser notification module.

Windows toast notifications via tray icon (pystray) with log fallback.
"""

from __future__ import annotations

from airec.notify.notifier import notify, set_icon

__all__ = ["notify", "set_icon"]
