"""Notifications via desktop, Discord, Telegram or Slack. Never raises."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import urllib.parse
import urllib.request

from torchmine import _console


def _post_json(url: str, payload: dict) -> None:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=10).close()


def _desktop(message: str, title: str) -> None:
    system = platform.system()
    if system == "Linux" and shutil.which("notify-send"):
        subprocess.run(["notify-send", title, message], timeout=10, check=False)
    elif system == "Darwin":
        script = f"display notification {json.dumps(message)} with title {json.dumps(title)}"
        subprocess.run(["osascript", "-e", script], timeout=10, check=False)
    elif system == "Windows":
        msg = message.replace("'", "''")
        ttl = title.replace("'", "''")
        ps = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications,"
            " ContentType=WindowsRuntime] | Out-Null;"
            "$t=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
            "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
            "$x=$t.GetElementsByTagName('text');"
            f"$x.Item(0).AppendChild($t.CreateTextNode('{ttl}'))|Out-Null;"
            f"$x.Item(1).AppendChild($t.CreateTextNode('{msg}'))|Out-Null;"
            "$n=[Windows.UI.Notifications.ToastNotification]::new($t);"
            "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
            "'torchmine').Show($n)"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            timeout=15,
            check=False,
            capture_output=True,
        )


def notify(message: str, target: str = "desktop", title: str = "torchmine") -> bool:
    """Send `message` to `target`: "desktop", "discord:<url>", "telegram:<token>:<chat>",
    "slack:<webhook>". Returns True on success."""
    try:
        if target == "desktop":
            _desktop(message, title)
        elif target.startswith("discord:"):
            _post_json(target[len("discord:") :], {"content": message})
        elif target.startswith("slack:"):
            _post_json(target[len("slack:") :], {"text": message})
        elif target.startswith("telegram:"):
            token, chat = target[len("telegram:") :].rsplit(":", 1)
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            data = urllib.parse.urlencode({"chat_id": chat, "text": message}).encode()
            urllib.request.urlopen(url, data=data, timeout=10).close()
        else:
            raise ValueError(f"unknown notify target {target.split(':')[0]!r}")
        return True
    except Exception as e:
        _console.warn(f"notify failed ({type(e).__name__}: {e})", once=False)
        return False
