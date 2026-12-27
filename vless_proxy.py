"""
راه‌انداز سبک و خودکار پروکسی محلی برای لینک‌های VLESS (با Xray-core).
- اگر مقدار IRAN_PROXY با vless:// شروع شود، یک نمونه موقت Xray روی یک پورت آزاد لوکال (127.0.0.1)
  بالا می‌آورد و آدرس http://127.0.0.1:<port> را فقط در اختیار اسکرپر دیوار می‌گذارد.
- پس از پایان اسکرپ دیوار، پردازش Xray و فایل‌های موقت آن به‌طور کامل حذف می‌شوند
  تا ترافیک تلگرام و جمنای مستقیم از سرور اجرا رد شود.
- اگر مقدار IRAN_PROXY از قبل http:// یا socks5:// باشد، بدون نیاز به Xray همان را برمی‌گرداند.
"""

from contextlib import contextmanager
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.parse import parse_qs, unquote, urlparse


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_port(port: int, timeout: float = 8.0, proc: subprocess.Popen | None = None) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _find_xray_binary() -> str | None:
    candidates = [
        os.environ.get("XRAY_BIN", "").strip(),
        shutil.which("xray") or "",
        shutil.which("xray.exe") or "",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "xray"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "xray.exe"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_secrets", "xray.exe"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_secrets", "xray"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def parse_vless_uri_to_xray_config(vless_uri: str, local_http_port: int) -> dict:
    """تبدیل استاندارد لینک vless://... به کانفیگ JSON رسمی Xray-core."""
    parsed = urlparse(vless_uri.strip())
    if parsed.scheme.lower() != "vless":
        raise ValueError("URI scheme must be vless://")

    user_id = unquote(parsed.username or "").strip()
    host = parsed.hostname
    port = parsed.port or 443
    if not user_id or not host:
        raise ValueError("Invalid VLESS URI: missing UUID or host.")

    qs = parse_qs(parsed.query)

    def qget(key: str, default: str = "") -> str:
        vals = qs.get(key)
        return unquote(vals[0]).strip() if vals and vals[0] else default

    encryption = qget("encryption", "none") or "none"
    flow = qget("flow", "")
    security = qget("security", "none").lower()
    network = qget("type", "tcp").lower()
    sni = qget("sni", "") or host
    fp = qget("fp", "")
    alpn_raw = qget("alpn", "")
    allow_insecure = qget("allowInsecure", "0").lower() in ("1", "true", "yes")

    outbound_settings: dict = {
        "address": host,
        "port": int(port),
        "id": user_id,
        "encryption": encryption,
    }
    if flow:
        outbound_settings["flow"] = flow

    stream_settings: dict = {"network": network}

    if security == "tls":
        tls_cfg: dict = {"serverName": sni, "allowInsecure": allow_insecure}
        if fp:
            tls_cfg["fingerprint"] = fp
        if alpn_raw:
            tls_cfg["alpn"] = [x.strip() for x in alpn_raw.split(",") if x.strip()]
        stream_settings["security"] = "tls"
        stream_settings["tlsSettings"] = tls_cfg
    elif security == "reality":
        reality_cfg: dict = {
            "serverName": sni,
            "publicKey": qget("pbk", ""),
            "shortId": qget("sid", ""),
        }
        if fp:
            reality_cfg["fingerprint"] = fp
        if qget("spx", ""):
            reality_cfg["spiderX"] = qget("spx", "")
        stream_settings["security"] = "reality"
        stream_settings["realitySettings"] = reality_cfg
    else:
        stream_settings["security"] = "none"

    if network == "ws":
        ws_cfg: dict = {"path": qget("path", "/")}
        ws_host = qget("host", "")
        if ws_host:
            ws_cfg["headers"] = {"Host": ws_host}
        stream_settings["wsSettings"] = ws_cfg
    elif network == "grpc":
        stream_settings["grpcSettings"] = {"serviceName": qget("serviceName", "")}
    elif network == "httpupgrade":
        hu_cfg: dict = {"path": qget("path", "/")}
        if qget("host", ""):
            hu_cfg["host"] = qget("host", "")
        stream_settings["httpupgradeSettings"] = hu_cfg

    return {
        "log": {"loglevel": "error"},
        "inbounds": [
            {
                "tag": "local-http",
                "listen": "127.0.0.1",
                "port": local_http_port,
                "protocol": "http",
                "settings": {"allowTransparent": False},
            }
        ],
        "outbounds": [
            {
                "tag": "vless-iran",
                "protocol": "vless",
                "settings": outbound_settings,
                "streamSettings": stream_settings,
            }
        ],
    }


def load_raw_proxy_string() -> str:
    """خواندن آدرس پروکسی از IRAN_PROXY (و در اجرای محلی ویندوز از local_secrets/vless_uri.txt)."""
    env_val = os.environ.get("IRAN_PROXY", "").strip()
    if env_val:
        return env_val

    if os.environ.get("GITHUB_ACTIONS") != "true":
        local_candidates = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_secrets", "vless_uri.txt"),
            os.path.join("local_secrets", "vless_uri.txt"),
        ]
        for p in local_candidates:
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    val = f.read().strip()
                if val:
                    return val
    return ""


@contextmanager
def managed_proxy(raw_proxy: str | None = None):
    """
    Context manager که در صورت vless:// بودن ورودی، یک پروکسی HTTP محلی موقت با Xray راه‌اندازی می‌کند
    و در پایان کار به‌صورت خودکار آن را می‌بندد و فایل موقتش را پاک می‌کند.
    """
    raw = (raw_proxy if raw_proxy is not None else load_raw_proxy_string()).strip()
    if not raw:
        yield None
        return

    if not raw.lower().startswith("vless://"):
        yield raw
        return

    xray_bin = _find_xray_binary()
    if not xray_bin:
        raise RuntimeError(
            "باینری Xray-core برای اجرای پروکسی VLESS پیدا نشد. "
            "روی GitHub Actions باید گام نصب Xray در agent.yml وجود داشته باشد و روی سیستم شخصی xray.exe در local_secrets باشد."
        )

    port = _find_free_port()
    cfg = parse_vless_uri_to_xray_config(raw, local_http_port=port)

    fd, cfg_path = tempfile.mkstemp(prefix="xray_ir_", suffix=".json")
    err_fd, err_path = tempfile.mkstemp(prefix="xray_err_", suffix=".log")
    os.close(err_fd)
    proc = None
    err_file = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        err_file = open(err_path, "wb")
        proc = subprocess.Popen(
            [xray_bin, "run", "-c", cfg_path],
            stdout=err_file,
            stderr=err_file,
        )
        if not _wait_for_port(port, timeout=8.0, proc=proc):
            err_out = ""
            try:
                err_file.flush()
                with open(err_path, "r", encoding="utf-8", errors="replace") as rf:
                    lines = [ln.strip() for ln in rf.read().splitlines() if ln.strip()]
                # فقط خط خطای نهایی بدون اطلاعات حساس مسیر/پیکربندی
                tail = " | ".join(lines[-2:]) if lines else ""
                err_out = tail[:300]
            except OSError:
                pass
            raise RuntimeError(f"Xray نتوانست روی پورت محلی {port} آماده شود. {err_out}")

        yield f"http://127.0.0.1:{port}"
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if err_file is not None:
            try:
                err_file.close()
            except OSError:
                pass
        for tmp_path in (cfg_path, err_path):
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
