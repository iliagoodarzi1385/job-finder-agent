import html
import os
import re
import time
import httpx

from config import (
    LABEL_GOOD_JOB,
    LABEL_TOP_JOB,
    PRIVACY_LOGS,
    TOP_JOB_THRESHOLD,
)
from memory import get_bot_state, set_bot_state

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHANNEL_ID = os.environ.get("TELEGRAM_CHANNEL_ID", "")
GROUP_ID = os.environ.get("TELEGRAM_GROUP_ID", "")
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"

SUSPICION_BADGES = {
    "none": "",
    "low": "⚠️ <b>هشدار مشکوک (کم):</b>",
    "medium": "⚠️ <b>احتمال فیک/مشکوک (متوسط):</b>",
    "high": "🚨 <b>احتمال بالای فیک/مشکوک:</b>",
}


def _is_configured() -> bool:
    return bool(BOT_TOKEN and CHANNEL_ID)


def _post_telegram_message(payload: dict, timeout: int = 30) -> int | None:
    """ارسال امن پیام به تلگرام با مدیریت خودکار خطای محدودیت نرخ (429 retry_after)."""
    for attempt in range(8):
        try:
            resp = httpx.post(f"{API_BASE}/sendMessage", json=payload, timeout=timeout)
            data = resp.json()
            if data.get("ok"):
                time.sleep(0.85)
                return data["result"]["message_id"]
            if resp.status_code == 429:
                retry_after = int((data.get("parameters") or {}).get("retry_after", 5))
                time.sleep(min(retry_after + 1, 45))
                continue
            if PRIVACY_LOGS:
                print(f"[WARN] Telegram sendMessage failed (status={resp.status_code}).", flush=True)
            else:
                print("خطا در ارسال پیام تلگرام:", data, flush=True)
            return None
        except Exception as exc:
            if attempt < 7:
                time.sleep(2 * min(attempt + 1, 4))
                continue
            if PRIVACY_LOGS:
                print(f"[WARN] Telegram sendMessage exception ({type(exc).__name__}).", flush=True)
            else:
                print("خطا در اتصال به تلگرام:", exc, flush=True)
            return None
    return None


def send_job_post(
    job: dict,
    ev,
    used_model_label: str | None = None,
    is_fallback: bool = False,
) -> int | None:
    """ارسال آگهی به کانال خصوصی (همیشه بی‌صدا) با برچسب 🔵 آگهی برتر (≥۵۰٪) یا 🟢 آگهی خوب."""
    if not _is_configured():
        print("[WARN] Telegram env vars not configured.")
        return None

    is_top = ev.fit_probability >= TOP_JOB_THRESHOLD
    tier_header = f"<b>{LABEL_TOP_JOB}</b>" if is_top else f"<b>{LABEL_GOOD_JOB}</b>"
    score_pct = int(round(ev.fit_probability * 100))

    lines = [
        f"{tier_header} | امتیاز تناسب: <b>{score_pct}%</b>",
        f"📌 <b>{html.escape(job['title'])}</b>",
    ]

    if ev.suspicion_level != "none":
        badge = SUSPICION_BADGES.get(ev.suspicion_level, "⚠️")
        flags = "، ".join(ev.red_flags) if ev.red_flags else "بررسی دقیق‌تر توصیه می‌شود"
        lines.append(f"\n{badge} {html.escape(flags)}")

    if ev.telegram_summary:
        lines.append(f"\n📝 <b>خلاصه:</b> {html.escape(ev.telegram_summary)}")
    if ev.tradeoff_analysis:
        lines.append(f"⚖️ <b>تحلیل بده‌بستان:</b> {html.escape(ev.tradeoff_analysis)}")
    if ev.contextual_weight_shift:
        lines.append(f"🎛 <b>تغییر وزن معیارها:</b> {html.escape(ev.contextual_weight_shift)}")

    lines.extend(
        [
            f'\n🔗 <a href="{html.escape(job["url"])}">مشاهده آگهی در دیوار</a>',
            f"<code>#JOB_{job['id']}</code>",
        ]
    )

    if is_fallback and used_model_label:
        lines.append(f"⚙️ <i>تحلیل با مدل جایگزین: {html.escape(used_model_label)}</i>")

    full_msg = "\n".join(lines)
    if len(full_msg) > 4050:
        full_msg = full_msg[:4040] + "\n..."

    payload = {
        "chat_id": CHANNEL_ID,
        "text": full_msg,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
        "disable_notification": True,
    }
    return _post_telegram_message(payload, timeout=30)


def send_tier_divider(top_count: int, good_count: int) -> int | None:
    """ارسال خط جداکننده دقیق میان پایان «🔵 آگهی برتر» و شروع «🟢 آگهی خوب» در کانال."""
    if not _is_configured():
        return None
    text = (
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⬆️ پایان <b>{LABEL_TOP_JOB}</b> ({top_count} مورد — امتیاز ۵۰٪ به بالا)\n"
        f"⬇️ شروع <b>{LABEL_GOOD_JOB}</b> ({good_count} مورد — امتیاز زیر ۵۰٪)\n"
        f"━━━━━━━━━━━━━━━━━━━━"
    )
    payload = {
        "chat_id": CHANNEL_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
        "disable_notification": True,
    }
    return _post_telegram_message(payload, timeout=20)


def send_good_jobs_digest(sorted_items: list[dict]) -> list[int]:
    """
    تغییر ۱، ۲ و ۳ کد: ارسال فهرست تجمیعی و مرتب‌شده (نزولی بر اساس امتیاز) لینک تمام آگهی‌های ارسالی نوبت،
    با تفکیک شفاف «🔵 آگهی برتر» و خط پایان آن‌ها پیش از «🟢 آگهی خوب» و تقسیم ایمن زیر سقف ۴۰۹۶ کاراکتر.
    """
    if not _is_configured() or not sorted_items:
        return []

    top_items = [it for it in sorted_items if it["ev"].fit_probability >= TOP_JOB_THRESHOLD]
    good_items = [it for it in sorted_items if it["ev"].fit_probability < TOP_JOB_THRESHOLD]

    entries: list[str] = [
        f"📋 <b>فهرست تجمیعی لینک آگهی‌های این نوبت ({len(sorted_items)} مورد)</b>",
        f"آمار: {LABEL_TOP_JOB}: <b>{len(top_items)}</b> | {LABEL_GOOD_JOB}: <b>{len(good_items)}</b>",
        "",
    ]

    if top_items:
        entries.append(f"<b>{LABEL_TOP_JOB} (۵۰٪ به بالا):</b>")
        for idx, it in enumerate(top_items, 1):
            job = it["job"]
            ev = it["ev"]
            pct = int(round(ev.fit_probability * 100))
            warn = " ⚠️" if ev.suspicion_level in ("medium", "high") else ""
            safe_title = html.escape(job["title"])
            safe_url = html.escape(job["url"])
            entries.append(f'{idx}. 🔵 <b>{pct}%</b> — <a href="{safe_url}">{safe_title}</a>{warn}')
        entries.append("━━━━━━━━ پایان آگهی‌های برتر ━━━━━━━━")
        entries.append("")

    if good_items:
        entries.append(f"<b>{LABEL_GOOD_JOB} (زیر ۵۰٪):</b>")
        for idx, it in enumerate(good_items, 1):
            job = it["job"]
            ev = it["ev"]
            pct = int(round(ev.fit_probability * 100))
            warn = " ⚠️" if ev.suspicion_level in ("medium", "high") else ""
            safe_title = html.escape(job["title"])
            safe_url = html.escape(job["url"])
            entries.append(f'{idx}. 🟢 <b>{pct}%</b> — <a href="{safe_url}">{safe_title}</a>{warn}')

    # تقسیم خودکار پیام‌های بلند زیر سقف ۴۰۹۶ کاراکتر تلگرام
    messages: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    for line in entries:
        line_len = len(line) + 1
        if current_lines and current_len + line_len > 3850:
            messages.append("\n".join(current_lines))
            current_lines = []
            current_len = 0
        current_lines.append(line)
        current_len += line_len
    if current_lines:
        messages.append("\n".join(current_lines))

    sent_ids: list[int] = []
    total_parts = len(messages)
    for part_idx, msg_text in enumerate(messages, 1):
        if total_parts > 1:
            msg_text = f"<i>(بخش {part_idx} از {total_parts})</i>\n{msg_text}"
        payload = {
            "chat_id": CHANNEL_ID,
            "text": msg_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
            "disable_notification": True,
        }
        mid = _post_telegram_message(payload, timeout=30)
        if mid is not None:
            sent_ids.append(mid)
    return sent_ids


def send_alert(message: str, photo_path: str | None = None):
    """ارسال پیام هشدار فنی به کانال خصوصی (جزئیات خطا فقط در تلگرام خصوصی، نه لاگ عمومی)"""
    if not _is_configured():
        if not PRIVACY_LOGS:
            print("هشدار (تلگرام ست نشده):", message)
        return

    if photo_path and os.path.exists(photo_path):
        with open(photo_path, "rb") as img:
            httpx.post(
                f"{API_BASE}/sendPhoto",
                data={"chat_id": CHANNEL_ID, "caption": f"🛠️ {message}"[:1000]},
                files={"photo": img},
                timeout=30,
            )
    else:
        httpx.post(
            f"{API_BASE}/sendMessage",
            json={"chat_id": CHANNEL_ID, "text": f"🛠️ {message}"[:4000]},
            timeout=30,
        )


def reply_in_group(reply_to_msg_id: int, text: str):
    """تایید دریافت و یادگیری فیدبک زیر کامنت کاربر"""
    if not BOT_TOKEN or not GROUP_ID:
        return
    httpx.post(
        f"{API_BASE}/sendMessage",
        json={
            "chat_id": GROUP_ID,
            "reply_to_message_id": reply_to_msg_id,
            "text": f"🧠 یاد گرفتم: {text}"[:4000],
            "disable_notification": True,
        },
        timeout=20,
    )


def fetch_new_feedbacks() -> list[dict]:
    """خواندن تمام فیدبک‌های متنی جدید کاربر از گروه کامنت در همان نوبت ۲ ساعته"""
    if not BOT_TOKEN:
        return []

    last_id_str = get_bot_state("last_update_id", "0")
    offset = int(last_id_str) + 1 if last_id_str.isdigit() and int(last_id_str) > 0 else None

    params: dict = {"timeout": 0, "allowed_updates": ["message"]}
    if offset:
        params["offset"] = offset

    resp = httpx.get(f"{API_BASE}/getUpdates", params=params, timeout=30)
    data = resp.json()
    if not data.get("ok"):
        return []

    feedbacks = []
    max_update_id = int(last_id_str) if last_id_str.isdigit() else 0

    for upd in data.get("result", []):
        upd_id = upd["update_id"]
        if upd_id > max_update_id:
            max_update_id = upd_id

        msg = upd.get("message")
        if not msg or msg.get("is_automatic_forward"):
            continue
        if msg.get("from", {}).get("is_bot"):
            continue
        if GROUP_ID and str(msg.get("chat", {}).get("id")) != str(GROUP_ID):
            continue

        text = (msg.get("text") or "").strip()
        if not text:
            continue

        reply = msg.get("reply_to_message") or {}
        reply_text = reply.get("text") or reply.get("caption") or ""
        match = re.search(r"#JOB_([A-Za-z0-9_-]+)", reply_text)
        job_id = match.group(1) if match else None

        forward_msg_id = reply.get("forward_from_message_id")
        if not forward_msg_id and isinstance(reply.get("forward_origin"), dict):
            forward_msg_id = reply["forward_origin"].get("message_id")

        feedbacks.append(
            {
                "feedback_text": text,
                "job_id": job_id,
                "channel_msg_id": forward_msg_id,
                "group_msg_id": msg["message_id"],
            }
        )

    if max_update_id > (int(last_id_str) if last_id_str.isdigit() else 0):
        set_bot_state("last_update_id", str(max_update_id))

    return feedbacks
