import asyncio
import base64
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from config import (
    DETAIL_FETCH_CONCURRENCY,
    DETAIL_FETCH_MIN_INTERVAL_SEC,
    DETAIL_FETCH_RETRIES,
    MAX_DETAILS_PER_RUN,
    MAX_SCRAPE_WALL_SECONDS,
    load_target_urls,
)
from vless_proxy import managed_proxy

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

DIVAR_SEARCH_API = "https://api.divar.ir/v8/postlist/w/search"
DIVAR_DETAIL_API_BASE = "https://api.divar.ir/v8/posts-v2/web/"

DIVAR_API_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fa-IR,fa;q=0.9,en-US;q=0.8",
    "Origin": "https://divar.ir",
    "Referer": "https://divar.ir/s/tehran/jobs",
}

# نگاشت سریع شهرهای پرکاربرد ایران به city_id دیوار (برای شهرهای خارج از این لیست، به‌صورت خودکار از صفحه دیوار کشف می‌شود)
DIVAR_CITY_IDS: dict[str, str] = {
    "tehran": "1",
    "karaj": "2",
    "mashhad": "3",
    "isfahan": "4",
    "tabriz": "5",
    "shiraz": "6",
    "ahvaz": "7",
    "qom": "8",
    "kermanshah": "9",
    "urmia": "10",
    "rasht": "12",
    "kerman": "13",
    "hamadan": "14",
    "arak": "15",
    "yazd": "16",
    "ardabil": "17",
    "bandar-abbas": "18",
    "qazvin": "19",
    "zanjan": "20",
    "gorgan": "21",
    "sari": "22",
    "khorramabad": "24",
    "sanandaj": "25",
    "zahedan": "26",
    "bushehr": "27",
    "ilam": "28",
    "birjand": "29",
    "bojnurd": "30",
    "semnan": "31",
    "yasuj": "32",
    "shahrekord": "33",
    "kashan": "745",
    "shahriar": "1710",
    "eslamshahr": "1711",
    "pardis": "1720",
    "parand": "1721",
    "kish": "1736",
}


def _load_storage_state() -> dict | None:
    b64 = os.environ.get("JOB_SITE_STORAGE_B64", "").strip()
    if b64:
        return json.loads(base64.b64decode(b64).decode("utf-8"))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "storage_state.json",
        os.path.join(base_dir, "storage_state.json"),
        os.path.join(base_dir, "..", "local_secrets", "storage_state.json"),
        "../local_secrets/storage_state.json",
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def _build_httpx_cookies(storage_state: dict | None) -> httpx.Cookies:
    cookies = httpx.Cookies()
    if not storage_state:
        return cookies
    for c in storage_state.get("cookies", []):
        domain = str(c.get("domain", ""))
        if "divar.ir" in domain and c.get("name") is not None:
            cookies.set(
                str(c["name"]),
                str(c.get("value", "")),
                domain=domain,
                path=str(c.get("path", "/")),
            )
    return cookies


def _build_proxy_config(resolved_proxy_url: str | None) -> dict | None:
    """تبدیل آدرس پروکسی HTTP/SOCKS5 (یا خروجی محلی Xray برای VLESS) به فرمت Patchright."""
    raw = (resolved_proxy_url or "").strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.hostname:
        return {"server": raw}

    port_part = f":{parsed.port}" if parsed.port else ""
    cfg: dict = {"server": f"{parsed.scheme}://{parsed.hostname}{port_part}"}
    if parsed.username:
        cfg["username"] = unquote(parsed.username)
    if parsed.password:
        cfg["password"] = unquote(parsed.password)
    return cfg


def _extract_divar_token(href: str) -> str | None:
    path = urlparse(href).path.strip("/")
    parts = [p for p in path.split("/") if p]
    if len(parts) >= 2 and parts[0] == "v":
        return parts[-1]
    return None


def _parse_iso_utc(val: str | None) -> float | None:
    if not val or not isinstance(val, str):
        return None
    try:
        dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _normalize_timestamp_seconds(val) -> float | None:
    if isinstance(val, str):
        return _parse_iso_utc(val)
    if not isinstance(val, (int, float)) or val <= 0:
        return None
    v = float(val)
    if v > 1e14:  # میکروثانیه
        return v / 1_000_000.0
    if v > 1e11:  # میلی‌ثانیه
        return v / 1_000.0
    return v


def _parse_persian_relative_age_seconds(text: str) -> float | None:
    """تخمین سن آگهی (به ثانیه) از متن نسبی فارسی روی کارت دیوار (فقط در حالت پشتیبان DOM)."""
    t = (text or "").translate(PERSIAN_DIGITS)
    if "لحظاتی پیش" in t or "دقایقی پیش" in t or "همین الان" in t:
        return 300.0
    m_min = re.search(r"(\d+)\s*دقیقه\s*پیش", t)
    if m_min:
        return int(m_min.group(1)) * 60.0
    if "یک ربع پیش" in t:
        return 900.0
    if "نیم ساعت پیش" in t:
        return 1800.0
    m_hour = re.search(r"(\d+)\s*ساعت\s*پیش", t)
    if m_hour:
        return int(m_hour.group(1)) * 3600.0
    if "یک ساعت پیش" in t:
        return 3600.0
    if "دیروز" in t:
        return 24 * 3600.0
    if "پریروز" in t:
        return 48 * 3600.0
    m_day = re.search(r"(\d+)\s*روز\s*پیش", t)
    if m_day:
        return int(m_day.group(1)) * 86400.0
    m_week = re.search(r"(\d+)\s*هفته\s*پیش", t)
    if m_week or "هفته پیش" in t:
        return (int(m_week.group(1)) if m_week else 1) * 7 * 86400.0
    if "ماه پیش" in t:
        return 30 * 86400.0
    return None


def parse_divar_target_url(target_url: str) -> dict:
    """استخراج شهر، دسته‌بندی و کوئری جستجو از لینک دیوار (مثلاً https://divar.ir/s/tehran/jobs)."""
    parsed = urlparse(target_url.strip())
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    city_slug = "tehran"
    category_slug = "jobs"

    if len(parts) >= 2 and parts[0] == "s":
        city_slug = parts[1].lower()
        if len(parts) >= 3:
            category_slug = parts[2].lower()
    elif len(parts) == 1 and parts[0] != "s":
        category_slug = parts[0].lower()

    qs = parse_qs(parsed.query)
    search_query = unquote(qs["q"][0]).strip() if qs.get("q") and qs["q"][0] else ""

    return {
        "url": target_url.strip(),
        "city_slug": city_slug,
        "city_id": DIVAR_CITY_IDS.get(city_slug),
        "category_slug": category_slug,
        "query": search_query,
    }


def extract_full_text_from_divar_json(data: dict) -> tuple[str, str]:
    """
    استخراج عنوان تمیز و متن ۱۰۰٪ کامل آگهی (بدون هیچ برش ۵۰۰۰ کاراکتری) از ساختار JSON داخلی دیوار.
    شامل: توضیحات کامل، محله/خیابان، تاریخ انتشار و نردبان، حقوق/شیوه پرداخت، سابقه، نوع همکاری، بیمه و وضعیت تماس.
    """
    lines: list[str] = []
    title = ""

    seo = data.get("seo") or {}
    seo_web_info = seo.get("web_info") or {}
    webengage = data.get("webengage") or {}
    share = data.get("share") or {}
    contact = data.get("contact") or {}

    # ترجیح عنوان تمیز بدون پیشوند/پسوند SEO («استخدام ... در تهران - تاریخ»)
    for candidate_title in (share.get("title"), seo_web_info.get("title"), seo.get("title")):
        if isinstance(candidate_title, str) and candidate_title.strip():
            title = candidate_title.strip()
            break

    benefit_chips: list[str] = []
    tag_chips: list[str] = []
    has_business_panel = False

    def walk_widgets(obj):
        nonlocal has_business_panel
        if isinstance(obj, dict):
            wtype = obj.get("widget_type")
            wdata = obj.get("data")
            if wtype and isinstance(wdata, dict):
                if wtype in ("LEGEND_TITLE_ROW", "TITLE_ROW"):
                    t = wdata.get("title") or wdata.get("text")
                    sub = wdata.get("subtitle")
                    if t:
                        lines.append(str(t).strip())
                    if sub:
                        lines.append(str(sub).strip())
                elif wtype == "EXPANDABLE_SECTION":
                    # حاوی زمان نسبی و محله/خیابان دقیق آگهی (مثلاً: «دقایقی پیش در تهران، باشگاه نفت، بلوار تهرانسر»)
                    t = wdata.get("title")
                    if isinstance(t, str) and t.strip():
                        lines.append(t.strip())
                elif wtype in ("UNEXPANDABLE_ROW", "GROUP_INFO_ROW", "INFO_ROW", "EVALUATION_ROW"):
                    if isinstance(wdata.get("items"), list):
                        for it in wdata["items"]:
                            if isinstance(it, dict):
                                k = (it.get("title") or "").strip()
                                v = (it.get("value") or "").strip()
                                if k and v:
                                    lines.append(f"{k}: {v}")
                                elif k or v:
                                    lines.append(k or v)
                    else:
                        k = (wdata.get("title") or "").strip()
                        v = (wdata.get("value") or "").strip()
                        if k and v:
                            lines.append(f"{k}: {v}")
                        elif k or v:
                            lines.append(k or v)
                elif wtype in (
                    "DESCRIPTION_ROW",
                    "SECTION_TITLE_ROW",
                    "SUBTITLE_ROW",
                    "FEATURE_ROW",
                    "MESSAGE_ROW",
                    "NOTE_ROW",
                ):
                    for field in ("title", "text", "description"):
                        val = wdata.get(field)
                        if isinstance(val, str) and val.strip():
                            lines.append(val.strip())
                elif wtype == "GROUP_FEATURE_ROW":
                    for it in wdata.get("items") or []:
                        if isinstance(it, dict) and it.get("title"):
                            lines.append(str(it["title"]).strip())
                elif wtype == "WRAPPER_ROW":
                    # استخراج چیپ‌های بخش «مزایا» (مثل ساعت کاری منعطف، ناهار، وام، پاداش) و برچسب‌های تخصصی آگهی
                    chips = (wdata.get("chip_list") or {}).get("chips") or []
                    for c in chips:
                        if not isinstance(c, dict):
                            continue
                        txt = (c.get("text") or "").strip()
                        if not txt:
                            continue
                        action_type = ((c.get("action") or {}).get("type") or "")
                        if action_type == "OPEN_POSTLIST_PAGE_GRPC":
                            if " در " not in txt and txt not in tag_chips:
                                tag_chips.append(txt)
                        else:
                            if txt not in benefit_chips:
                                benefit_chips.append(txt)
                elif wtype == "LAZY_SECTION":
                    rest_path = str(wdata.get("rest_request_path") or "")
                    if "business-data" in rest_path:
                        has_business_panel = True
            for v in obj.values():
                walk_widgets(v)
        elif isinstance(obj, list):
            for item in obj:
                walk_widgets(item)

    walk_widgets(data.get("sections") or [])

    # fallback برای توضیح کامل در post_seo_schema در صورت نبود DESCRIPTION_ROW
    seo_schema = seo.get("post_seo_schema") or {}
    schema_desc = seo_schema.get("description") or ""
    joined_so_far = "\n".join(lines)
    if isinstance(schema_desc, str) and schema_desc.strip() and schema_desc.strip() not in joined_so_far:
        lines.append(schema_desc.strip())

    deduped: list[str] = []
    seen_lines: set[str] = set()
    benefits_inserted = False
    for ln in lines:
        clean = ln.strip()
        if not clean:
            continue
        if clean == "مزایا" and benefit_chips:
            clean = "مزایا: " + "، ".join(benefit_chips)
            benefits_inserted = True
        if clean not in seen_lines:
            seen_lines.add(clean)
            deduped.append(clean)

    if benefit_chips and not benefits_inserted:
        deduped.append("مزایا: " + "، ".join(benefit_chips))

    if not title and deduped:
        title = deduped[0]

    # متادیتای ساختاریافته مکان، دسته‌بندی، برچسب‌ها و وضعیت تماس
    city_name = seo_web_info.get("city_persian") or (data.get("city") or {}).get("name") or webengage.get("city")
    district_name = seo_web_info.get("district_persian") or webengage.get("district")
    category_name = seo_web_info.get("category_slug_persian") or webengage.get("category") or data.get("category")

    meta_parts = []
    if city_name:
        meta_parts.append(f"شهر: {city_name}")
    if district_name:
        meta_parts.append(f"محله: {district_name}")
    if category_name:
        meta_parts.append(f"دسته‌بندی: {category_name}")
    if tag_chips:
        extra_tags = [t for t in tag_chips if t != category_name]
        if extra_tags:
            meta_parts.append("برچسب‌ها: " + "، ".join(extra_tags))
    if has_business_panel:
        meta_parts.append("پنل آگهی‌دهنده: کسب‌وکار تاییدشده دیوار")
    if isinstance(contact, dict):
        if "chat_enabled" in contact:
            meta_parts.append("چت دیوار: فعال" if contact.get("chat_enabled") else "چت دیوار: غیرفعال")
        if contact.get("hide_contact_button"):
            meta_parts.append("دکمه تماس تلفنی: مخفی")

    if meta_parts:
        deduped.append(" | ".join(meta_parts))

    return title, "\n".join(deduped)


async def _request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    max_attempts: int = 4,
    **kwargs,
) -> httpx.Response:
    """ارسال درخواست HTTP با تلاش مجدد خودکار در برابر خطاهای موقت اتصال، تایم‌اوت، 429 و 5xx."""
    last_exc: Exception | None = None
    last_resp: httpx.Response | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.request(method, url, **kwargs)
            last_resp = resp
            if resp.status_code == 429:
                if attempt < max_attempts:
                    await asyncio.sleep(3.0 * attempt + random.uniform(0.2, 0.8))
                    continue
                return resp
            if 500 <= resp.status_code < 600:
                if attempt < max_attempts:
                    await asyncio.sleep(1.5 * attempt)
                    continue
                return resp
            return resp
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_exc = e
            if attempt < max_attempts:
                await asyncio.sleep(1.2 * attempt + random.uniform(0.1, 0.5))
                continue
            raise

    if last_resp is not None:
        return last_resp
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("HTTP request failed without response")


async def _resolve_city_id(client: httpx.AsyncClient, target_info: dict) -> str:
    if target_info.get("city_id"):
        return str(target_info["city_id"])
    # تلاش برای کشف خودکار city_id از صفحه HTML شهر در دیوار
    try:
        r = await _request_with_retry(client, "GET", target_info["url"], max_attempts=2)
        if r.status_code == 200:
            m = re.search(r'"city_ids"\s*:\s*\[\s*"(\d+)"', r.text) or re.search(r'"city_id"\s*:\s*"(\d+)"', r.text)
            if m:
                return m.group(1)
    except Exception:
        pass
    return "1"


async def _scrape_via_direct_api_async(
    target_urls: list[str],
    seen_ids: set[str],
    since_utc_ts: float,
    proxy_url: str | None,
    on_tokens_discovered=None,
    get_unfetched_batch=None,
    on_details_batch=None,
    max_details_per_run: int | None = None,
    max_wall_seconds: float | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """
    موتور اصلی و پرسرعت اسکرپ دیوار بدون نیاز به مرورگر و بدون نیاز به کوکی لاگین (که منقضی می‌شود):
    - مستقیم روی api.divar.ir/v8/postlist/w/search و api.divar.ir/v8/posts-v2/web/{token}
    - با اتصال Keep-Alive روی پروکسی VLESS ایران (Xray-core)
    - پشتیبانی کامل از صف پایدار (pending_jobs) و ذخیره تدریجی هر ۵۰ آگهی تا هیچ آگهی‌ای دوباره دانلود یا گم نشود.
    """
    limits = httpx.Limits(
        max_connections=max(10, DETAIL_FETCH_CONCURRENCY + 2),
        max_keepalive_connections=max(8, DETAIL_FETCH_CONCURRENCY + 2),
    )

    all_candidates: list[dict] = []
    discovered_tokens: set[str] = set()
    total_in_window = 0
    pages_fetched = 0
    rate_limit_hits = 0
    t_scrape = time.perf_counter()

    async with httpx.AsyncClient(
        proxy=proxy_url or None,
        headers=DIVAR_API_HEADERS,
        timeout=httpx.Timeout(20.0, connect=10.0),
        limits=limits,
        http2=False,
    ) as client:
        for raw_url in target_urls:
            tinfo = parse_divar_target_url(raw_url)
            city_id = await _resolve_city_id(client, tinfo)

            form_data: dict = {
                "category": {"str": {"value": tinfo["category_slug"]}},
            }
            search_data: dict = {"form_data": {"data": form_data}}
            if tinfo["query"]:
                search_data["query"] = tinfo["query"]

            payload: dict = {
                "city_ids": [city_id],
                "pagination_data": {
                    "@type": "type.googleapis.com/post_list.PaginationData",
                    "page": 1,
                    "layer_page": 1,
                },
                "search_data": search_data,
            }

            req_headers = {"Referer": tinfo["url"]}
            past_boundary_pages = 0
            prev_lpd_str = None

            # سقف ایمنی ۲۵۰ صفحه (~۶۰۰۰ آگهی) فقط برای جلوگیری از حلقه بی‌نهایت در خطای سرور دیوار
            for _ in range(250):
                resp = await _request_with_retry(
                    client,
                    "POST",
                    DIVAR_SEARCH_API,
                    max_attempts=max(5, DETAIL_FETCH_RETRIES),
                    json=payload,
                    headers=req_headers,
                )
                pages_fetched += 1
                if resp.status_code == 429:
                    rate_limit_hits += 1
                    break
                if resp.status_code != 200:
                    raise RuntimeError(f"Divar search API HTTP {resp.status_code}")

                pdata = resp.json()
                widgets = pdata.get("list_widgets") or []
                if not widgets:
                    break

                for w in widgets:
                    wdata = w.get("data") or {}
                    tok = wdata.get("token") or ((wdata.get("action") or {}).get("payload") or {}).get("token")
                    if not tok or tok in discovered_tokens:
                        continue

                    discovered_tokens.add(tok)
                    total_in_window += 1

                    if tok in seen_ids:
                        continue

                    title = (wdata.get("title") or "").strip() or "بدون عنوان"
                    all_candidates.append(
                        {
                            "id": tok,
                            "title": title,
                            "url": f"https://divar.ir/v/{tok}",
                            "raw_text": "",
                        }
                    )

                pag = pdata.get("pagination") or {}
                pag_data = pag.get("data") if isinstance(pag.get("data"), dict) else {}
                lpd_str = pag_data.get("last_post_date") or pdata.get("last_post_date")
                lpd_ts = _parse_iso_utc(lpd_str)

                if pages_fetched == 1 or pages_fetched % 5 == 0 or (lpd_ts is not None and lpd_ts < since_utc_ts):
                    age_m = round((time.time() - lpd_ts) / 60.0, 1) if lpd_ts else -1
                    print(
                        f"[INFO] Scraper list: page={pages_fetched} | unique={total_in_window} | "
                        f"new={len(all_candidates)} | boundary_age_min={age_m} | elapsed={time.perf_counter()-t_scrape:.1f}s",
                        flush=True,
                    )

                if lpd_ts is not None and lpd_ts < since_utc_ts:
                    past_boundary_pages += 1
                    # یک صفحه اضافه پس از عبور از مرز زمان می‌خوانیم تا آگهی‌های لب‌مرزی/نردبانی جا نمانند
                    if past_boundary_pages >= 2:
                        break

                if not pag.get("has_next_page") or not pag_data:
                    break
                if lpd_str and lpd_str == prev_lpd_str:
                    break
                prev_lpd_str = lpd_str

                payload["pagination_data"] = pag_data
                await asyncio.sleep(random.uniform(0.10, 0.25))

        # قفل فوری همه توکن‌های کشف‌شده در صف پایدار (pending_jobs) پیش از شروع دانلود جزئیات
        if on_tokens_discovered is not None:
            on_tokens_discovered(all_candidates)

        # تعیین لیست جزئیاتی که در این نوبت دانلود می‌شوند (از صف پایدار یا مستقیماً از all_candidates)
        if get_unfetched_batch is not None:
            to_fetch_list = get_unfetched_batch(max_details_per_run or MAX_DETAILS_PER_RUN)
        else:
            to_fetch_list = list(all_candidates[:max_details_per_run]) if max_details_per_run else list(all_candidates)

        # دریافت هم‌زمان با تنظیم‌کننده نرخ تطبیقی (~۱ درخواست/ثانیه هماهنگ با سقف دیوار) و ذخیره تدریجی هر ۵۰ مورد
        print(
            f"[INFO] Scraper details start: fetching {len(to_fetch_list)} full-text jobs "
            f"(concurrency={DETAIL_FETCH_CONCURRENCY}, interval={DETAIL_FETCH_MIN_INTERVAL_SEC}s)...",
            flush=True,
        )
        sem = asyncio.Semaphore(DETAIL_FETCH_CONCURRENCY)
        pace_lock = asyncio.Lock()
        flush_lock = asyncio.Lock()
        current_interval = float(DETAIL_FETCH_MIN_INTERVAL_SEC)
        clean_streak = 0
        next_launch_at = 0.0
        cooldown_until = 0.0
        succeeded: list[dict] = []
        failed: list[dict] = []
        deleted_404_ids: list[str] = []
        pending_flush_ok: list[dict] = []
        pending_flush_404: list[str] = []
        completed_count = 0
        skipped_by_budget = 0
        total_to_fetch = len(to_fetch_list)
        detail_deadline = (time.perf_counter() + float(max_wall_seconds)) if max_wall_seconds else None

        async def _flush_buffer(force: bool = False):
            if on_details_batch is None:
                return
            async with flush_lock:
                if not force and (len(pending_flush_ok) + len(pending_flush_404)) < 50:
                    return
                if not pending_flush_ok and not pending_flush_404:
                    return
                ok_copy = list(pending_flush_ok)
                del_copy = list(pending_flush_404)
                pending_flush_ok.clear()
                pending_flush_404.clear()
            on_details_batch(ok_copy, del_copy)

        async def _wait_for_slot():
            nonlocal next_launch_at
            async with pace_lock:
                now = time.perf_counter()
                target = max(now, next_launch_at, cooldown_until)
                wait_s = target - now
                next_launch_at = target + current_interval
            if wait_s > 0:
                await asyncio.sleep(wait_s)

        async def _fetch_detail(job: dict):
            nonlocal rate_limit_hits, completed_count, cooldown_until, current_interval, clean_streak, skipped_by_budget
            if detail_deadline is not None and time.perf_counter() >= detail_deadline:
                skipped_by_budget += 1
                return
            url = DIVAR_DETAIL_API_BASE + job["id"]
            async with sem:
                if detail_deadline is not None and time.perf_counter() >= detail_deadline:
                    skipped_by_budget += 1
                    return
                handled = False
                try:
                    for attempt in range(1, DETAIL_FETCH_RETRIES + 1):
                        if detail_deadline is not None and time.perf_counter() >= detail_deadline:
                            skipped_by_budget += 1
                            handled = True
                            break
                        await _wait_for_slot()
                        try:
                            resp = await client.get(url)
                        except (httpx.TimeoutException, httpx.TransportError):
                            if attempt < DETAIL_FETCH_RETRIES:
                                await asyncio.sleep(1.2 * attempt + random.uniform(0.1, 0.4))
                                continue
                            break

                        if resp.status_code == 200:
                            clean_streak += 1
                            if clean_streak >= 35 and current_interval > 0.65:
                                current_interval = max(0.65, round(current_interval - 0.03, 3))
                                clean_streak = 0
                            title, full_text = extract_full_text_from_divar_json(resp.json())
                            if full_text:
                                if title:
                                    job["title"] = title
                                job["raw_text"] = full_text  # متن ۱۰۰٪ کامل، بدون برش ۵۰۰۰ کاراکتر
                                succeeded.append(job)
                                pending_flush_ok.append(job)
                                handled = True
                            break
                        if resp.status_code == 404:
                            # آگهی توسط دیوار یا کارفرما حذف شده است
                            deleted_404_ids.append(job["id"])
                            pending_flush_404.append(job["id"])
                            handled = True
                            break
                        if resp.status_code == 429:
                            rate_limit_hits += 1
                            clean_streak = 0
                            current_interval = min(1.15, round(current_interval + 0.08, 3))
                            pause_s = min(10.0, 2.5 * attempt + random.uniform(0.3, 1.0))
                            cooldown_until = max(cooldown_until, time.perf_counter() + pause_s)
                            if attempt < DETAIL_FETCH_RETRIES:
                                await asyncio.sleep(pause_s)
                                continue
                            break
                        if 500 <= resp.status_code < 600 and attempt < DETAIL_FETCH_RETRIES:
                            await asyncio.sleep(1.5 * attempt)
                            continue
                        break
                except Exception:
                    pass
                finally:
                    if not handled:
                        failed.append(job)
                    completed_count += 1
                    if completed_count % 50 == 0:
                        await _flush_buffer(force=False)
                    if completed_count % 100 == 0 or completed_count == total_to_fetch:
                        print(
                            f"[INFO] Scraper details progress: {completed_count}/{total_to_fetch} | "
                            f"ok={len(succeeded)} | failed={len(failed)} | 404={len(deleted_404_ids)} | "
                            f"429={rate_limit_hits} | interval={current_interval:.2f}s | "
                            f"elapsed={time.perf_counter()-t_scrape:.1f}s",
                            flush=True,
                        )

        if to_fetch_list:
            await asyncio.gather(*(_fetch_detail(job) for job in to_fetch_list))
            await _flush_buffer(force=True)

    stats = {
        "mode": "direct_api_httpx",
        "proxy_enabled": bool(proxy_url),
        "list_pages_fetched": pages_fetched,
        "total_in_window": total_in_window,
        "new_discovered": len(all_candidates),
        "details_attempted": total_to_fetch,
        "new_full_fetched": len(succeeded),
        "deleted_404": len(deleted_404_ids),
        "failed_details": len(failed),
        "deferred_by_budget": skipped_by_budget,
        "rate_limit_429": rate_limit_hits,
    }
    return succeeded, failed, stats


def _launch_stealth_browser(p, is_ci: bool, resolved_proxy_url: str | None = None):
    launch_kwargs: dict = {"headless": True}
    if is_ci:
        launch_kwargs["args"] = [
            "--no-sandbox",
            "--disable-setuid-sandbox",
            "--disable-dev-shm-usage",
        ]
    else:
        launch_kwargs["channel"] = "chrome"

    proxy_cfg = _build_proxy_config(resolved_proxy_url)
    if proxy_cfg:
        launch_kwargs["proxy"] = proxy_cfg

    try:
        return p.chromium.launch(**launch_kwargs)
    except Exception:
        launch_kwargs.pop("channel", None)
        return p.chromium.launch(**launch_kwargs)


def _collect_tokens_via_dom_time_window(
    page,
    since_utc_ts: float,
    now_ts: float,
    seen_ids: set[str],
    discovered_tokens: set[str],
) -> tuple[list[dict], int]:
    """مسیر پشتیبان اضطراری DOM (فقط در صورت فعال‌سازی دستی FORCE_BROWSER_SCRAPER=true)."""
    max_age_seconds = max(600.0, now_ts - since_utc_ts)
    new_candidates: list[dict] = []
    total_in_window = 0
    consecutive_old_scrolls = 0
    stagnant_scrolls = 0

    while True:
        anchors = page.locator('a[href*="/v/"]')
        count = anchors.count()
        if count == 0:
            break

        new_discovered_this_scroll = 0
        in_window_this_scroll = 0
        dated_this_scroll = 0

        for i in range(count):
            href = anchors.nth(i).get_attribute("href") or ""
            tok = _extract_divar_token(href)
            if not tok or tok in discovered_tokens:
                continue
            discovered_tokens.add(tok)
            new_discovered_this_scroll += 1

            card_text = anchors.nth(i).inner_text().strip()
            age_s = _parse_persian_relative_age_seconds(card_text)
            if age_s is not None:
                dated_this_scroll += 1
                if age_s > max_age_seconds:
                    continue
            in_window_this_scroll += 1
            total_in_window += 1

            if tok in seen_ids:
                continue

            first_line = card_text.splitlines()[0] if card_text else "بدون عنوان"
            new_candidates.append(
                {
                    "id": tok,
                    "title": first_line,
                    "url": urljoin("https://divar.ir", href),
                    "raw_text": "",
                }
            )

        if dated_this_scroll > 0 and in_window_this_scroll == 0:
            consecutive_old_scrolls += 1
            if consecutive_old_scrolls >= 3:
                break
        else:
            consecutive_old_scrolls = 0

        if new_discovered_this_scroll == 0:
            stagnant_scrolls += 1
            if stagnant_scrolls >= 4:
                break
        else:
            stagnant_scrolls = 0

        page.mouse.wheel(0, int(random.uniform(2400, 3200)))
        page.wait_for_timeout(int(random.uniform(1400, 2200)))

    return new_candidates, total_in_window


def _scrape_via_patchright_fallback(
    target_urls: list[str],
    seen_ids: set[str],
    since_utc_ts: float,
    storage_state: dict | None,
    resolved_proxy_url: str | None,
    t_start: float,
) -> tuple[list[dict], str | None, dict]:
    """مسیر پشتیبان مرورگری Patchright (فقط در صورت فعال‌سازی دستی FORCE_BROWSER_SCRAPER=true)."""
    from patchright.sync_api import sync_playwright

    is_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    now_ts = time.time()
    all_candidates: list[dict] = []
    discovered_tokens: set[str] = set()
    total_in_window = 0

    with sync_playwright() as p:
        browser = _launch_stealth_browser(p, is_ci=is_ci, resolved_proxy_url=resolved_proxy_url)
        context_kwargs: dict = {
            "viewport": {"width": 1366, "height": 768},
            "locale": "fa-IR",
        }
        if storage_state:
            context_kwargs["storage_state"] = storage_state

        context = browser.new_context(**context_kwargs)
        page = context.new_page()

        for target_url in target_urls:
            page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(int(random.uniform(3000, 4200)))

            if "/login" in page.url.lower() or "ورود به دیوار" in (page.title() or ""):
                page.screenshot(path="debug_blocked.png")
                browser.close()
                return (
                    [],
                    "نشست لاگین دیوار منقضی شده است؛ لطفاً save_session.py را دوباره اجرا و JOB_SITE_STORAGE_B64 را آپدیت کن.",
                    {"elapsed_sec": round(time.perf_counter() - t_start, 2)},
                )

            cands, win_cnt = _collect_tokens_via_dom_time_window(
                page=page,
                since_utc_ts=since_utc_ts,
                now_ts=now_ts,
                seen_ids=seen_ids,
                discovered_tokens=discovered_tokens,
            )
            all_candidates.extend(cands)
            total_in_window += win_cnt

        succeeded: list[dict] = []
        failed: list[dict] = []
        for job in all_candidates:
            try:
                page.goto(job["url"], wait_until="domcontentloaded", timeout=45000)
                page.wait_for_timeout(int(random.uniform(1200, 2000)))
                h1 = page.locator("h1").first
                if h1.count() > 0 and h1.inner_text().strip():
                    job["title"] = h1.inner_text().strip()
                main_el = page.locator("main").first
                full_text = main_el.inner_text().strip() if main_el.count() > 0 else page.inner_text("body").strip()
                if full_text:
                    job["raw_text"] = full_text
                    succeeded.append(job)
                else:
                    failed.append(job)
            except Exception:
                failed.append(job)

        browser.close()

    stats = {
        "mode": "patchright_fallback",
        "proxy_enabled": bool(resolved_proxy_url),
        "total_in_window": total_in_window,
        "new_discovered": len(all_candidates),
        "new_full_fetched": len(succeeded),
        "failed_details": len(failed),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    return succeeded, None, stats


def scrape_and_queue_divar_jobs(
    known_ids: set[str],
    since_utc_ts: float,
    on_tokens_discovered,
    get_unfetched_batch,
    on_details_batch,
    max_details_per_run: int = MAX_DETAILS_PER_RUN,
    max_wall_seconds: float = MAX_SCRAPE_WALL_SECONDS,
) -> tuple[str | None, dict]:
    """
    اسکرپ ضد-گلوله‌برفی با صف پایدار pending_jobs:
    ۱) ابتدا تمام توکن‌های بازه زمانی را (~۱ دقیقه) کشف و با on_tokens_discovered در دیتابیس قفل می‌کند.
    ۲) سپس تا سقف ایمن هر نوبت (max_details_per_run / max_wall_seconds) متن ۱۰۰٪ کامل آگهی‌های صف را
       می‌خواند و هر ۵۰ مورد یک‌بار در دیتابیس ذخیره می‌کند.
    """
    t_start = time.perf_counter()
    target_urls = load_target_urls()

    try:
        with managed_proxy() as resolved_proxy_url:
            _, _, stats = asyncio.run(
                _scrape_via_direct_api_async(
                    target_urls=target_urls,
                    seen_ids=known_ids,
                    since_utc_ts=since_utc_ts,
                    proxy_url=resolved_proxy_url,
                    on_tokens_discovered=on_tokens_discovered,
                    get_unfetched_batch=get_unfetched_batch,
                    on_details_batch=on_details_batch,
                    max_details_per_run=max_details_per_run,
                    max_wall_seconds=max_wall_seconds,
                )
            )
            stats["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

            if stats["total_in_window"] == 0 and stats["list_pages_fetched"] <= 1 and stats["details_attempted"] == 0:
                return (
                    "هیچ آگهی‌ای از API دیوار دریافت نشد (احتمال محدودیت IP پروکسی ایران یا تغییر موقت دیوار).",
                    stats,
                )

            return None, stats

    except Exception as e:
        safe_detail = re.sub(r"vless://\S+", "vless://<redacted>", str(e))[:240]
        detail_suffix = f" ({safe_detail})" if safe_detail else ""
        return (
            f"خطا در اتصال یا اسکرپ دیوار از طریق پروکسی ایران: {type(e).__name__}{detail_suffix}",
            {"elapsed_sec": round(time.perf_counter() - t_start, 2)},
        )


def scrape_new_divar_jobs(
    seen_ids: set[str],
    since_utc_ts: float,
) -> tuple[list[dict], str | None, dict]:
    """
    استخراج ۱۰۰٪ آگهی‌های جدید ثبت‌شده از زمان since_utc_ts تا الان با متن کامل و بدون فیلتر تیتری.
    - مسیر اصلی: ارتباط مستقیم و فوق‌سریع با API داخلی دیوار از طریق پروکسی VLESS ایران (Xray-core).
    - خروجی: (لیست آگهی‌های جدید با متن کامل، پیام خطا در صورت مشکل، آمار عددی بدون اطلاعات شخصی).
    """
    t_start = time.perf_counter()
    storage_state = _load_storage_state()
    target_urls = load_target_urls()
    force_browser = os.environ.get("FORCE_BROWSER_SCRAPER", "").lower() == "true"

    try:
        with managed_proxy() as resolved_proxy_url:
            if force_browser:
                return _scrape_via_patchright_fallback(
                    target_urls=target_urls,
                    seen_ids=seen_ids,
                    since_utc_ts=since_utc_ts,
                    storage_state=storage_state,
                    resolved_proxy_url=resolved_proxy_url,
                    t_start=t_start,
                )

            full_jobs, failed_jobs, stats = asyncio.run(
                _scrape_via_direct_api_async(
                    target_urls=target_urls,
                    seen_ids=seen_ids,
                    since_utc_ts=since_utc_ts,
                    proxy_url=resolved_proxy_url,
                )
            )
            stats["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

            if stats["total_in_window"] == 0 and stats["list_pages_fetched"] <= 1:
                return (
                    [],
                    "هیچ آگهی‌ای از API دیوار دریافت نشد (احتمال محدودیت IP پروکسی ایران یا تغییر موقت دیوار).",
                    stats,
                )

            return full_jobs, None, stats

    except Exception as e:
        safe_detail = re.sub(r"vless://\S+", "vless://<redacted>", str(e))[:240]
        detail_suffix = f" ({safe_detail})" if safe_detail else ""
        return (
            [],
            f"خطا در اتصال یا اسکرپ دیوار از طریق پروکسی ایران: {type(e).__name__}{detail_suffix}",
            {"elapsed_sec": round(time.perf_counter() - t_start, 2)},
        )
