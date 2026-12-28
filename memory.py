import difflib
import os
import re
import sqlite3
import struct
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

try:
    import sqlite_vec
except ImportError:
    sqlite_vec = None

from config import (
    DATA_DIR,
    EMBEDDING_DIM,
    INITIAL_LOOKBACK_HOURS,
    LABEL_GOOD_JOB,
    LABEL_TOP_JOB,
    LABEL_UNSUITABLE_JOB,
    LEXICAL_BODY_REPOST_THRESHOLD,
    LEXICAL_TITLE_REPOST_THRESHOLD,
    SEMANTIC_REPOST_THRESHOLD,
    SEND_THRESHOLD,
    TIME_WINDOW_OVERLAP_MINUTES,
    TOP_JOB_THRESHOLD,
    classify_job_tier,
)

DB_PATH = os.path.join(DATA_DIR, "jobs.db")
SYSTEM_PROMPT_PATH = os.path.join(DATA_DIR, "system_prompt.md")
PROFILE_PATH = os.path.join(DATA_DIR, "profile.md")
LEARNED_RULES_PATH = os.path.join(DATA_DIR, "learned_rules.md")

CATEGORY_TITLES_FA = {
    "hard_preference": "معیارها و خط قرمزهای جدی",
    "tradeoff": "قواعد بده‌بستان و تغییر وزن معیارها",
    "red_flag": "نشانه‌های هشدار و آگهی‌های مشکوک/فیک",
    "company_pattern": "الگوهای کارفرماها و شرکت‌ها",
    "soft_preference": "ترجیحات انعطاف‌پذیر",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pacific_today_str() -> str:
    """تاریخ امروز به وقت Pacific Time آمریکا (زمان ریست روزانه سهمیه RPD در Google AI Studio)."""
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")
        except Exception:
            pass
    return datetime.now(timezone(timedelta(hours=-8))).strftime("%Y-%m-%d")


def _serialize_f32(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *(float(x) for x in vector))


def _connect() -> tuple[sqlite3.Connection, bool]:
    """اتصال به SQLite و بارگذاری اکستنشن sqlite-vec در صورت در دسترس بودن."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    vec_ready = False
    if sqlite_vec is not None and hasattr(conn, "enable_load_extension"):
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            vec_ready = True
        except Exception:
            try:
                conn.enable_load_extension(False)
            except Exception:
                pass
    return conn, vec_ready


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip().lower())
    return re.sub(r"[^\w\s\u0600-\u06FF]", "", text)


def init_db():
    conn, vec_ready = _connect()
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_jobs (
                    job_id TEXT PRIMARY KEY,
                    url TEXT,
                    title TEXT,
                    raw_text TEXT,
                    norm_title TEXT,
                    first_seen_at TEXT,
                    fit_probability REAL,
                    tier_label TEXT,
                    suspicion_level TEXT,
                    sent_to_telegram INTEGER DEFAULT 0,
                    telegram_message_id INTEGER,
                    decision_summary TEXT
                );

                CREATE TABLE IF NOT EXISTS feedback_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT,
                    feedback_text TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS entity_reputation (
                    entity_name TEXT PRIMARY KEY,
                    notes TEXT,
                    risk_level TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE TABLE IF NOT EXISTS learned_rules (
                    rule_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    confidence TEXT DEFAULT 'medium',
                    evidence_count INTEGER DEFAULT 1,
                    status TEXT DEFAULT 'active',
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS api_usage_log (
                    pt_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    call_count INTEGER DEFAULT 0,
                    last_called_at TEXT,
                    PRIMARY KEY (pt_date, model_name)
                );

                CREATE TABLE IF NOT EXISTS pending_jobs (
                    job_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    title TEXT,
                    raw_text TEXT DEFAULT '',
                    discovered_at TEXT NOT NULL,
                    fetched_at TEXT
                );
                """
            )
            # مهاجرت ایمن دیتابیس‌های موجود برای افزودن ستون tier_label (🔵 آگهی برتر / 🟢 آگهی خوب / 🟡 آگهی نامناسب)
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(seen_jobs)").fetchall()
            }
            if "tier_label" not in existing_cols:
                conn.execute("ALTER TABLE seen_jobs ADD COLUMN tier_label TEXT")
            conn.execute(
                """
                UPDATE seen_jobs
                SET tier_label = CASE
                    WHEN COALESCE(fit_probability, 0.0) >= ? THEN ?
                    WHEN COALESCE(fit_probability, 0.0) >= ? OR COALESCE(sent_to_telegram, 0) = 1 THEN ?
                    ELSE ?
                END
                WHERE tier_label IS NULL OR TRIM(tier_label) = ''
                """,
                (
                    TOP_JOB_THRESHOLD,
                    LABEL_TOP_JOB,
                    SEND_THRESHOLD,
                    LABEL_GOOD_JOB,
                    LABEL_UNSUITABLE_JOB,
                ),
            )
            if vec_ready:
                conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS job_embeddings_vec USING vec0(
                        job_id TEXT PRIMARY KEY,
                        embedding float[{EMBEDDING_DIM}] distance_metric=cosine
                    )
                    """
                )
                conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS feedback_embeddings_vec USING vec0(
                        feedback_id INTEGER PRIMARY KEY,
                        embedding float[{EMBEDDING_DIM}] distance_metric=cosine
                    )
                    """
                )
    finally:
        conn.close()


def read_text_file(path: str, fallback: str = "") -> str:
    if not os.path.exists(path):
        return fallback
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    return content if content else fallback


def write_text_file(path: str, content: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def get_seen_job_ids() -> set[str]:
    conn, _ = _connect()
    try:
        rows = conn.execute("SELECT job_id FROM seen_jobs").fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def get_pending_job_ids() -> set[str]:
    conn, _ = _connect()
    try:
        rows = conn.execute("SELECT job_id FROM pending_jobs").fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def enqueue_pending_jobs(jobs: list[dict]) -> int:
    """ثبت فوری توکن‌های تازه کشف‌شده در صف پایدار pending_jobs تا در خطای موقت هرگز دوباره اسکرپ یا گم نشوند."""
    if not jobs:
        return 0
    now = _utc_now()
    conn, _ = _connect()
    added = 0
    try:
        with conn:
            for j in jobs:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO pending_jobs
                    (job_id, url, title, raw_text, discovered_at, fetched_at)
                    VALUES (?, ?, ?, '', ?, NULL)
                    """,
                    (j["id"], j["url"], (j.get("title") or "").strip() or "بدون عنوان", now),
                )
                if cur.rowcount > 0:
                    added += 1
        return added
    finally:
        conn.close()


def get_unfetched_pending_jobs(limit: int = 650) -> list[dict]:
    """خواندن آگهی‌های صف که هنوز متن کاملشان از دیوار گرفته نشده (به ترتیب قدیمی‌ترین اول برای تخلیه منظم)."""
    conn, _ = _connect()
    try:
        rows = conn.execute(
            """
            SELECT job_id, url, title
            FROM pending_jobs
            WHERE COALESCE(raw_text, '') = ''
            ORDER BY discovered_at ASC, rowid ASC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [
            {"id": r[0], "url": r[1], "title": r[2] or "بدون عنوان", "raw_text": ""}
            for r in rows
        ]
    finally:
        conn.close()


def save_pending_job_details(jobs: list[dict]):
    """ذخیره تدریجی متن ۱۰۰٪ کامل آگهی‌های دریافت‌شده در pending_jobs تا هرگز دوباره دانلود نشوند."""
    if not jobs:
        return
    now = _utc_now()
    conn, _ = _connect()
    try:
        with conn:
            for j in jobs:
                conn.execute(
                    """
                    UPDATE pending_jobs
                    SET title = ?, raw_text = ?, fetched_at = ?
                    WHERE job_id = ?
                    """,
                    (j.get("title") or "بدون عنوان", j.get("raw_text") or "", now, j["id"]),
                )
    finally:
        conn.close()


def delete_pending_jobs(job_ids: list[str]):
    """حذف آگهی‌های پردازش‌شده یا حذف‌شده (۴۰۴) از صف انتظار."""
    if not job_ids:
        return
    conn, _ = _connect()
    try:
        with conn:
            conn.executemany(
                "DELETE FROM pending_jobs WHERE job_id = ?",
                [(jid,) for jid in job_ids],
            )
    finally:
        conn.close()


def get_ready_pending_jobs(limit: int = 650) -> list[dict]:
    """خواندن آگهی‌های دارای متن ۱۰۰٪ کامل که آماده ارسال به جمنای هستند."""
    conn, _ = _connect()
    try:
        rows = conn.execute(
            """
            SELECT job_id, url, title, raw_text
            FROM pending_jobs
            WHERE COALESCE(raw_text, '') != ''
            ORDER BY discovered_at ASC, rowid ASC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [
            {"id": r[0], "url": r[1], "title": r[2] or "بدون عنوان", "raw_text": r[3]}
            for r in rows
        ]
    finally:
        conn.close()


def get_pending_queue_counts() -> tuple[int, int]:
    """برگرداندن تعداد (در انتظار دریافت متن کامل، آماده ارزیابی جمنای) در صف پایدار."""
    conn, _ = _connect()
    try:
        unfetched = int(
            conn.execute("SELECT COUNT(*) FROM pending_jobs WHERE COALESCE(raw_text, '') = ''").fetchone()[0]
        )
        ready = int(
            conn.execute("SELECT COUNT(*) FROM pending_jobs WHERE COALESCE(raw_text, '') != ''").fetchone()[0]
        )
        return unfetched, ready
    finally:
        conn.close()


def get_vector_counts() -> tuple[int, int]:
    """تعداد بردارهای ذخیره‌شده در جداول sqlite-vec برای جلوگیری از امبدینگ اضافی وقتی حافظه هنوز خالی است."""
    conn, vec_ready = _connect()
    try:
        if not vec_ready:
            return 0, 0
        j_cnt = int(conn.execute("SELECT COUNT(*) FROM job_embeddings_vec").fetchone()[0])
        f_cnt = int(conn.execute("SELECT COUNT(*) FROM feedback_embeddings_vec").fetchone()[0])
        return j_cnt, f_cnt
    except Exception:
        return 0, 0
    finally:
        conn.close()


def get_bot_state(key: str, default: str = "") -> str:
    conn, _ = _connect()
    try:
        row = conn.execute("SELECT value FROM bot_state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default
    finally:
        conn.close()


def set_bot_state(key: str, value: str):
    conn, _ = _connect()
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO bot_state (key, value) VALUES (?, ?)",
                (key, str(value)),
            )
    finally:
        conn.close()


def get_scan_since_timestamp(now_ts: float) -> float:
    """
    محاسبه دقیق شروع پنجره زمانی اسکرپ:
    - در اولین اجرا (بدون سابقه قبلی): دقیقاً ۲ ساعت قبل از زمان شروع اجرا.
    - از اجرای دوم به بعد: زمان شروع آخرین اجرای موفق منهای حاشیه کوچک هم‌پوشانی (تکراری‌ها از seen_jobs حذف می‌شوند).
    """
    raw = get_bot_state("last_scan_started_ts", "")
    if raw:
        try:
            prev_ts = float(raw)
            if prev_ts > 0 and prev_ts <= now_ts:
                return prev_ts - (TIME_WINDOW_OVERLAP_MINUTES * 60.0)
        except ValueError:
            pass
    return now_ts - (INITIAL_LOOKBACK_HOURS * 3600.0)


def set_last_scan_started_timestamp(ts: float):
    set_bot_state("last_scan_started_ts", f"{ts:.3f}")


def record_api_usage(model_name: str) -> int:
    pt_date = _pacific_today_str()
    now = _utc_now()
    conn, _ = _connect()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO api_usage_log (pt_date, model_name, call_count, last_called_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(pt_date, model_name) DO UPDATE SET
                    call_count = call_count + 1,
                    last_called_at = excluded.last_called_at
                """,
                (pt_date, model_name, now),
            )
        row = conn.execute(
            "SELECT call_count FROM api_usage_log WHERE pt_date = ? AND model_name = ?",
            (pt_date, model_name),
        ).fetchone()
        return int(row[0]) if row else 1
    finally:
        conn.close()


def get_today_api_usage() -> dict[str, int]:
    pt_date = _pacific_today_str()
    conn, _ = _connect()
    try:
        rows = conn.execute(
            "SELECT model_name, call_count FROM api_usage_log WHERE pt_date = ?",
            (pt_date,),
        ).fetchall()
        return {r[0]: int(r[1]) for r in rows}
    finally:
        conn.close()


def save_job_embedding(job_id: str, embedding: list[float] | None):
    if not embedding or len(embedding) != EMBEDDING_DIM:
        return
    conn, vec_ready = _connect()
    if not vec_ready:
        conn.close()
        return
    try:
        blob = _serialize_f32(embedding)
        with conn:
            conn.execute("DELETE FROM job_embeddings_vec WHERE job_id = ?", (job_id,))
            conn.execute(
                "INSERT INTO job_embeddings_vec (job_id, embedding) VALUES (?, ?)",
                (job_id, blob),
            )
    finally:
        conn.close()


def save_feedback_embedding(feedback_id: int, embedding: list[float] | None):
    if not embedding or len(embedding) != EMBEDDING_DIM:
        return
    conn, vec_ready = _connect()
    if not vec_ready:
        conn.close()
        return
    try:
        blob = _serialize_f32(embedding)
        with conn:
            conn.execute("DELETE FROM feedback_embeddings_vec WHERE feedback_id = ?", (feedback_id,))
            conn.execute(
                "INSERT INTO feedback_embeddings_vec (feedback_id, embedding) VALUES (?, ?)",
                (feedback_id, blob),
            )
    finally:
        conn.close()


def find_similar_reposts(
    title: str,
    raw_text: str,
    embedding: list[float] | None = None,
    exclude_job_id: str | None = None,
) -> dict:
    """
    تشخیص بازنشر تکراری همان آگهی با لینک جدید (حتی با تغییر جمله‌بندی و عنوان).
    - جستجوی معنایی با sqlite-vec بدون سقف k=8 (تمام رکوردهای بالای آستانه در کل تاریخچه را پیدا می‌کند).
    - لیست کامل تاریخ‌ها و عنوان‌ها بدون برش ۵تایی و ۳تایی برگردانده می‌شود.
    - مقایسه متنی difflib صرفاً به‌عنوان پشتیبان سبک روی ۳۰۰ آگهی اخیر حفظ شده تا مصرف CPU منفجر نشود.
    """
    conn, vec_ready = _connect()
    matches_by_id: dict[str, dict] = {}
    used_semantic = False

    try:
        # ۱. جستجوی معنایی روی کل تاریخچه با توسعه پویای k (بدون سقف مصنوعی k=8)
        if vec_ready and embedding and len(embedding) == EMBEDDING_DIM:
            vec_count = int(conn.execute("SELECT COUNT(*) FROM job_embeddings_vec").fetchone()[0])
            if vec_count > 0:
                used_semantic = True
                blob = _serialize_f32(embedding)
                k = min(64, vec_count)
                vec_rows: list[tuple] = []
                while True:
                    vec_rows = conn.execute(
                        """
                        SELECT job_id, distance
                        FROM job_embeddings_vec
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance ASC
                        """,
                        (blob, k),
                    ).fetchall()
                    if not vec_rows or k >= vec_count:
                        break
                    farthest_sim = max(0.0, 1.0 - float(vec_rows[-1][1]))
                    if farthest_sim < SEMANTIC_REPOST_THRESHOLD:
                        break
                    k = min(vec_count, k * 2)

                for old_id, distance in vec_rows:
                    if exclude_job_id and old_id == exclude_job_id:
                        continue
                    similarity = max(0.0, 1.0 - float(distance))
                    if similarity >= SEMANTIC_REPOST_THRESHOLD:
                        meta = conn.execute(
                            "SELECT title, first_seen_at FROM seen_jobs WHERE job_id = ?",
                            (old_id,),
                        ).fetchone()
                        if meta:
                            matches_by_id[old_id] = {
                                "job_id": old_id,
                                "title": meta[0],
                                "seen_at": (meta[1] or "")[:10],
                                "similarity": round(similarity, 3),
                            }

        # ۲. پشتیبان سبک متنی (محدود به ۳۰۰ آگهی اخیر برای جلوگیری از گلوگاه CPU)
        norm_t = normalize_text(title)
        snippet = normalize_text(raw_text)[:350]
        rows = conn.execute(
            "SELECT job_id, title, norm_title, raw_text, first_seen_at FROM seen_jobs "
            "ORDER BY first_seen_at DESC LIMIT 300"
        ).fetchall()

        for old_id, old_title, old_norm_t, old_raw, seen_at in rows:
            if (exclude_job_id and old_id == exclude_job_id) or old_id in matches_by_id:
                continue
            title_sim = difflib.SequenceMatcher(None, norm_t, old_norm_t or "").ratio()
            body_sim = difflib.SequenceMatcher(None, snippet, normalize_text(old_raw or "")[:350]).ratio()
            if title_sim > LEXICAL_TITLE_REPOST_THRESHOLD or body_sim > LEXICAL_BODY_REPOST_THRESHOLD:
                matches_by_id[old_id] = {
                    "job_id": old_id,
                    "title": old_title,
                    "seen_at": (seen_at or "")[:10],
                    "similarity": round(max(title_sim, body_sim), 3),
                }
    finally:
        conn.close()

    sorted_matches = sorted(
        matches_by_id.values(),
        key=lambda x: (x["similarity"], x["seen_at"]),
        reverse=True,
    )
    return {
        "repost_count": len(sorted_matches),
        "previous_dates": [m["seen_at"] for m in sorted_matches if m["seen_at"]],
        "max_similarity": sorted_matches[0]["similarity"] if sorted_matches else 0.0,
        "similar_previous_titles": [m["title"] for m in sorted_matches if m.get("title")],
        "detection_method": "semantic+lexical" if used_semantic else "lexical",
    }


def find_all_anchor_examples_ranked(job_embeddings: list[list[float]] | None = None) -> list[dict]:
    """
    حذف کامل محدودیت ۹ (سقف ۵+۲) و برش ۳۵۰ کاراکتری متن آگهی (محدودیت ۸):
    - تمام فیدبک‌های ثبت‌شده در آرشیو را با متن کامل آگهی مربوطه برمی‌گرداند.
    - بر اساس بیشترین شباهت معنایی به آگهی‌های این نوبت (sqlite-vec) مرتب می‌کند
      تا اگر ماه‌ها بعد حجم کل به سقف فیزیکی 250K TPM گوگل نزدیک شد، مهم‌ترین‌ها اولویت اول باشند.
    """
    conn, vec_ready = _connect()
    try:
        best_scores: dict[int, float] = {}
        if vec_ready and job_embeddings:
            fb_vec_count = int(conn.execute("SELECT COUNT(*) FROM feedback_embeddings_vec").fetchone()[0])
            if fb_vec_count > 0:
                for emb in job_embeddings:
                    if not emb or len(emb) != EMBEDDING_DIM:
                        continue
                    blob = _serialize_f32(emb)
                    vec_rows = conn.execute(
                        """
                        SELECT feedback_id, distance
                        FROM feedback_embeddings_vec
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance ASC
                        """,
                        (blob, fb_vec_count),
                    ).fetchall()
                    for fb_id, dist in vec_rows:
                        sim = max(0.0, 1.0 - float(dist))
                        if sim > best_scores.get(int(fb_id), -1.0):
                            best_scores[int(fb_id)] = sim

        all_rows = conn.execute(
            """
            SELECT f.id, COALESCE(j.title, 'فیدبک عمومی'), COALESCE(j.raw_text, ''), f.feedback_text, f.created_at
            FROM feedback_log f
            LEFT JOIN seen_jobs j ON j.job_id = f.job_id
            ORDER BY f.id DESC
            """
        ).fetchall()

        anchors = []
        for row in all_rows:
            fb_id = int(row[0])
            sim = best_scores.get(fb_id)
            item = {
                "feedback_id": fb_id,
                "title": row[1],
                "full_job_text": row[2],
                "user_feedback": row[3],
                "created_at": (row[4] or "")[:10],
            }
            if sim is not None:
                item["similarity"] = round(sim, 3)
            anchors.append(item)

        # مرتب‌سازی: ابتدا بالاترین شباهت معنایی، و در صورت نبود امبدینگ جدیدترین فیدبک‌ها
        anchors.sort(
            key=lambda x: (x.get("similarity", -1.0), x["feedback_id"]),
            reverse=True,
        )
        return anchors
    finally:
        conn.close()


def get_active_learned_rules() -> list[dict]:
    """خواندن تمام قوانین ساختاریافته فعال (بدون سقف عددی ۳۵)."""
    conn, _ = _connect()
    try:
        rows = conn.execute(
            """
            SELECT rule_id, category, rule_text, confidence, evidence_count, updated_at
            FROM learned_rules
            WHERE status = 'active'
            ORDER BY evidence_count DESC, updated_at DESC
            """
        ).fetchall()
        return [
            {
                "rule_id": r[0],
                "category": r[1],
                "rule_text": r[2],
                "confidence": r[3],
                "evidence_count": r[4],
                "updated_at": (r[5] or "")[:10],
            }
            for r in rows
        ]
    finally:
        conn.close()


def sync_learned_rules_markdown():
    rules = get_active_learned_rules()
    if not rules:
        return

    grouped: dict[str, list[dict]] = {}
    for r in rules:
        grouped.setdefault(r["category"], []).append(r)

    lines = ["# قوانین و ترجیحات یادگرفته‌شده از فیدبک‌ها", ""]
    ordered_categories = list(CATEGORY_TITLES_FA.keys()) + [
        c for c in grouped.keys() if c not in CATEGORY_TITLES_FA
    ]

    for cat in ordered_categories:
        cat_rules = grouped.get(cat)
        if not cat_rules:
            continue
        title = CATEGORY_TITLES_FA.get(cat, cat)
        lines.append(f"## {title}")
        for r in cat_rules:
            lines.append(
                f"- `{r['rule_id']}` *(اطمینان: {r['confidence']} | تکرار: {r['evidence_count']})*: {r['rule_text']}"
            )
        lines.append("")

    write_text_file(LEARNED_RULES_PATH, "\n".join(lines))


def apply_rule_operations(operations: list) -> int:
    if not operations:
        return 0

    now = _utc_now()
    changed = 0
    conn, _ = _connect()
    try:
        with conn:
            for op in operations:
                rule_id = (op.rule_id or "").strip()
                if not rule_id:
                    continue

                for old_id in getattr(op, "replaces_rule_ids", []) or []:
                    old_clean = (old_id or "").strip()
                    if old_clean and old_clean != rule_id:
                        conn.execute(
                            "UPDATE learned_rules SET status = 'archived', updated_at = ? WHERE rule_id = ?",
                            (now, old_clean),
                        )

                if op.action == "archive":
                    conn.execute(
                        "UPDATE learned_rules SET status = 'archived', updated_at = ? WHERE rule_id = ?",
                        (now, rule_id),
                    )
                    changed += 1
                    continue

                existing = conn.execute(
                    "SELECT evidence_count FROM learned_rules WHERE rule_id = ?",
                    (rule_id,),
                ).fetchone()

                if existing:
                    new_count = int(existing[0]) + 1
                    conn.execute(
                        """
                        UPDATE learned_rules
                        SET category = ?, rule_text = ?, confidence = ?,
                            evidence_count = ?, status = 'active', updated_at = ?
                        WHERE rule_id = ?
                        """,
                        (op.category, op.rule_text.strip(), op.confidence, new_count, now, rule_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO learned_rules
                        (rule_id, category, rule_text, confidence, evidence_count, status, created_at, updated_at)
                        VALUES (?, ?, ?, ?, 1, 'active', ?, ?)
                        """,
                        (rule_id, op.category, op.rule_text.strip(), op.confidence, now, now),
                    )
                changed += 1
    finally:
        conn.close()

    if changed > 0:
        sync_learned_rules_markdown()
    return changed


def get_entity_reputations() -> list[dict]:
    conn, _ = _connect()
    try:
        rows = conn.execute(
            "SELECT entity_name, risk_level, notes FROM entity_reputation"
        ).fetchall()
        return [{"entity": r[0], "risk": r[1], "notes": r[2]} for r in rows]
    finally:
        conn.close()


def upsert_entity_reputation(entity_name: str, risk_level: str, notes: str):
    if not entity_name or not entity_name.strip():
        return
    conn, _ = _connect()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO entity_reputation (entity_name, notes, risk_level, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(entity_name) DO UPDATE SET
                    notes = excluded.notes,
                    risk_level = excluded.risk_level,
                    updated_at = excluded.updated_at
                """,
                (entity_name.strip(), notes.strip(), risk_level, _utc_now()),
            )
    finally:
        conn.close()


def save_evaluated_job(
    job: dict,
    fit_probability: float,
    suspicion_level: str,
    sent_to_telegram: bool,
    telegram_message_id: int | None,
    decision_summary: str,
    embedding: list[float] | None = None,
    tier_label: str | None = None,
):
    resolved_tier = tier_label or classify_job_tier(fit_probability)
    conn, _ = _connect()
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO seen_jobs
                (job_id, url, title, raw_text, norm_title, first_seen_at,
                 fit_probability, tier_label, suspicion_level, sent_to_telegram,
                 telegram_message_id, decision_summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job["id"],
                    job["url"],
                    job["title"],
                    job["raw_text"],
                    normalize_text(job["title"]),
                    _utc_now(),
                    fit_probability,
                    resolved_tier,
                    suspicion_level,
                    1 if sent_to_telegram else 0,
                    telegram_message_id,
                    decision_summary,
                ),
            )
    finally:
        conn.close()

    if embedding:
        save_job_embedding(job["id"], embedding)


def get_job_by_id_or_msg(job_id: str | None = None, msg_id: int | None = None) -> dict | None:
    conn, _ = _connect()
    try:
        row = None
        if job_id:
            row = conn.execute(
                "SELECT job_id, title, url, raw_text FROM seen_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not row and msg_id:
            row = conn.execute(
                "SELECT job_id, title, url, raw_text FROM seen_jobs WHERE telegram_message_id = ?",
                (msg_id,),
            ).fetchone()
    finally:
        conn.close()

    if not row:
        return None
    return {"id": row[0], "title": row[1], "url": row[2], "raw_text": row[3]}


def log_feedback(job_id: str | None, feedback_text: str) -> int:
    conn, _ = _connect()
    try:
        with conn:
            cursor = conn.execute(
                "INSERT INTO feedback_log (job_id, feedback_text, created_at) VALUES (?, ?, ?)",
                (job_id, feedback_text, _utc_now()),
            )
            return int(cursor.lastrowid)
    finally:
        conn.close()
