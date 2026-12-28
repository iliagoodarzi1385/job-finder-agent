import json
import os

# --- حالت حریم خصوصی لاگ‌ها (برای ریپوی عمومی GitHub Actions) ---
# روی GitHub Actions به‌صورت خودکار true است تا هیچ متن آگهی، فیدبک، نام شرکت، پروفایل
# یا قانون یادگرفته‌شده‌ای در لاگ عمومی چاپ نشود (فقط آمار عددی خشک).
PRIVACY_LOGS = os.environ.get("PRIVACY_LOGS", "").lower() == "true" or (
    os.environ.get("GITHUB_ACTIONS") == "true"
)

# --- مسیر پوشه داده‌های خصوصی (در معماری ۲ ریپو، از ریپوی خصوصی کلون می‌شود) ---
DATA_DIR = os.environ.get("DATA_DIR", "data")
TARGETS_CONFIG_PATH = os.path.join(DATA_DIR, "targets.json")

# --- تنظیمات مدل‌های جمنای و زنجیره جایگزین (Fallback Chain) ---
PRIMARY_MODEL = "gemini-helium"
MODEL_NAME = PRIMARY_MODEL
THINKING_LEVEL = "medium"  # مقادیر مجاز برای هلیوم و هیدروژن: low | medium | high | xhigh (medium سریع و بدون تایم‌اوت روی بسته‌های بزرگ)

MODEL_FALLBACK_CHAIN = [
    {
        "type": "model",
        "name": "gemini-helium",
        "label": "Gemini Helium",
    },
    {
        "type": "model",
        "name": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen",
    },
    {
        "type": "agent",
        "name": "antigravity-preview-09-2026",
        "agent_model": "gemini-helium",
        "label": "Antigravity Agent (Gemini Helium)",
    },
]

# مدل امبدینگ برای جستجوی معنایی در sqlite-vec (سهمیه کاملاً جدا از هلیوم دارد)
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIM = 768

# --- تنظیمات پنجره زمانی اسکرپ دیوار (جایگزین محدودیت‌های مصنوعی ۲۵ آگهی / ۸ اسکرول / ۸ تکراری) ---
# در اولین اجرا (وقتی هنوز سابقه زمان اجرای قبلی نداریم) دقیقاً آگهی‌های ۲ ساعت گذشته را می‌خواند.
# از اجرای دوم به بعد، دقیقاً از زمان شروع اجرای قبلی تا الان (+ حاشیه کوچک هم‌پوشانی امن بدون تکرار) را می‌خواند.
INITIAL_LOOKBACK_HOURS = 2.0
TIME_WINDOW_OVERLAP_MINUTES = 10  # حاشیه اطمینان برای آگهی‌های لب‌مرزی؛ تکراری‌ها از seen_jobs/pending_jobs خودکار رد می‌شوند
DETAIL_FETCH_CONCURRENCY = 3      # هماهنگ با سقف واقعی ~۱ درخواست/ثانیه دیوار روی تک‌آی‌پی پروکسی ایران
DETAIL_FETCH_MIN_INTERVAL_SEC = 0.85  # فاصله اولیه تطبیقی (بازه ۰.۶۵ تا ۱.۱۵ ثانیه) برای به حداقل رساندن 429 دیوار
DETAIL_FETCH_RETRIES = 5          # تعداد تلاش مجدد واقعی برای آگهی‌هایی که خطای شبکه/429 بدهند

# کنترل سقف ایمن هر نوبت (هیچ آگهی‌ای حذف نمی‌شود؛ مازاد صف در جدول pending_jobs قفل می‌ماند و نوبت بعد بدون اسکرپ مجدد پردازش می‌شود)
MAX_DETAILS_PER_RUN = 650         # حداکثر آگهی برای دریافت متن کامل در یک نوبت (~۱۰–۱۲ دقیقه)
MAX_SCRAPE_WALL_SECONDS = 900     # سقف نرم ۱۵ دقیقه برای اسکرپ جزئیات در یک نوبت
MAX_EVAL_JOBS_PER_RUN = 650       # حداکثر آگهی برای ارزیابی در یک نوبت
SOFT_RUN_DEADLINE_SECONDS = 2100  # سقف نرم ۳۵ دقیقه (از ۵۵ دقیقه گیتهاب) تا تلگرام و ذخیره دیتابیس همیشه با خیال راحت کامل شوند

# --- تنظیمات حافظه معنایی (بدون سقف عددی برای فیدبک‌ها و بدون سقف ۳۵ برای قوانین فعال) ---
SEMANTIC_REPOST_THRESHOLD = 0.86
LEXICAL_TITLE_REPOST_THRESHOLD = 0.85
LEXICAL_BODY_REPOST_THRESHOLD = 0.82

# محدودیت ۷ (تنها برای امبدینگ، جهت نخوردن به سقف 30K TPM مدل امبدینگ — هلیوم متن ۱۰۰٪ کامل را می‌گیرد)
EMBEDDING_JOB_CHAR_LIMIT = 140
EMBEDDING_FEEDBACK_JOB_CHAR_LIMIT = 300
EMBEDDING_SAFE_TOKENS_PER_CHUNK = 7500   # بسته‌های سبک زیر سقف واقعی 30K TPM رایگان gemini-embedding-2 (بدون طوفان 429)

# نگهبان ایمنی خودکار برای سقف فیزیکی 250K TPM و جلوگیری از تایم‌اوت سرور گوگل (بسته‌های ~۱۲۰–۱۳۵ آگهی)
SAFE_INPUT_TOKEN_BUDGET = 80000
EVAL_OUTPUT_RETURN_THRESHOLD = 0.12      # همه آگهی‌ها ۱۰۰٪ کامل خوانده می‌شوند؛ فقط موارد ≥۰.۱۲ در JSON خروجی برمی‌گردند تا خروجی سریع و بدون قطع‌شدگی باشد

# --- کنترل ریاضی نسبت منفی کاذب (FN) به مثبت کاذب (FP) و سطوح برچسب‌گذاری ---
FN_TO_FP_COST_RATIO = 5.0
SEND_THRESHOLD = 1.0 / (1.0 + FN_TO_FP_COST_RATIO)  # حدود 0.17
TOP_JOB_THRESHOLD = 0.50                              # ۵۰٪ به بالا = آگهی برتر (ارسال همیشه بی‌صدا)
HIGH_CONFIDENCE_THRESHOLD = TOP_JOB_THRESHOLD         # حفظ سازگاری با ارجاعات قبلی

LABEL_TOP_JOB = "🔵 آگهی برتر"
LABEL_GOOD_JOB = "🟢 آگهی خوب"
LABEL_UNSUITABLE_JOB = "🟡 آگهی نامناسب"


def classify_job_tier(fit_probability: float) -> str:
    """طبقه‌بندی یکپارچه آگهی برای تلگرام و ذخیره در دیتابیس."""
    if fit_probability >= TOP_JOB_THRESHOLD:
        return LABEL_TOP_JOB
    if fit_probability >= SEND_THRESHOLD:
        return LABEL_GOOD_JOB
    return LABEL_UNSUITABLE_JOB

# --- مدیریت سهمیه و Retry ---
DAILY_HELIUM_SOFT_LIMIT = 20
RETRY_WAIT_SECONDS = 12

DEFAULT_TARGET_URLS = [
    "https://divar.ir/s/tehran/jobs",
]


def load_target_urls() -> list[str]:
    """خواندن لیست لینک‌های هدف از فایل خصوصی data/targets.json (تا لینک‌ها در ریپوی عمومی نباشند)."""
    if os.path.exists(TARGETS_CONFIG_PATH):
        try:
            with open(TARGETS_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            urls = data.get("target_urls") if isinstance(data, dict) else data
            if isinstance(urls, list) and urls:
                return [str(u).strip() for u in urls if str(u).strip()]
        except Exception:
            pass
    return list(DEFAULT_TARGET_URLS)
