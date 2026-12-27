# ساختار ۲ ریپو در JFA_3 (دقیقه نامحدود GitHub Actions + حریم خصوصی کامل داده‌ها)

این نسخه دقیقاً برای معماری ۲ ریپو طراحی شده است:

1. **پوشه `public_repo/` ← ریپوی عمومی (`iliagoodarzi1385/job-finder-agent` — Public):**
   - فقط کد خام پایتون و ورک‌فلو است (هیچ پروفایل، پرامپت، دیتابیس، سشن یا حتی لینک هدف دیوار در آن نیست).
   - فایل `.gitignore` کل پوشه `data/` و فایل‌های نشست را مسدود کرده تا محال باشد اطلاعات شخصی پوش شود.
   - به دلیل Public بودن، سهمیه GitHub Actions آن **کاملاً نامحدود** است و تمام لاگ‌های عمومی آن سانسور (فقط آمار عددی) هستند.

2. **پوشه `private_data/` ← ریپوی خصوصی (`iliagoodarzi1385/job-finder-data` — Private):**
   - شامل `profile.md`، `system_prompt.md`، `learned_rules.md`، `targets.json` (لینک‌های دیوار) و `jobs.db` است.
   - در هر اجرای ۲ ساعته، ریپوی عمومی با کلید محدود `DATA_REPO_TOKEN` این ریپو را موقتاً در پوشه `data/` کلون می‌کند و تغییرات جدید را فقط به همین ریپوی خصوصی `git push` می‌کند.

3. **پوشه `local_secrets/` (فقط محلی روی کامپیوتر خودت — هرگز به گیتهاب پوش نکن):**
   - شامل فایل‌های `storage_state.json` و `session_b64.txt` (نشست لاگین دیوار).

## تنظیمات متصل‌شده در گیتهاب و cron-job.org
- `cron-job.org` سر ساعت‌های زوج `00:00، 02:00 ... 22:00` وقت ایران، ورک‌فلو `agent.yml` روی `iliagoodarzi1385/job-finder-agent` را صدا می‌زند.
- متغیرهای `EXTERNAL_CRON_ENABLED = true` و `DATA_REPO = iliagoodarzi1385/job-finder-data` در ریپوی `job-finder-agent` تنظیم شده‌اند.
- Secretهای `DATA_REPO_TOKEN`، `GEMINI_API_KEY`، `TELEGRAM_BOT_TOKEN`، `TELEGRAM_CHANNEL_ID`، `TELEGRAM_GROUP_ID`، `JOB_SITE_STORAGE_B64` و **`IRAN_PROXY`** (حاوی لینک `vless://...` یا پروکسی HTTP/SOCKS5 ایران) در ریپوی `job-finder-agent` قرار دارند.
- فقط ترافیک اسکرپ دیوار از `IRAN_PROXY` (از طریق Xray-core داخلی) عبور می‌کند و ترافیک تلگرام و جمنای مستقیم از سرور گیتهاب ارسال می‌شود.
