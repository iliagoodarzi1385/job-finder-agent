import json
import os
import re
import time
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_SAFE_TOKENS_PER_CHUNK,
    MODEL_FALLBACK_CHAIN,
    PRIMARY_MODEL,
    PRIVACY_LOGS,
    RETRY_WAIT_SECONDS,
    SAFE_INPUT_TOKEN_BUDGET,
    SEND_THRESHOLD,
    THINKING_LEVEL,
)
from memory import (
    LEARNED_RULES_PATH,
    PROFILE_PATH,
    SYSTEM_PROMPT_PATH,
    get_active_learned_rules,
    read_text_file,
    record_api_usage,
)


def _log(public_msg: str, verbose_msg: str | None = None):
    if PRIVACY_LOGS or not verbose_msg:
        print(public_msg)
    else:
        print(verbose_msg)


def _estimate_tokens(text: str) -> int:
    """تخمین محافظه‌کارانه تعداد توکن برای متن فارسی/انگلیسی (برای مدیریت امن TPM گوگل)."""
    if not text:
        return 0
    # متن فارسی معمولاً حدود 0.55 تا 0.75 توکن به ازای هر کاراکتر مصرف می‌کند
    return max(1, int(len(text) * 0.75))


def _get_client(api_version: str | None = None) -> genai.Client:
    api_key = os.environ["GEMINI_API_KEY"]
    if api_version:
        return genai.Client(api_key=api_key, http_options={"api_version": api_version})
    return genai.Client(api_key=api_key)


# --- اسکیماهای خروجی ساختاریافته (یک درخواست یکپارچه برای کل نوبت) ---

class RuleOperation(BaseModel):
    action: Literal["add", "update", "archive"] = Field(
        description="نوع عملیات روی حافظه قوانین: add برای قانون جدید، update برای اصلاح/تقویت قانون موجود، archive برای منسوخ کردن"
    )
    rule_id: str = Field(
        description="شناسه کوتاه انگلیسی بدون فاصله مثل unpaid_internship_warning"
    )
    category: Literal[
        "hard_preference",
        "tradeoff",
        "red_flag",
        "company_pattern",
        "soft_preference",
    ]
    rule_text: str = Field(
        description="متن دقیق، شفاف و قابل اجرا از قانون یا ترجیح یادگرفته‌شده به فارسی"
    )
    confidence: Literal["low", "medium", "high"]
    replaces_rule_ids: list[str] = Field(
        default_factory=list,
        description="در صورت ادغام قوانین کاملاً تکراری یا متناقض، لیست rule_id های قدیمی برای آرشیو شدن",
    )


class EntityUpdate(BaseModel):
    entity_name: str = Field(description="نام شرکت یا کارفرما در صورت ذکر شدن در آگهی یا فیدبک")
    risk_level: Literal["positive", "neutral", "warning", "avoid"]
    notes: str = Field(description="خلاصه تجربه واقعی کاربر با این شرکت")


class FeedbackAck(BaseModel):
    group_msg_id: int = Field(description="همان group_msg_id موجود در لیست فیدبک ورودی")
    ack_message: str = Field(
        description="پیام کوتاه یک‌خطی به فارسی برای تایید زیر کامنت کاربر که دقیقاً چه درسی یاد گرفته شد"
    )


class ReflectionBatchResult(BaseModel):
    rule_operations: list[RuleOperation] = Field(default_factory=list)
    entity_updates: list[EntityUpdate] = Field(default_factory=list)
    feedback_acks: list[FeedbackAck] = Field(default_factory=list)


class JobEvaluation(BaseModel):
    job_id: str
    tradeoff_analysis: str = Field(
        description=(
            "اگر fit_probability بالای آستانه ارسال است: تحلیل شفاف بده‌بستان پارامترها؛ "
            "اگر واضحاً زیر آستانه ارسال است: یک عبارت خیلی کوتاه ۵ تا ۱۰ کلمه‌ای برای صرفه‌جویی در توکن خروجی"
        )
    )
    contextual_weight_shift: str = Field(
        default="",
        description="برای آگهی‌های بالای آستانه ارسال: توضیح تغییر وزن معیارها؛ برای موارد زیر آستانه رشته خالی بگذار",
    )
    fit_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="احتمال واقعی بین 0 تا 1 که این آگهی یک فرصت ارزشمند برای کاربر باشد (شامل عدم قطعیت اطلاعات ناقص)",
    )
    suspicion_level: Literal["none", "low", "medium", "high"] = Field(
        description="سطح احتمال فیک، صوری یا گمراه‌کننده بودن آگهی (بدون حذف کردن آگهی)"
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="لیست دقیق دلایل مشکوک بودن در صورت وجود (برای موارد زیر آستانه می‌تواند خالی باشد)",
    )
    telegram_summary: str = Field(
        default="",
        description="فقط برای آگهی‌های بالای آستانه ارسال: خلاصه فارسی در ۲ تا ۳ خط؛ برای موارد زیر آستانه رشته خالی بگذار",
    )


class UnifiedCycleResult(BaseModel):
    reflection: ReflectionBatchResult = Field(default_factory=ReflectionBatchResult)
    evaluations: list[JobEvaluation] = Field(default_factory=list)


# --- امبدینگ دسته‌ای هوشمند با Gemini Embedding 2 (مدیریت خودکار زیر سقف 30K TPM) ---

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    تبدیل متن‌ها به بردارهای امبدینگ جداگانه با gemini-embedding-2.
    اگر تعداد آگهی‌ها زیاد باشد، خودکار به تکه‌های زیر 14K توکن تقسیم می‌کند تا به سقف 30K TPM نخورد.
    """
    if not texts:
        return []

    cleaned = [(t or "").strip()[:3000] or "empty" for t in texts]

    # تقسیم هوشمند بر اساس تخمین توکن زیر سقف 30K TPM
    chunks: list[list[str]] = []
    current_chunk: list[str] = []
    current_tokens = 0
    for txt in cleaned:
        est = _estimate_tokens(txt)
        if current_chunk and (current_tokens + est > EMBEDDING_SAFE_TOKENS_PER_CHUNK or len(current_chunk) >= 50):
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0
        current_chunk.append(txt)
        current_tokens += est
    if current_chunk:
        chunks.append(current_chunk)

    all_vectors: list[list[float]] = []
    client = _get_client()

    for idx, chunk in enumerate(chunks):
        chunk_ok = False
        for attempt in range(3):
            try:
                contents = [
                    types.Content(parts=[types.Part.from_text(text=txt)])
                    for txt in chunk
                ]
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=contents,
                    config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
                )
                record_api_usage(EMBEDDING_MODEL)
                vecs = [list(emb.values) for emb in (result.embeddings or [])]
                if len(vecs) == len(chunk):
                    all_vectors.extend(vecs)
                    chunk_ok = True
                    break
            except Exception as e:
                msg = str(e).upper()
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    wait_s = 32 if attempt == 0 else 62
                    _log(f"[INFO] Embedding TPM pause ({wait_s}s) on chunk {idx + 1}/{len(chunks)}")
                    time.sleep(wait_s)
                    continue
                _log(f"[WARN] Embedding chunk {idx + 1} failed ({type(e).__name__})", f"خطای امبدینگ: {e}")
                break

        if not chunk_ok:
            return []

        # اگر بیش از ۲ تکه بود، مکث کوتاه برای جلوگیری از رد شدن از 30K TPM در یک دقیقه
        if idx + 1 < len(chunks) and (idx + 1) % 2 == 0:
            time.sleep(32)

    return all_vectors


# --- استخراج امن متن و JSON از پاسخ Interactions API ---

def _extract_interaction_text(interaction) -> str:
    text = getattr(interaction, "output_text", None)
    if text and text.strip():
        return text.strip()

    chunks: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for part in getattr(step, "content", None) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    chunks.append(part_text)
    return "".join(chunks).strip()


def _extract_json_string(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty model response.")

    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]

    return cleaned


def _is_quota_or_transient_error(exc: Exception) -> tuple[bool, bool]:
    msg = str(exc).upper()
    is_daily_or_quota = any(
        k in msg
        for k in ["429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE_LIMIT", "RATE LIMIT", "EXCEEDED"]
    )
    is_transient = any(
        k in msg
        for k in ["503", "500", "502", "504", "UNAVAILABLE", "OVERLOADED", "DEADLINE_EXCEEDED", "TIMEOUT"]
    )
    is_not_found_or_denied = any(k in msg for k in ["404", "NOT_FOUND", "403", "PERMISSION_DENIED"])

    should_retry_once = is_transient and not is_daily_or_quota
    can_fallback = is_daily_or_quota or is_transient or is_not_found_or_denied
    return can_fallback, should_retry_once


def _call_tier(tier: dict, system_instruction: str, payload_json: str) -> UnifiedCycleResult:
    schema_dict = UnifiedCycleResult.model_json_schema()

    if tier["type"] == "model":
        client = _get_client()
        interaction = client.interactions.create(
            model=tier["name"],
            system_instruction=system_instruction,
            input=payload_json,
            generation_config={"thinking_level": THINKING_LEVEL},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": schema_dict,
            },
            store=False,
        )
        raw_text = _extract_interaction_text(interaction)
        return UnifiedCycleResult.model_validate_json(_extract_json_string(raw_text))

    if tier["type"] == "agent":
        client = _get_client(api_version="v1beta")
        agent_instruction = (
            f"{system_instruction}\n\n"
            "--- الزام خروجی دقیق برای ایجنت ---\n"
            "بدون اجرای ابزار اضافه و بدون توضیح خارج از JSON، دقیقاً یک آبجکت JSON معتبر مطابق اسکیمای زیر برگردان:\n"
            f"{json.dumps(schema_dict, ensure_ascii=False)}"
        )
        interaction = client.interactions.create(
            agent=tier["name"],
            agent_config={
                "type": "antigravity",
                "model": tier.get("agent_model", PRIMARY_MODEL),
            },
            environment="remote",
            system_instruction=agent_instruction,
            input=payload_json,
        )
        raw_text = _extract_interaction_text(interaction)
        return UnifiedCycleResult.model_validate_json(_extract_json_string(raw_text))

    raise ValueError(f"Unknown tier type: {tier}")


def _fit_anchors_to_budget(anchors: list[dict], max_tokens: int) -> list[dict]:
    """
    حذف محدودیت ۹: تا وقتی کل فیدبک‌ها داخل سقف فیزیکی TPM جا می‌شوند ۱۰۰٪ فیدبک‌ها فرستاده می‌شوند؛
    فقط اگر ماه‌ها بعد تعداد فیدبک‌ها به سقف فیزیکی 250K TPM گوگل نزدیک شد، کم‌مرتبط‌ترین‌ها را برش می‌دهد.
    """
    selected: list[dict] = []
    used = 0
    for item in anchors:
        est = _estimate_tokens(json.dumps(item, ensure_ascii=False))
        if selected and used + est > max_tokens:
            break
        selected.append(item)
        used += est
    return selected


def plan_job_chunks(
    jobs: list[dict],
    base_context_tokens: int,
) -> list[list[dict]]:
    """
    حذف محدودیت ۱۲ (BATCH_SIZE=25 ثابت):
    تمام آگهی‌های جدید این نوبت در ۱ درخواست واحد قرار می‌گیرند، و فقط اگر حجم واقعی توکن‌های ورودی
    از مرز امن TPM گوگل (SAFE_INPUT_TOKEN_BUDGET = 180K) رد شد، به چند دسته ایمن تقسیم می‌شود.
    """
    if not jobs:
        return [[]]

    available_for_jobs = max(40000, SAFE_INPUT_TOKEN_BUDGET - base_context_tokens)
    chunks: list[list[dict]] = []
    current: list[dict] = []
    used = 0

    for j in jobs:
        j_payload = {
            "job_id": j["id"],
            "title": j["title"],
            "repost_history": j.get("repost_history", {}),
            "text": j["raw_text"],
        }
        est = _estimate_tokens(json.dumps(j_payload, ensure_ascii=False))
        if current and used + est > available_for_jobs:
            chunks.append(current)
            current = []
            used = 0
        current.append(j)
        used += est

    if current:
        chunks.append(current)
    return chunks


def run_unified_cycle(
    new_feedbacks: list[dict],
    jobs: list[dict],
    entity_reputations: list[dict],
    anchor_examples: list[dict],
) -> tuple[UnifiedCycleResult, str, bool]:
    """
    اجرای یکپارچه کل نوبت در ۱ درخواست واحد:
    - بدون سقف ۳۵ برای قوانین فعال (محدودیت ۱۰ حذف شد)
    - ارسال همه فیدبک‌های مرجع تا مرز فیزیکی TPM (محدودیت ۹ حذف شد)
    - متن ۱۰۰٪ کامل آگهی‌ها بدون فیلتر تیتری + خروجی هوشمند و فشرده برای موارد زیر آستانه ارسال
    - زنجیره جایگزین ۳ مرحله‌ای: Gemini Helium → Gemini 4 Hydrogen → Antigravity Agent (Gemini Helium)
    """
    if not new_feedbacks and not jobs:
        return UnifiedCycleResult(), PRIMARY_MODEL, False

    user_system_prompt = read_text_file(
        SYSTEM_PROMPT_PATH,
        fallback="آگهی‌های شغلی را به‌صورت دینامیک با پروفایل کاربر مقایسه کن و موارد مشکوک را بدون حذف علامت بزن.",
    )
    profile_md = read_text_file(PROFILE_PATH, fallback="پروفایل مشخصی ثبت نشده است.")
    structured_rules = get_active_learned_rules()
    legacy_rules_md = read_text_file(LEARNED_RULES_PATH, fallback="") if not structured_rules else ""

    threshold_str = f"{SEND_THRESHOLD:.2f}"
    full_system_instruction = (
        f"{user_system_prompt}\n\n"
        "--- قرارداد فنی یکپارچه (یادگیری + ارزیابی دینامیک کل آگهی‌ها در یک مرحله) ---\n"
        "گام ۱ (یادگیری ساختاریافته از فیدبک‌ها): اگر لیست new_feedbacks_to_learn_first غیرخالی است، "
        "ابتدا از تمام فیدبک‌های متنی کاربر الگوهای عمومی، تغییر ترجیحات یا نشانه‌های هشدار را استخراج کن و "
        "در reflection.rule_operations عملیات add / update / archive بده. "
        "هیچ سقف عددی اجباری برای تعداد قوانین وجود ندارد؛ فقط قوانین کاملاً تکراری یا متناقض را با replaces_rule_ids ادغام کن. "
        "اگر نام شرکت/کارفرمای مشخصی در آگهی یا فیدبک بود، reflection.entity_updates را پر کن. "
        "برای تک‌تک فیدبک‌های ورودی دقیقاً یک مورد در reflection.feedback_acks با همان group_msg_id برگردان.\n"
        "گام ۲ (ارزیابی دینامیک و کامل همه‌ی آگهی‌ها): بلافاصله قوانین تازه‌یادگرفته‌شده را همراه با user_profile، "
        "active_learned_rules، known_company_reputations و all_past_anchor_examples اعمال کن و "
        "متن کامل تک‌تک آگهی‌های موجود در new_jobs_to_compare_dynamically را بخوان و مقایسه دینامیک کن. "
        "برای تک‌تک آگهی‌ها دقیقاً یک آبجکت در evaluations با همان job_id برگردان. "
        "هیچ آگهی‌ای را به دلیل suspicion_level حذف نکن؛ فقط علامت‌گذاری کن.\n"
        f"بهینه‌سازی خروجی برای تعداد بالای آگهی: برای هر آگهی با fit_probability >= {threshold_str} "
        "(آستانه ارسال به کاربر)، فیلدهای tradeoff_analysis، contextual_weight_shift، red_flags و telegram_summary را "
        "کامل، دقیق و کاربردی بنویس؛ اما برای آگهی‌هایی که پس از خواندن متن کاملشان واضحاً زیر آستانه "
        f"({threshold_str}) هستند، tradeoff_analysis را بسیار کوتاه (۵ تا ۱۰ کلمه) بنویس و contextual_weight_shift "
        "و telegram_summary را رشته خالی بگذار تا خروجی JSON به سقف توکن نخورد."
    )

    # محاسبه بودجه امن برای فیدبک‌های مرجع (نهایتاً ۵۰٪ بودجه امن کل تا همیشه جا برای آگهی‌ها بماند)
    jobs_payload = [
        {
            "job_id": j["id"],
            "title": j["title"],
            "repost_history": j.get("repost_history", {}),
            "text": j["raw_text"],
        }
        for j in jobs
    ]
    fixed_tokens = _estimate_tokens(
        full_system_instruction
        + profile_md
        + json.dumps(structured_rules, ensure_ascii=False)
        + json.dumps(entity_reputations, ensure_ascii=False)
        + json.dumps(jobs_payload, ensure_ascii=False)
    )
    anchor_budget = max(15000, SAFE_INPUT_TOKEN_BUDGET - fixed_tokens)
    fitted_anchors = _fit_anchors_to_budget(anchor_examples, anchor_budget)

    payload = {
        "user_profile": profile_md,
        "active_learned_rules": structured_rules,
        "legacy_learned_rules_md": legacy_rules_md,
        "known_company_reputations": entity_reputations,
        "all_past_anchor_examples": fitted_anchors,
        "new_feedbacks_to_learn_first": [
            {
                "group_msg_id": fb["group_msg_id"],
                "feedback_text": fb["feedback_text"],
                "related_job": fb.get("related_job") or {"note": "فیدبک عمومی بدون لینک به آگهی خاص"},
            }
            for fb in new_feedbacks
        ],
        "new_jobs_to_compare_dynamically": jobs_payload,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    _log(
        f"[INFO] Unified request ready | jobs={len(jobs)} | feedbacks={len(new_feedbacks)} | "
        f"anchors={len(fitted_anchors)}/{len(anchor_examples)} | est_tokens~{_estimate_tokens(payload_json)}"
    )

    errors_log: list[str] = []

    for idx, tier in enumerate(MODEL_FALLBACK_CHAIN):
        is_fallback = idx > 0
        tier_label = tier["label"]
        attempts = 2

        for attempt in range(attempts):
            try:
                _log(f"[INFO] Sending unified request to {tier_label}...")
                result = _call_tier(tier, full_system_instruction, payload_json)
                usage_count = record_api_usage(tier_label)
                _log(f"[INFO] Success from {tier_label} (today PT calls: {usage_count})")
                return result, tier_label, is_fallback
            except Exception as exc:
                can_fallback, should_retry = _is_quota_or_transient_error(exc)
                _log(
                    f"[WARN] Model error on {tier_label}: {type(exc).__name__}",
                    f"خطا در {tier_label}: {exc}",
                )

                if should_retry and attempt == 0:
                    _log(f"[INFO] Retrying {tier_label} after {RETRY_WAIT_SECONDS}s...")
                    time.sleep(RETRY_WAIT_SECONDS)
                    continue

                errors_log.append(f"{tier_label}: {type(exc).__name__}")
                if idx < len(MODEL_FALLBACK_CHAIN) - 1:
                    next_label = MODEL_FALLBACK_CHAIN[idx + 1]["label"]
                    _log(f"[INFO] Failing over to: {next_label}")
                    break
                raise RuntimeError(
                    "All models in fallback chain failed: " + " | ".join(errors_log)
                ) from exc

    raise RuntimeError("MODEL_FALLBACK_CHAIN is empty.")
