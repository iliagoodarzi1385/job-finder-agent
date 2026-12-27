import time

from config import (
    EMBEDDING_FEEDBACK_JOB_CHAR_LIMIT,
    EMBEDDING_JOB_CHAR_LIMIT,
    LABEL_UNSUITABLE_JOB,
    PRIVACY_LOGS,
    SEND_THRESHOLD,
    TOP_JOB_THRESHOLD,
    classify_job_tier,
)
from evaluator import _estimate_tokens, embed_texts, plan_job_chunks, run_unified_cycle
from memory import (
    PROFILE_PATH,
    SYSTEM_PROMPT_PATH,
    apply_rule_operations,
    find_all_anchor_examples_ranked,
    find_similar_reposts,
    get_active_learned_rules,
    get_entity_reputations,
    get_job_by_id_or_msg,
    get_scan_since_timestamp,
    get_seen_job_ids,
    get_today_api_usage,
    get_vector_counts,
    init_db,
    log_feedback,
    read_text_file,
    save_evaluated_job,
    save_feedback_embedding,
    set_last_scan_started_timestamp,
    upsert_entity_reputation,
)
from scraper import scrape_new_divar_jobs
from telegram_io import (
    fetch_new_feedbacks,
    reply_in_group,
    send_alert,
    send_good_jobs_digest,
    send_job_post,
    send_tier_divider,
)


def _log(public_msg: str, verbose_msg: str | None = None):
    if PRIVACY_LOGS or not verbose_msg:
        print(public_msg, flush=True)
    else:
        print(verbose_msg, flush=True)


def _collect_and_embed_feedbacks() -> list[dict]:
    """خواندن تمام فیدبک‌های جدید از تلگرام، ثبت در SQLite و ساخت امبدینگ معنایی با gemini-embedding-2."""
    raw_feedbacks = fetch_new_feedbacks()
    if not raw_feedbacks:
        _log("[INFO] New Telegram feedbacks: 0")
        return []

    _log(f"[INFO] New Telegram feedbacks: {len(raw_feedbacks)}")
    enriched: list[dict] = []
    texts_to_embed: list[str] = []

    for fb in raw_feedbacks:
        job = get_job_by_id_or_msg(job_id=fb["job_id"], msg_id=fb["channel_msg_id"])
        fb_db_id = log_feedback(job["id"] if job else None, fb["feedback_text"])

        item = {
            "fb_db_id": fb_db_id,
            "group_msg_id": fb["group_msg_id"],
            "feedback_text": fb["feedback_text"],
            "related_job": job,
        }
        enriched.append(item)

        job_context = (
            f"{job['title']} — {job['raw_text'][:EMBEDDING_FEEDBACK_JOB_CHAR_LIMIT]}"
            if job
            else "فیدبک عمومی"
        )
        texts_to_embed.append(f"شغل: {job_context}\nفیدبک کاربر: {fb['feedback_text']}")

    vectors = embed_texts(texts_to_embed)
    for item, vec in zip(enriched, vectors):
        save_feedback_embedding(item["fb_db_id"], vec)

    return enriched


def _apply_reflection_outputs(reflection, used_model_label: str, is_fallback: bool):
    if not reflection:
        return

    rules_changed = apply_rule_operations(reflection.rule_operations)
    if rules_changed:
        _log(f"[INFO] Learned rules updated (changes={rules_changed})")

    for ent in reflection.entity_updates:
        upsert_entity_reputation(ent.entity_name, ent.risk_level, ent.notes)

    for ack in reflection.feedback_acks:
        suffix = f" ({used_model_label})" if is_fallback else ""
        reply_in_group(ack.group_msg_id, f"{ack.ack_message}{suffix}")
        _log("[INFO] Feedback ack sent to private Telegram group.", f"پاسخ تایید یادگیری ارسال شد: {ack.ack_message}")


def main():
    init_db()
    _log(f"[INFO] Daily API usage (PT): {get_today_api_usage()}")

    # گام ۱: جمع‌آوری و امبدینگ فیدبک‌های جدید (بدون مصرف درخواست اضافه از هلیوم)
    pending_feedbacks = _collect_and_embed_feedbacks()

    # گام ۲: اسکرپ ۱۰۰٪ آگهی‌های جدید از زمان شروع اجرای قبلی (یا ۲ ساعت قبل در اجرای اول)
    scan_started_ts = time.time()
    since_ts = get_scan_since_timestamp(scan_started_ts)
    seen_ids = get_seen_job_ids()
    _log(f"[INFO] Seen jobs in DB: {len(seen_ids)} | Window minutes: {round((scan_started_ts - since_ts) / 60, 1)}")

    new_jobs, scrape_error, scrape_stats = scrape_new_divar_jobs(seen_ids=seen_ids, since_utc_ts=since_ts)
    _log(f"[INFO] Scraper stats: {scrape_stats}")

    if scrape_error:
        _log("[WARN] Scraper returned an error (details sent to private Telegram).")
        send_alert(scrape_error, photo_path="debug_blocked.png")
        new_jobs = []
    else:
        if scrape_stats.get("failed_details", 0) > 0:
            send_alert(
                f"در این نوبت دریافت متن کامل {scrape_stats['failed_details']} آگهی پس از چند تلاش ناموفق بود "
                "و برای جلوگیری از ارزیابی ناقص، این موارد در نوبت بعدی دوباره بررسی می‌شوند."
            )

    if not new_jobs and not pending_feedbacks:
        if not scrape_error:
            set_last_scan_started_timestamp(scan_started_ts)
        _log("[INFO] No new feedbacks and no new jobs; exiting with 0 Gemini requests.")
        return

    # گام ۳: امبدینگ هوشمند پیش از جمنای (فقط وقتی حافظه برداری قبلی غیرخالی است؛ روی دیتابیس خالی ۰ ثانیه وقت می‌گیرد)
    job_vec_count, fb_vec_count = get_vector_counts()
    job_vectors: list[list[float]] = []
    if new_jobs:
        if job_vec_count > 0 or fb_vec_count > 0:
            job_texts = [f"{j['title']}\n{j['raw_text'][:EMBEDDING_JOB_CHAR_LIMIT]}" for j in new_jobs]
            job_vectors = embed_texts(job_texts, max_wall_seconds=95.0)
        else:
            _log("[INFO] Vector store empty; skipping pre-Gemini bulk embedding (relevant jobs will be embedded post-eval).")

        for idx, job in enumerate(new_jobs):
            vec = job_vectors[idx] if idx < len(job_vectors) else None
            job["_embedding"] = vec
            job["repost_history"] = find_similar_reposts(
                title=job["title"],
                raw_text=job["raw_text"],
                embedding=vec,
                exclude_job_id=job["id"],
            )

    # بازیابی همه فیدبک‌های مرجع بدون سقف عددی (مرتب‌شده بر اساس بیشترین شباهت معنایی)
    all_anchors = find_all_anchor_examples_ranked(job_embeddings=job_vectors)

    # گام ۴: برنامه‌ریزی دسته‌ها فقط بر اساس سقف فیزیکی TPM گوگل (بدون BATCH_SIZE=25 ثابت!)
    base_tokens = _estimate_tokens(
        read_text_file(SYSTEM_PROMPT_PATH, "")
        + read_text_file(PROFILE_PATH, "")
        + str(get_active_learned_rules())
    )
    chunks = plan_job_chunks(new_jobs, base_context_tokens=base_tokens)
    _log(f"[INFO] Planned unified Gemini requests for this run: {len(chunks)}")

    sendable_records: list[dict] = []
    rejected_count = 0
    chunks_succeeded = 0
    tpm_window_start = time.perf_counter()
    tpm_window_tokens = 0

    for chunk_idx, chunk in enumerate(chunks):
        est_chunk_tokens = base_tokens + sum(_estimate_tokens(j["title"] + j["raw_text"]) for j in chunk)
        # مدیریت هوشمند پنجره ۶۰ ثانیه‌ای 250K TPM: فقط وقتی جمع توکن دقیقه از ۲۲۰K بگذرد صبر می‌کند
        if chunk_idx > 0 and tpm_window_tokens + est_chunk_tokens > 220000:
            elapsed_w = time.perf_counter() - tpm_window_start
            if elapsed_w < 62.0:
                pause_s = round(62.5 - elapsed_w, 1)
                _log(f"[INFO] Gemini TPM pacing pause ({pause_s}s) before chunk {chunk_idx + 1}/{len(chunks)}...")
                time.sleep(pause_s)
            tpm_window_start = time.perf_counter()
            tpm_window_tokens = 0
        tpm_window_tokens += est_chunk_tokens

        chunk_feedbacks = pending_feedbacks if chunk_idx == 0 else []
        chunk_map = {j["id"]: j for j in chunk}
        # خواندن تازه اعتبار شرکت‌ها در ابتدای هر دسته (اگر بیش از ۱ دسته بود تغییرات دسته ۱ اعمال می‌شود)
        entity_reps = get_entity_reputations()

        try:
            cycle_result, used_model_label, is_fallback = run_unified_cycle(
                new_feedbacks=chunk_feedbacks,
                jobs=chunk,
                entity_reputations=entity_reps,
                anchor_examples=all_anchors,
            )
            chunks_succeeded += 1
        except Exception as e:
            _log(f"[ERROR] Unified cycle failed on chunk {chunk_idx + 1}: {type(e).__name__}")
            send_alert(f"خطا در تحلیل یکپارچه (تمام مدل‌های زنجیره جایگزین ناموفق بودند): {e}")
            continue

        if is_fallback and chunk_idx == 0:
            send_alert(
                f"سهمیه یا دسترسی Gemini Helium در این نوبت پر/محدود بود؛ "
                f"تحلیل این نوبت به‌صورت خودکار با «{used_model_label}» انجام شد."
            )

        if chunk_feedbacks:
            _apply_reflection_outputs(cycle_result.reflection, used_model_label, is_fallback)

        returned_ids: set[str] = set()
        for ev in cycle_result.evaluations:
            job = chunk_map.get(ev.job_id)
            if not job or ev.job_id in returned_ids:
                continue
            returned_ids.add(ev.job_id)

            if ev.fit_probability >= SEND_THRESHOLD:
                sendable_records.append(
                    {
                        "job": job,
                        "ev": ev,
                        "used_model_label": used_model_label,
                        "is_fallback": is_fallback,
                        "tier_label": classify_job_tier(ev.fit_probability),
                    }
                )
            else:
                rejected_count += 1
                save_evaluated_job(
                    job=job,
                    fit_probability=ev.fit_probability,
                    suspicion_level=ev.suspicion_level,
                    sent_to_telegram=False,
                    telegram_message_id=None,
                    decision_summary=ev.tradeoff_analysis,
                    embedding=job.get("_embedding"),
                    tier_label=LABEL_UNSUITABLE_JOB,
                )

        # ثبت آگهی‌هایی که متن کاملشان توسط مدل خوانده شد ولی به‌خاطر امتیاز قطعی زیر 0.12 در خروجی فشرده نیامدند
        for job in chunk:
            if job["id"] in returned_ids:
                continue
            rejected_count += 1
            save_evaluated_job(
                job=job,
                fit_probability=0.05,
                suspicion_level="none",
                sent_to_telegram=False,
                telegram_message_id=None,
                decision_summary="بررسی کامل شد — زیر آستانه تناسب",
                embedding=job.get("_embedding"),
                tier_label=LABEL_UNSUITABLE_JOB,
            )

    # امبدینگ سریع آگهی‌های برگزیده/مرزی که هنوز بردار ندارند (معمولاً زیر ۱۰۰ مورد = ۱ درخواست ۱ ثانیه‌ای)
    need_emb_recs = [r for r in sendable_records if not r["job"].get("_embedding")]
    if need_emb_recs:
        post_texts = [f"{r['job']['title']}\n{r['job']['raw_text'][:EMBEDDING_JOB_CHAR_LIMIT]}" for r in need_emb_recs]
        post_vecs = embed_texts(post_texts, max_wall_seconds=45.0)
        for rec, vec in zip(need_emb_recs, post_vecs):
            rec["job"]["_embedding"] = vec

    # فقط وقتی تمام بسته‌ها سالم تحلیل شدند، زمان شروع این نوبت را جلو می‌بریم تا هیچ آگهی‌ای در اختلال ۵۰۳ گوگل جا نماند
    if not scrape_error and chunks_succeeded == len(chunks):
        set_last_scan_started_timestamp(scan_started_ts)

    # تغییر ۲ کد: مرتب‌سازی سراسری تمام آگهی‌های ارسالی نوبت بر اساس امتیاز (نزولی: بالاترین امتیاز اول)
    sendable_records.sort(key=lambda it: it["ev"].fit_probability, reverse=True)

    top_records = [it for it in sendable_records if it["ev"].fit_probability >= TOP_JOB_THRESHOLD]
    good_records = [it for it in sendable_records if it["ev"].fit_probability < TOP_JOB_THRESHOLD]
    _log(
        f"[INFO] Telegram phase start | to_send={len(sendable_records)} "
        f"(top={len(top_records)}, good={len(good_records)})"
    )

    total_sent = 0
    divider_sent = False

    for rec in sendable_records:
        job = rec["job"]
        ev = rec["ev"]

        # تغییر ۳ کد: ارسال جداکننده دقیق میان پایان «🔵 آگهی برتر» و شروع «🟢 آگهی خوب»
        if top_records and good_records and not divider_sent and ev.fit_probability < TOP_JOB_THRESHOLD:
            send_tier_divider(top_count=len(top_records), good_count=len(good_records))
            divider_sent = True

        msg_id = send_job_post(
            job,
            ev,
            used_model_label=rec["used_model_label"],
            is_fallback=rec["is_fallback"],
        )
        if msg_id is not None:
            total_sent += 1

        save_evaluated_job(
            job=job,
            fit_probability=ev.fit_probability,
            suspicion_level=ev.suspicion_level,
            sent_to_telegram=msg_id is not None,
            telegram_message_id=msg_id,
            decision_summary=ev.tradeoff_analysis,
            embedding=job.get("_embedding"),
            tier_label=rec["tier_label"],
        )

    # تغییر ۱ کد: ارسال فهرست تجمیعی و مرتب‌شده لینک تمام آگهی‌های خوب/برتر در انتهای نوبت
    if sendable_records:
        send_good_jobs_digest(sendable_records)

    _log(
        f"[INFO] Run complete | evaluated={len(new_jobs)} | "
        f"top={len(top_records)} | good={len(good_records)} | "
        f"unsuitable={rejected_count} | sent_to_telegram={total_sent}"
    )


if __name__ == "__main__":
    main()
