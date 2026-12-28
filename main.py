import time

from config import (
    EMBEDDING_FEEDBACK_JOB_CHAR_LIMIT,
    EMBEDDING_JOB_CHAR_LIMIT,
    LABEL_UNSUITABLE_JOB,
    MAX_DETAILS_PER_RUN,
    MAX_EVAL_JOBS_PER_RUN,
    MAX_SCRAPE_WALL_SECONDS,
    PRIVACY_LOGS,
    SEND_THRESHOLD,
    SOFT_RUN_DEADLINE_SECONDS,
    TOP_JOB_THRESHOLD,
    classify_job_tier,
)
from evaluator import _estimate_tokens, embed_texts, plan_job_chunks, run_unified_cycle
from memory import (
    PROFILE_PATH,
    SYSTEM_PROMPT_PATH,
    apply_rule_operations,
    delete_pending_jobs,
    enqueue_pending_jobs,
    find_all_anchor_examples_ranked,
    find_similar_reposts,
    get_active_learned_rules,
    get_entity_reputations,
    get_job_by_id_or_msg,
    get_pending_job_ids,
    get_pending_queue_counts,
    get_ready_pending_jobs,
    get_scan_since_timestamp,
    get_seen_job_ids,
    get_today_api_usage,
    get_unfetched_pending_jobs,
    get_vector_counts,
    init_db,
    log_feedback,
    read_text_file,
    save_evaluated_job,
    save_feedback_embedding,
    save_pending_job_details,
    set_last_scan_started_timestamp,
    upsert_entity_reputation,
)
from scraper import scrape_and_queue_divar_jobs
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

    vectors = embed_texts(texts_to_embed, max_wall_seconds=35.0)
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
    run_start_ts = time.perf_counter()
    init_db()
    _log(f"[INFO] Daily API usage (PT): {get_today_api_usage()}")

    # گام ۱: جمع‌آوری و امبدینگ فیدبک‌های جدید (بدون مصرف درخواست اضافه از هلیوم)
    pending_feedbacks = _collect_and_embed_feedbacks()

    # گام ۲: کشف ۱۰۰٪ آگهی‌های پنجره زمانی و قفل فوری آن‌ها در صف پایدار pending_jobs + دریافت متن کامل تا سقف ایمن نوبت
    scan_started_ts = time.time()
    since_ts = get_scan_since_timestamp(scan_started_ts)
    seen_ids = get_seen_job_ids()
    pending_ids = get_pending_job_ids()
    known_ids = seen_ids | pending_ids
    pre_unfetched, pre_ready = get_pending_queue_counts()
    _log(
        f"[INFO] Seen jobs in DB: {len(seen_ids)} | Pending queue before scrape: "
        f"(unfetched={pre_unfetched}, ready={pre_ready}) | Window minutes: {round((scan_started_ts - since_ts) / 60, 1)}"
    )

    def _on_tokens_discovered(discovered: list[dict]):
        added = enqueue_pending_jobs(discovered)
        # چون تمام توکن‌های بازه زمانی با موفقیت کشف و در صف پایدار قفل شدند، مرز زمان جلو می‌رود تا هرگز گلوله‌برفی نشود
        set_last_scan_started_timestamp(scan_started_ts)
        _log(f"[INFO] Locked {added} newly discovered tokens into persistent pending_jobs queue.")

    def _on_details_batch(ok_batch: list[dict], deleted_404_ids: list[str]):
        if ok_batch:
            save_pending_job_details(ok_batch)
        if deleted_404_ids:
            delete_pending_jobs(deleted_404_ids)

    scrape_error, scrape_stats = scrape_and_queue_divar_jobs(
        known_ids=known_ids,
        since_utc_ts=since_ts,
        on_tokens_discovered=_on_tokens_discovered,
        get_unfetched_batch=get_unfetched_pending_jobs,
        on_details_batch=_on_details_batch,
        max_details_per_run=MAX_DETAILS_PER_RUN,
        max_wall_seconds=MAX_SCRAPE_WALL_SECONDS,
    )
    _log(f"[INFO] Scraper stats: {scrape_stats}")

    if scrape_error:
        _log("[WARN] Scraper returned an error (details sent to private Telegram).")
        send_alert(scrape_error, photo_path="debug_blocked.png")

    # برداشتن آگهی‌های دارای متن ۱۰۰٪ کامل از صف پایدار (شامل هم جدیدهای این نوبت و هم باقی‌مانده نوبت قبل در صورت اختلال)
    ready_jobs = get_ready_pending_jobs(limit=MAX_EVAL_JOBS_PER_RUN)
    mid_unfetched, mid_ready = get_pending_queue_counts()
    _log(f"[INFO] Ready full-text jobs to evaluate this run: {len(ready_jobs)} (queue total: unfetched={mid_unfetched}, ready={mid_ready})")

    if not ready_jobs and not pending_feedbacks:
        _log("[INFO] No new feedbacks and no ready jobs; exiting with 0 Gemini requests.")
        return

    # گام ۳: امبدینگ هوشمند و سبک پیش از جمنای (فقط وقتی حافظه برداری غیرخالی است و بدون هدر دادن دقیقه روی 429)
    job_vec_count, fb_vec_count = get_vector_counts()
    job_vectors: list[list[float]] = []
    if ready_jobs:
        if fb_vec_count > 0 or (job_vec_count > 0 and len(ready_jobs) <= 250):
            job_texts = [f"{j['title']}\n{j['raw_text'][:EMBEDDING_JOB_CHAR_LIMIT]}" for j in ready_jobs]
            job_vectors = embed_texts(job_texts, max_wall_seconds=35.0)
        else:
            _log("[INFO] Using instant lexical repost check pre-Gemini (qualifying jobs will be embedded post-eval).")

        for idx, job in enumerate(ready_jobs):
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

    # گام ۴: برنامه‌ریزی دسته‌ها بر اساس سقف ایمن توکن (بدون BATCH_SIZE=25 ثابت)
    base_tokens = _estimate_tokens(
        read_text_file(SYSTEM_PROMPT_PATH, "")
        + read_text_file(PROFILE_PATH, "")
        + str(get_active_learned_rules())
    )
    chunks = plan_job_chunks(ready_jobs, base_context_tokens=base_tokens)
    _log(f"[INFO] Planned unified Gemini requests for this run: {len(chunks)}")

    sendable_records: list[dict] = []
    rejected_count = 0
    evaluated_total = 0
    chunks_succeeded = 0
    tpm_window_start = time.perf_counter()
    tpm_window_tokens = 0

    for chunk_idx, chunk in enumerate(chunks):
        elapsed_run = time.perf_counter() - run_start_ts
        if chunk_idx > 0 and elapsed_run >= SOFT_RUN_DEADLINE_SECONDS:
            _log(
                f"[WARN] Soft run deadline ({SOFT_RUN_DEADLINE_SECONDS}s) reached before chunk {chunk_idx + 1}/{len(chunks)}; "
                "stopping cleanly to deliver Telegram results and commit queue."
            )
            break

        est_chunk_tokens = base_tokens + sum(_estimate_tokens(j["title"] + j["raw_text"]) for j in chunk)
        # مدیریت هوشمند پنجره ۶۰ ثانیه‌ای 250K TPM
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
            send_alert(f"خطا در تحلیل یکپارچه بسته {chunk_idx + 1} (آگهی‌های این بسته در صف انتظار محفوظ ماندند و نوبت بعد دوباره تحلیل می‌شوند): {e}")
            continue

        if is_fallback and chunk_idx == 0:
            send_alert(
                f"سهمیه یا دسترسی Gemini Helium در این نوبت پر/محدود بود؛ "
                f"تحلیل این نوبت به‌صورت خودکار با «{used_model_label}» انجام شد."
            )

        if chunk_feedbacks:
            _apply_reflection_outputs(cycle_result.reflection, used_model_label, is_fallback)

        returned_ids: set[str] = set()
        rejected_ids_to_clear: list[str] = []
        for ev in cycle_result.evaluations:
            job = chunk_map.get(ev.job_id)
            if not job or ev.job_id in returned_ids:
                continue
            returned_ids.add(ev.job_id)
            evaluated_total += 1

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
                rejected_ids_to_clear.append(job["id"])

        # ثبت آگهی‌هایی که متن کاملشان توسط مدل خوانده شد ولی به‌خاطر امتیاز قطعی زیر 0.12 در خروجی فشرده نیامدند
        for job in chunk:
            if job["id"] in returned_ids:
                continue
            evaluated_total += 1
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
            rejected_ids_to_clear.append(job["id"])

        if rejected_ids_to_clear:
            delete_pending_jobs(rejected_ids_to_clear)

    # امبدینگ سریع آگهی‌های برگزیده که هنوز بردار ندارند (۱ درخواست ۱ ثانیه‌ای)
    need_emb_recs = [r for r in sendable_records if not r["job"].get("_embedding")]
    if need_emb_recs:
        post_texts = [f"{r['job']['title']}\n{r['job']['raw_text'][:EMBEDDING_JOB_CHAR_LIMIT]}" for r in need_emb_recs]
        post_vecs = embed_texts(post_texts, max_wall_seconds=35.0)
        for rec, vec in zip(need_emb_recs, post_vecs):
            rec["job"]["_embedding"] = vec

    # مرتب‌سازی سراسری تمام آگهی‌های ارسالی نوبت بر اساس امتیاز (نزولی: بالاترین امتیاز اول)
    sendable_records.sort(key=lambda it: it["ev"].fit_probability, reverse=True)

    top_records = [it for it in sendable_records if it["ev"].fit_probability >= TOP_JOB_THRESHOLD]
    good_records = [it for it in sendable_records if it["ev"].fit_probability < TOP_JOB_THRESHOLD]
    _log(
        f"[INFO] Telegram phase start | to_send={len(sendable_records)} "
        f"(top={len(top_records)}, good={len(good_records)})"
    )

    total_sent = 0
    divider_sent = False
    sent_ids_to_clear: list[str] = []

    for rec in sendable_records:
        job = rec["job"]
        ev = rec["ev"]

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
        sent_ids_to_clear.append(job["id"])

    if sent_ids_to_clear:
        delete_pending_jobs(sent_ids_to_clear)

    if sendable_records:
        send_good_jobs_digest(sendable_records)

    rem_unfetched, rem_ready = get_pending_queue_counts()
    _log(
        f"[INFO] Run complete in {time.perf_counter()-run_start_ts:.1f}s | chunks_ok={chunks_succeeded}/{len(chunks)} | "
        f"evaluated={evaluated_total} | top={len(top_records)} | good={len(good_records)} | "
        f"unsuitable={rejected_count} | sent_to_telegram={total_sent} | "
        f"queue_remaining=(unfetched={rem_unfetched}, ready={rem_ready})"
    )


if __name__ == "__main__":
    main()
