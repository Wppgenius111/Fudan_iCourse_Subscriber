"""Per-lecture state machine: prefetch → ASR → OCR drain → summarize → release.

One ``LectureRunner`` instance drives one lecture from "started" to either
"summary saved" or "deliberately skipped".  The class is single-use — make a
new instance per lecture so error state can't leak across runs.

Phases (named like the original ``main.process_lecture`` for diff-friendly
log greps):

  A  short-circuit ``summary already exists`` → mark processed, return.
  B  ``PPTPipeline.submit`` with ``defer_ocr=True``: stages 1-3 (fetch,
     register, dedup) run inline; the OCR jobs are held on the returned
     ``PPTAsyncHandle`` and only enter the pool at drain time, so ASR in
     Phase D gets the CPU to itself.
  C  schedule **next** lecture's prefetch (images always; audio only when
     the next lecture will actually be ASR-transcribed) so its download
     overlaps with the current lecture's ASR.
  D  transcript: cached → official iCourse transcript (config-gated,
     completeness-checked) → ASR.  For ASR, ``Scheduler.audio_downloader
     .get`` blocks for the ffmpeg spawn scheduled earlier, then
     ``Transcriber.transcribe_tail`` reads PCM from the disk file with
     tail-f semantics while ffmpeg keeps writing.  A *complete* download
     with an empty audio track is retried against the lecture's other
     ``video_list`` candidates (see ``MAX_VIDEO_CANDIDATE_TRIES``) before
     it is recorded as a failure.
  E  ``handle.drain()`` submits the deferred OCR jobs and blocks for them.
  E2 ``PPTPipeline.prefetch_and_ocr`` spawns a background thread that
     collects + dedups + OCRs the next lecture's pages, overlapping with
     this lecture's LLM wait; leftovers are absorbed by the next
     ``submit``.
  F  ``bucketer.assemble`` builds the prompt; ``Summarizer.summarize``
     calls the LLM round-robin until one succeeds.
  G  persist ``update_summary``, ``mark_processed``, ``clear_error``.
  H  ``audio_downloader.release`` kills ffmpeg + deletes scratch file.

The runner never owns the WebVPN session check; the orchestrator
(LectureRunner's caller) calls ``_check_session`` between lectures so all
threads pick up refreshed cookies through the shared ``ICourseClient``.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Optional

from src.ai import bucketer
from src.pipeline.ppt_pipeline import PPTPipeline
from src.ai.transcriber import (
    IncompleteAudioError,
    NoAudioStreamError,
    SparseAudioError,
)
from src.runtime import config

if TYPE_CHECKING:
    from src.data.database import Database
    from src.api.icourse import ICourseClient
    from src.runtime.reporter import Reporter
    from src.runtime.scheduler import Scheduler
    from src.ai.summarizer import Summarizer
    from src.ai.transcriber import Transcriber


#: Upper bound on how many of a lecture's MP4 candidates Phase D will try.
#: A safety net rather than the real limit — ``ICourseClient
#: .try_next_video_candidate`` returns False once the list is exhausted, and
#: iCourse has never been seen to expose more than a couple.  Each extra
#: attempt costs one more download of the whole lecture, which is why this
#: stays small.
MAX_VIDEO_CANDIDATE_TRIES = 3


class LectureRunner:
    """Run one lecture end-to-end.  Construct once per orchestration session,
    call ``run`` for each lecture in order."""

    def __init__(self, client: "ICourseClient", db: "Database",
                 scheduler: "Scheduler", transcriber: "Transcriber",
                 summarizer: "Summarizer", reporter: "Reporter"):
        self._client = client
        self._db = db
        self._scheduler = scheduler
        self._transcriber = transcriber
        self._summarizer = summarizer
        self._reporter = reporter
        self._ppt = PPTPipeline(db, scheduler, reporter)
        # Official-transcript segments fetched during the prefetch decision
        # (``_needs_audio``), keyed by sub_id, so ``_get_transcript`` doesn't
        # re-fetch them one lecture later.
        self._official_cache: dict[str, list[dict]] = {}

    # ── Public entry point ──────────────────────────────────────────────

    def run(self, course_id: str, course_title: str, lecture: dict,
            next_info: Optional[tuple[str, str]] = None) -> Optional[str]:
        """Process one lecture.  Returns the summary text or None.

        ``next_info``: ``(course_id, sub_id)`` of the next lecture, used to
        kick off its prefetch concurrently.  Pass ``None`` for the last
        lecture in the batch.
        """
        sub_id = str(lecture["sub_id"])
        sub_title = lecture.get("sub_title", sub_id)
        date = lecture.get("date", "")
        t_start = time.time()
        self._reporter.lecture_start(course_title, sub_title, date)

        existing = self._db.get_lecture(sub_id)
        # ── Phase A — short-circuit if a summary already exists ─────────
        if self._has_summary(existing):
            self._reporter.lecture_skip_v2_done(
                sub_title, len(existing["summary"])
            )
            self._schedule_next(next_info)
            self._db.mark_processed(sub_id)
            self._db.clear_error(sub_id)
            # The return value feeds the email batch — suppress it when
            # this summary already went out so it isn't re-sent.
            if existing.get("emailed_at"):
                return None
            return existing["summary"]

        # ── Phase B — submit PPT pipeline (fetch + dedup, no OCR yet) ──
        # OCR is deferred (defer_ocr=True) so ASR in Phase D gets exclusive
        # CPU.  OCR will be submitted in Phase E (handle.drain()).
        ppt_handle = self._ppt.submit(
            self._client, course_id, sub_id, defer_ocr=True,
        )

        # ── Phase C — schedule next lecture's prefetch ─────────────────
        # Done BEFORE ASR so the next audio download can start filling its
        # AudioDownloader slot while we transcribe.  Both audio + image
        # prefetches are idempotent so this is safe to call any time.
        self._schedule_next(next_info)

        # ── Phase D — ASR transcription ────────────────────────────────
        # A lecture can expose several MP4s and they are not interchangeable:
        # 671279 downloaded *completely* from ``video_list[0]`` on nine
        # consecutive nights and its audio track was empty every time.  So
        # when a complete download turns out to be silent, try its sibling
        # before recording a failure.  The extra attempt costs one more
        # download of the same lecture, on a path that was already broken.
        transcript = transcript_segments = None
        silent: SparseAudioError | None = None
        tried = 0
        for attempt in range(MAX_VIDEO_CANDIDATE_TRIES):
            tried = attempt + 1
            try:
                transcript, transcript_segments = self._get_transcript(
                    existing, course_id, sub_id,
                )
                # The attempt ran to completion, whatever it returned — so
                # the silent error below is not ours to record.  A later
                # attempt can return None for its own reason (no video URL,
                # timeout, truncated download) and has already persisted it.
                silent = None
                break
            except SparseAudioError as e:
                silent = e
                if self._client.try_next_video_candidate(sub_id):
                    self._reporter.info(
                        f"    [Retry] {sub_id}: candidate #{attempt} held no "
                        f"speech — trying the next video candidate"
                    )
                    continue
                break

        if transcript is None and silent is not None:
            # Every candidate we were allowed to try came back silent.
            # Persisting a near-empty transcript would mark the lecture
            # processed and the real summary would never be produced, so
            # record the error and let a later run pick it up — but on its
            # own, shorter leash: each attempt costs a full download, and a
            # silent recording is usually the school's capture being broken
            # rather than a recording that is merely late.
            # ``update_silent_audio_error`` bumps ``silent_count`` so
            # ``get_unprocessed_lectures`` parks the lecture after
            # ``DEFAULT_MAX_SILENT_ERRORS`` runs.
            if tried > 1:
                # More than one *different* file with no audio in it is no
                # longer "the recording is still being generated" — the
                # school's capture for this lecture is broken.  Say so.
                self._reporter.info(
                    f"    [SKIP] All {tried} video candidates are silent — "
                    f"the recording looks broken at the source; will retry "
                    f"next run: {silent}"
                )
            else:
                self._reporter.info(
                    f"    [SKIP] Recording not generated yet, will retry "
                    f"next run: {silent}"
                )
            self._db.update_silent_audio_error(sub_id, str(silent))

        if transcript is None:
            # Either the above, or _get_transcript already logged + persisted
            # its own skip reason.  Still drain the PPT handle: with defer_ocr
            # the OCR jobs are only submitted at drain() time, so skipping it
            # would leave the pages 'pending' forever and force the retry run
            # to redo download + dedup from scratch.
            ppt_handle.drain()

            # A dead audio track is not the same as a lost lecture: iCourse
            # keeps uploading the slides even when the microphone feed is
            # broken.  Measured on 矩阵与张量分析, every candidate from 10-13
            # onwards sat at RMS -66 dBFS while all the PPTs were intact — so
            # summarise from the slides instead of throwing the lecture away.
            if silent is not None:
                kept_pages = self._db.get_done_ppt_pages(sub_id)
                if kept_pages:
                    self._reporter.info(
                        f"    No audio — falling back to PPT-only summary "
                        f"({len(kept_pages)} page(s) of OCR text)"
                    )
                    try:
                        summary = self._summarize(
                            sub_id, course_title, "", None, no_audio=True,
                        )
                    except Exception:  # noqa: BLE001 - keep the run going
                        summary = None
                    if summary is not None:
                        self._db.clear_error(sub_id)
                        return summary
            return None

        # ── Phase E — drain remaining OCR work ─────────────────────────
        ppt_stats = ppt_handle.drain()
        _ = ppt_stats  # stats are emitted by PPTAsyncHandle.drain via reporter

        # ── Phase E2 — kick off next lecture's OCR (runs during LLM) ───
        # Images were prefetched in Phase C; prefetch_and_ocr spawns a
        # background thread that collects them, dedups and submits OCR,
        # so the whole thing genuinely overlaps with this lecture's LLM
        # wait.  Whatever isn't finished when the LLM returns is absorbed
        # by the next lecture's own PPTPipeline.submit().
        if next_info:
            next_course, next_sub = next_info
            self._ppt.prefetch_and_ocr(self._client, next_course, next_sub)

        # ── Phase F — bucketed-prompt LLM summary ──────────────────────
        # A dead audio track does not mean the lecture is lost: the slides are
        # usually complete (iCourse's capture keeps uploading them even when
        # the microphone feed is broken).  For a maths course the slides carry
        # most of the content, so fall back to a PPT-only summary instead of
        # throwing the lecture away.  Only give up when there is nothing at all.
        no_audio = not transcript.strip()
        if no_audio:
            kept_pages = self._db.get_done_ppt_pages(sub_id)
            if not kept_pages:
                self._reporter.info(
                    "    No audio and no PPT pages, skipping summary."
                )
                self._release_audio(sub_id)
                self._db.mark_processed(sub_id)
                self._db.clear_error(sub_id)
                return None
            self._reporter.info(
                f"    No audio — falling back to PPT-only summary "
                f"({len(kept_pages)} page(s) of OCR text)"
            )

        summary = self._summarize(
            sub_id, course_title, transcript, transcript_segments,
            no_audio=no_audio,
        )
        if summary is None:
            self._release_audio(sub_id)
            return None

        # ── Phase G — persist + clear errors ───────────────────────────
        self._db.mark_processed(sub_id)
        self._db.clear_error(sub_id)

        # ── Phase H — release audio resources (ffmpeg + file) ──────────
        self._release_audio(sub_id)

        elapsed = time.time() - t_start
        self._reporter.lecture_done(course_title, sub_title, elapsed)
        return summary

    # ── Internal helpers ────────────────────────────────────────────────

    @staticmethod
    def _has_summary(existing: dict | None) -> bool:
        return bool(
            existing
            and existing.get("summary")
        )

    def prefetch_first(self, course_id: str, sub_id: str) -> None:
        """Prefetch for the first lecture in the batch — same decision
        logic (skip the audio download when transcription won't need it)
        as the in-loop Phase C prefetch."""
        self._schedule_next((course_id, sub_id))

    def _schedule_next(self, next_info: Optional[tuple[str, str]]):
        if next_info is None:
            return
        next_course, next_sub = next_info
        # Image prefetch is always useful; the audio download — a full
        # ffmpeg pull of the lecture — only when the next lecture will
        # actually be ASR-transcribed.  Both are idempotent so repeated
        # invocations are no-ops; the audio side blocks on its semaphore
        # until a download slot frees.
        self._scheduler.prefetch_lecture(
            self._client, next_course, next_sub,
            audio=self._needs_audio(next_sub),
        )

    def _needs_audio(self, sub_id: str) -> bool:
        """False when transcription won't need the audio stream: a cached
        transcript exists, or the official transcript looks usable.  Keeps
        prefetching from spending a download slot (and a full lecture of
        bandwidth) on audio that would just be killed in Phase H."""
        existing = self._db.get_lecture(sub_id)
        if existing and existing.get("transcript"):
            return False
        if config.USE_OFFICIAL_TRANSCRIPT:
            try:
                segments = self._client.get_transcript_segments(sub_id)
                # No tail hint at prefetch time — the lecture's PPT rows
                # aren't registered yet.  _get_transcript re-checks with
                # the hint and schedules the download then if needed.
                if self._official_transcript_usable(segments):
                    self._official_cache[sub_id] = segments
                    return False
            except Exception as e:
                self._reporter.info(
                    f"    [Official transcript] probe for {sub_id} failed: "
                    f"{type(e).__name__}: {e}"
                )
        return True

    @staticmethod
    def _official_transcript_usable(segments: list[dict] | None,
                                    max_gap_minutes: int = 20,
                                    duration_hint_s: int = 0) -> bool:
        """True if the official transcript is complete enough to use.

        Looks for a >``max_gap_minutes`` hole in three places: before the
        first segment (head truncation), between segments, and — when a
        duration hint is known (the last PPT screenshot offset, a lower
        bound on lecture length) — after the last segment (tail
        truncation)."""
        if not segments:
            return False
        max_gap_ms = max_gap_minutes * 60_000
        if segments[0]["start_ms"] > max_gap_ms:
            return False
        prev_end = segments[0]["end_ms"]
        for seg in segments[1:]:
            if seg["start_ms"] - prev_end > max_gap_ms:
                return False
            prev_end = max(prev_end, seg["end_ms"])
        if duration_hint_s and duration_hint_s * 1000 - prev_end > max_gap_ms:
            return False
        return True

    def _get_transcript(self, existing: dict | None, course_id: str,
                        sub_id: str) -> tuple[Optional[str], Optional[list]]:
        """Return (transcript, segments) or (None, None) on skip.

        Tries the official iCourse transcript first — when available and
        complete-enough (no >20 min silence gaps) it replaces the ASR
        step entirely, saving ~5 min of CPU time per lecture.
        """
        if existing and existing.get("transcript"):
            self._reporter.info(
                f"    Transcript exists "
                f"({len(existing['transcript'])} chars), "
                f"skipping transcription."
            )
            return existing["transcript"], None

        # Try official transcript before firing up ASR (config-gated).
        if config.USE_OFFICIAL_TRANSCRIPT:
            try:
                official = self._official_cache.pop(sub_id, None)
                if official is None:
                    official = self._client.get_transcript_segments(sub_id)
                # Phase B registered the PPT rows, so the last screenshot
                # offset is available as a duration lower bound for the
                # tail-truncation check.
                duration_hint = self._db.get_max_ppt_created_sec(sub_id)
                if self._official_transcript_usable(
                        official, duration_hint_s=duration_hint):
                    text = " ".join(s["text"] for s in official)
                    self._reporter.info(
                        f"    Using official transcript "
                        f"({len(text)} chars, {len(official)} segments)"
                    )
                    self._db.update_transcript(sub_id, text)
                    # The audio may have been prefetched before we knew the
                    # official transcript was usable — stop that download
                    # now instead of letting it run until Phase H.
                    self._release_audio(sub_id)
                    return text, official
            except Exception as e:
                self._reporter.info(
                    f"    [Official transcript] unavailable, falling back "
                    f"to ASR: {type(e).__name__}: {e}"
                )

        # Pull the audio handle.  ``schedule`` is idempotent — usually the
        # previous lecture already kicked it off (Phase C), but for the
        # first lecture in the batch we still need to fire it ourselves.
        downloader = self._scheduler.audio_downloader
        downloader.schedule(self._client, course_id, sub_id)
        # The handle now only appears once the whole MP4 has been fetched
        # (see AudioDownloader._fetch_mp4), so this wait has to cover a
        # multi-hundred-megabyte download — not the few seconds it used to
        # take when ffmpeg was handed the URL directly.
        try:
            handle = downloader.get(sub_id, timeout=1800)
        except TimeoutError as e:
            self._reporter.info(f"    [SKIP] {e}")
            self._db.update_error(sub_id, "transcribe", str(e))
            return None, None
        if handle is None:
            # AudioDownloader returns None when get_video_url() returned
            # None — i.e. the lecture has no playable video.  Record an
            # error so the lecture is retried (the video may appear later)
            # but abandoned after max_errors instead of every day forever.
            # The "no_video" stage is a contract with the frontend, which
            # renders it as a gray "无视频" hint instead of a red failure.
            self._reporter.lecture_skip_no_video(
                existing.get("sub_title", sub_id) if existing else sub_id
            )
            self._db.update_error(sub_id, "no_video", "no playable video URL")
            return None, None

        try:
            transcript, segments = self._transcriber.transcribe_tail(
                handle.path, handle.process, handle.stderr_chunks,
            )
        except NoAudioStreamError as e:
            self._reporter.info(f"    [SKIP] Video-only (no audio stream): {e}")
            self._db.update_error(sub_id, "transcribe", str(e))
            self._db.mark_processed(sub_id)
            self._release_audio(sub_id)
            return None, None
        except IncompleteAudioError as e:
            # Truncated download (ffmpeg may even exit 0 on a server-side
            # cut).  Don't persist the partial transcript — it would
            # short-circuit the retry — just record the error so the
            # lecture is retried up to max_errors times.
            self._reporter.info(
                f"    [SKIP] Incomplete audio, will retry next run: {e}"
            )
            self._dump_audio_diag(sub_id, handle)
            self._db.update_error(sub_id, "transcribe", str(e))
            self._release_audio(sub_id)
            return None, None
        except SparseAudioError:
            # A *complete* download whose audio track is empty.  Two very
            # different causes look identical from here: the run overlapped
            # the class (iCourse publishes a lecture's media the moment it
            # starts), or we picked the wrong MP4 out of several.  Only the
            # caller knows whether another candidate is worth a try, so
            # release the download slot and let it decide.
            #
            # Dump ffmpeg's own view first — if the file turns out to hold
            # more than one audio stream, the silence may just be the wrong
            # one of them (ffmpeg picks the "best" stream on its own and a
            # ``-map`` would override that).  This is the last cheap
            # explanation left once every candidate has come back silent.
            self._dump_audio_diag(sub_id, handle)
            self._release_audio(sub_id)
            raise
        except Exception as e:
            self._reporter.info(
                f"    [FAIL] Transcription error: {type(e).__name__}: {e}"
            )
            self._db.update_error(sub_id, "transcribe", str(e))
            self._release_audio(sub_id)
            raise

        self._db.update_transcript(sub_id, transcript)
        return transcript, segments

    def _dump_audio_diag(self, sub_id: str, handle) -> None:
        """Diagnostic only: surface ffmpeg's own view of the file.

        When a download comes up short the interesting question is whether
        the MP4 really is that short (a per-track property) or whether the
        transfer was cut (a transport property).  ffmpeg's ``Input #0`` /
        ``Duration:`` / ``Stream #`` lines answer that — and they are
        dropped from the normal log because they only appear at the head of
        stderr.  Only the structural lines are printed; progress spam and
        the URL (which carries a signature token) are omitted.
        """
        try:
            rc = handle.process.poll()
            head = handle.stderr_head.decode(errors="replace")
            keep = [
                ln.strip() for ln in head.splitlines()
                if ("Input #" in ln or "Duration:" in ln
                    or "Stream #" in ln or "Output #" in ln
                    or "error" in ln.lower())
            ]
            self._reporter.info(
                f"    [VideoDiag] {sub_id}: ffmpeg rc={rc}, "
                f"{len(keep)} structural stderr line(s)"
            )
            for ln in keep[:12]:
                self._reporter.info(f"      | {ln}")
        except Exception:
            pass
        self._dump_audio_level(sub_id, handle)

    def _dump_audio_level(self, sub_id: str, handle) -> None:
        """Diagnostic only: measure the decoded PCM level.

        "Silent" today means "the VAD found no speech", which conflates two
        very different situations: a track that is digitally empty at the
        source, and a track that merely carries very quiet audio that the
        VAD threshold rejects.  Sampling the decoded PCM tells them apart —
        a peak near -inf dBFS is a dead track (nothing we can fix), while a
        peak around -30 dBFS means there *is* signal and the thing to look
        at is the VAD threshold or a loudness normalisation pass.
        """
        try:
            import numpy as np

            path = getattr(handle, "path", "") or ""
            if not path or not os.path.isfile(path):
                return
            size = os.path.getsize(path)
            frame = 4  # f32le mono
            if size < 16000 * frame * 5:
                return
            peak, sumsq, total = 0.0, 0.0, 0
            with open(path, "rb") as f:
                for frac in (0.1, 0.5, 0.9):
                    f.seek(int(size * frac) // frame * frame)
                    buf = f.read(16000 * frame * 20)  # 20 s
                    if not buf:
                        continue
                    a = np.frombuffer(buf, dtype="<f4")
                    if a.size == 0:
                        continue
                    peak = max(peak, float(np.abs(a).max()))
                    sumsq += float(np.square(a.astype("f8")).sum())
                    total += a.size
            if total == 0:
                return

            def to_db(x: float) -> float:
                return 20.0 * float(np.log10(x)) if x > 0 else -999.0

            rms = (sumsq / total) ** 0.5
            if to_db(peak) < -60:
                verdict = "dead track — 源文件就是静音，改代码也没用"
            else:
                verdict = "has signal — 有声音，问题在 VAD 阈值/增益"
            self._reporter.info(
                f"    [AudioLevel] {sub_id}: peak={to_db(peak):.1f} dBFS, "
                f"rms={to_db(rms):.1f} dBFS — {verdict}"
            )
        except Exception:
            pass

    def _summarize(self, sub_id: str, course_title: str, transcript: str,
                   transcript_segments: list[dict] | None,
                   no_audio: bool = False) -> Optional[str]:
        try:
            kept_pages = self._db.get_done_ppt_pages(sub_id)
            prompt_text, mode = bucketer.assemble(
                transcript, transcript_segments, kept_pages,
            )
            if no_audio:
                prompt_text = (
                    "【重要】本次录播的音频轨是空的，下面**只有 PPT 的文字识别结果**，"
                    "没有任何课堂讲解。请只依据 PPT 内容整理笔记，"
                    "不要编造老师说过的话、例题讲解、口头补充或课堂通知。"
                    "如果某一页只有标题没有实质内容，就如实说明。\n\n"
                ) + prompt_text
            self._reporter.info(
                f"    [Time] Generating summary at "
                f"{time.strftime('%H:%M:%S')}"
                f" — mode={mode}, prompt={len(prompt_text)} chars"
            )
            summary, model_used = self._summarizer.summarize(
                course_title, prompt_text,
            )
            self._reporter.info(
                f"    [OK] Summary by {model_used}: {len(summary)} chars"
            )
            self._db.update_summary(sub_id, summary, model_used)
            return summary
        except Exception as e:
            self._reporter.info(
                f"    [FAIL] Summarization error: {type(e).__name__}: {e}"
            )
            self._db.update_error(sub_id, "summarize", str(e))
            raise

    def _release_audio(self, sub_id: str):
        try:
            self._scheduler.audio_downloader.release(sub_id)
        except Exception as e:
            self._reporter.info(
                f"    [WARN] audio release failed: {type(e).__name__}: {e}"
            )


