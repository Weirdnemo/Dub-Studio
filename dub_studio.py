"""
Dub Studio — translate a video's audio into Indian languages, mux the
result back into the original video as switchable audio tracks, AND
convert that muxed video into a browser-playable HLS package — all in one
pipeline. Every output lands in a per-video library folder named after the
source file (see dub_library.py), so there's nothing to manually download,
rename, or path-paste between steps.

Pipeline: extract audio -> chunk -> transcribe (Sarvam Saaras v3) ->
[review/edit transcript] -> translate (Sarvam Translate) -> [review/edit
translation] -> TTS (Sarvam Bulbul v3) -> time-align each chunk to the
original duration -> concatenate -> mux all language tracks into one .mkv
alongside the original English track -> convert that .mkv to HLS.

Library layout (see dub_library.py):
    <library_dir>/<slug-of-source-filename>/
        dubbed.mkv   the muxed, VLC-ready file with all audio tracks
        hls/         the HLS package — open in player.py to watch in a browser

Run as a script (supports one or more videos):
    python dub_studio.py --video input.mp4 --languages hi-IN ta-IN --api-key $SARVAM_API_KEY
    python dub_studio.py --video a.mp4 b.mp4 --languages hi-IN --api-key $SARVAM_API_KEY --library-dir my_library/

Run as a web UI (supports batch upload, transcript/translation review,
per-language progress, voice preview, and run history):
    streamlit run dub_studio.py

Then watch any finished video in a browser:
    streamlit run player.py

Requirements:
    pip install sarvamai streamlit pydub
    ffmpeg must be installed and on PATH (also required by pydub).
"""

import argparse
import base64
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from pydub import AudioSegment

import dub_library
import mkv_to_hls

LANGUAGES = {
    "Hindi": "hi-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Bengali": "bn-IN",
    "Marathi": "mr-IN",
    "Gujarati": "gu-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Punjabi": "pa-IN",
    "Odia": "od-IN",
    "English": "en-IN",
}
LANG_NAME_BY_CODE = {v: k for k, v in LANGUAGES.items()}
ISO6392_BY_CODE = {
    "hi-IN": "hin", "ta-IN": "tam", "te-IN": "tel", "bn-IN": "ben",
    "mr-IN": "mar", "gu-IN": "guj", "kn-IN": "kan", "ml-IN": "mal",
    "pa-IN": "pan", "od-IN": "ori", "en-IN": "eng",
}
# Valid bulbul:v3 speakers (verified against the API's own error response).
SPEAKERS = ["priya", "neha", "kavya", "shreya", "ritu", "pooja", "rohan", "rahul",
            "shubh", "aditya", "simran", "amit", "dev", "ishita", "varun"]

CHUNK_SECONDS = 25  # keeps each STT/TTS call comfortably under API limits
DEFAULT_API_TIMEOUT = 120.0  # seconds; the SDK's own default (60s) is tight for TTS calls
MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3.0


def _is_retryable_error(e: Exception) -> bool:
    """True for transient network/timeout errors worth retrying — not for
    genuine API errors (bad request, auth, quota) which won't succeed on
    retry. Sarvam's SDK already retries certain HTTP status codes
    internally, but a client-side read timeout (no response received at
    all) isn't one of those, so we handle it here."""
    msg = str(e).lower()
    return any(s in msg for s in (
        "timed out", "timeout", "connection reset", "connection aborted",
        "temporarily unavailable", "broken pipe", "remote end closed",
    ))


def call_with_retries(fn, max_retries: int = MAX_API_RETRIES,
                       backoff_seconds: float = RETRY_BACKOFF_SECONDS):
    """Calls fn() with exponential-backoff retries on transient network
    errors. Re-raises immediately for non-retryable errors, and re-raises
    the last error once retries are exhausted."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            attempt += 1
            if attempt > max_retries or not _is_retryable_error(e):
                raise
            time.sleep(backoff_seconds * attempt)


def file_tag(lang_code: str) -> str:
    """Tag used for on-disk intermediate filenames (chunks, tracks,
    captions). Deliberately separate from ISO6392_BY_CODE, which is used for
    the muxed track's language metadata: "English" ('en-IN')
    shares the ISO 639-2 code 'eng' with the original pass-through English
    track/captions, so using that code for filenames too would make the two
    overwrite each other on disk."""
    if lang_code == "en-IN":
        return "engdub"
    return ISO6392_BY_CODE[lang_code]


@dataclass
class Segment:
    start: float
    end: float
    text_en: str = ""
    text_translated: str = ""
    audio_path: Optional[str] = None


def run(cmd: List[str]):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")
    return result


def get_duration(path: str) -> float:
    out = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).stdout.strip()
    return float(out)


def probe_audio_stream_count(path: str) -> int:
    out = run([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", path
    ]).stdout
    return len([line for line in out.strip().splitlines() if line.strip()])


def validate_video(path: str) -> float:
    """Checks the file exists, is readable by ffprobe, and has an audio
    stream to dub. Returns duration in seconds, or raises ValueError with a
    message suitable for display to the user."""
    if not os.path.isfile(path):
        raise ValueError("File not found.")
    try:
        duration = get_duration(path)
    except Exception:
        raise ValueError("ffprobe couldn't read this file — is it a valid video?")
    if duration <= 0:
        raise ValueError("Video has zero or unreadable duration.")
    try:
        n_audio = probe_audio_stream_count(path)
    except Exception:
        raise ValueError("ffprobe couldn't inspect audio streams in this file.")
    if n_audio == 0:
        raise ValueError("No audio stream found in this video — nothing to dub.")
    return duration


def estimate_run(duration_seconds: float, n_languages: int,
                  chunk_seconds: int = CHUNK_SECONDS, assumed_call_seconds: float = 2.5) -> dict:
    """Rough, non-binding estimate of API call volume and wall-clock time.
    This does NOT estimate currency cost — that depends on the caller's
    Sarvam AI plan and pricing, which this tool doesn't track."""
    n_chunks = max(1, math.ceil(duration_seconds / chunk_seconds))
    stt_calls = n_chunks
    translate_calls = n_chunks * n_languages
    tts_calls_max = n_chunks * n_languages  # upper bound; empty chunks skip the TTS call
    total_api_calls_max = stt_calls + translate_calls + tts_calls_max
    estimated_seconds = total_api_calls_max * assumed_call_seconds
    return {
        "n_chunks": n_chunks,
        "stt_calls": stt_calls,
        "translate_calls": translate_calls,
        "tts_calls_max": tts_calls_max,
        "total_api_calls_max": total_api_calls_max,
        "estimated_seconds": estimated_seconds,
    }


def extract_audio(video_path: str, workdir: str) -> str:
    audio_path = os.path.join(workdir, "audio_en.wav")
    run([
        "ffmpeg", "-y", "-i", video_path, "-vn",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path
    ])
    return audio_path


def split_into_chunks(audio_path: str, workdir: str, chunk_seconds: int = CHUNK_SECONDS) -> List[Segment]:
    total = get_duration(audio_path)
    n_chunks = math.ceil(total / chunk_seconds)
    segments = []
    for i in range(n_chunks):
        start = i * chunk_seconds
        end = min((i + 1) * chunk_seconds, total)
        chunk_path = os.path.join(workdir, f"chunk_{i:03d}.wav")
        run([
            "ffmpeg", "-y", "-i", audio_path,
            "-ss", str(start), "-to", str(end),
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", chunk_path
        ])
        segments.append(Segment(start=start, end=end, audio_path=chunk_path))
    return segments


def transcribe_segments(client, segments: List[Segment], progress_cb=None):
    for i, seg in enumerate(segments):
        def _do_transcribe(path=seg.audio_path):
            with open(path, "rb") as f:
                return client.speech_to_text.transcribe(
                    file=f, language_code="en-IN", model="saaras:v3", mode="transcribe"
                )
        response = call_with_retries(_do_transcribe)
        seg.text_en = (response.transcript or "").strip()
        if progress_cb:
            progress_cb(i + 1, len(segments), "transcribe")
    return segments


def translate_segments(client, segments: List[Segment], target_lang: str, progress_cb=None):
    for i, seg in enumerate(segments):
        if not seg.text_en:
            seg.text_translated = ""
        elif target_lang == "en-IN":
            # Target is English itself — nothing to translate, reuse the
            # transcript as-is and go straight to TTS.
            seg.text_translated = seg.text_en
        else:
            response = call_with_retries(lambda: client.text.translate(
                input=seg.text_en,
                source_language_code="en-IN",
                target_language_code=target_lang,
            ))
            seg.text_translated = response.translated_text
        if progress_cb:
            progress_cb(i + 1, len(segments), "translate")
    return segments


def tts_segments(client, segments: List[Segment], target_lang: str, speaker: str,
                  workdir: str, lang_tag: str, progress_cb=None, pace: Optional[float] = None):
    for i, seg in enumerate(segments):
        raw_path = os.path.join(workdir, f"{lang_tag}_raw_{i:03d}.wav")
        if not seg.text_translated:
            # silence for the full chunk if nothing was transcribed/translated
            AudioSegment.silent(duration=int((seg.end - seg.start) * 1000)).export(raw_path, format="wav")
        else:
            kwargs = dict(
                text=seg.text_translated,
                target_language_code=target_lang,
                model="bulbul:v3",
                speaker=speaker,
                output_audio_codec="wav",
            )
            if pace is not None:
                kwargs["pace"] = pace
            response = call_with_retries(lambda: client.text_to_speech.convert(**kwargs))
            audio_b64 = response.audios[0]
            with open(raw_path, "wb") as f:
                f.write(base64.b64decode(audio_b64))
        seg.audio_path = raw_path
        if progress_cb:
            progress_cb(i + 1, len(segments), "tts")
    return segments


def chain_atempo(ratio: float) -> str:
    """Build an ffmpeg atempo filter chain for ratios outside [0.5, 2.0]."""
    if ratio <= 0:
        ratio = 1.0
    factors = []
    r = ratio
    while r > 2.0:
        factors.append(2.0)
        r /= 2.0
    while r < 0.5:
        factors.append(0.5)
        r /= 0.5
    factors.append(r)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def fit_segment_duration(seg: Segment, workdir: str, tag: str) -> str:
    target_ms = int((seg.end - seg.start) * 1000)
    current = AudioSegment.from_file(seg.audio_path)
    current_ms = len(current)
    if current_ms == 0:
        fitted = AudioSegment.silent(duration=target_ms)
    else:
        ratio = current_ms / target_ms if target_ms > 0 else 1.0
        filt = chain_atempo(ratio)
        stretched_path = seg.audio_path.replace(".wav", "_fit.wav")
        run(["ffmpeg", "-y", "-i", seg.audio_path, "-filter:a", filt, stretched_path])
        fitted = AudioSegment.from_file(stretched_path)
        # correct any residual rounding drift
        if len(fitted) > target_ms:
            fitted = fitted[:target_ms]
        elif len(fitted) < target_ms:
            fitted += AudioSegment.silent(duration=target_ms - len(fitted))
    out_path = os.path.join(workdir, f"{tag}_fitted.wav")
    fitted.export(out_path, format="wav")
    return out_path


def build_language_track(segments: List[Segment], workdir: str, lang_tag: str, total_duration: float) -> str:
    track = AudioSegment.silent(duration=0)
    cursor = 0.0
    for i, seg in enumerate(segments):
        if seg.start > cursor:
            track += AudioSegment.silent(duration=int((seg.start - cursor) * 1000))
        fitted_path = fit_segment_duration(seg, workdir, f"{lang_tag}_{i:03d}")
        track += AudioSegment.from_file(fitted_path)
        cursor = seg.end
    if cursor < total_duration:
        track += AudioSegment.silent(duration=int((total_duration - cursor) * 1000))
    out_path = os.path.join(workdir, f"track_{lang_tag}.wav")
    track.export(out_path, format="wav")
    return out_path


# ---------------------------------------------------------------------------
# Captions (SRT)
# ---------------------------------------------------------------------------
# Each chunk's [start, end] window is the one piece of timing we actually
# know is accurate — it's what the corresponding audio track is time-fit to.
# We don't have per-word timestamps for translated speech, so cues are built
# by splitting each chunk's text at sentence boundaries and dividing the
# chunk's real duration between them proportional to character count. This
# keeps every cue's on-screen window inside the chunk's true timing rather
# than guessing at speech pace, while avoiding one giant subtitle per chunk.

import re as _re


def _split_chunk_text(text: str, max_chars: int = 84) -> List[str]:
    text = text.strip()
    if not text:
        return []
    sentences = [s.strip() for s in _re.split(r'(?<=[.!?।])\s+', text) if s.strip()]
    if not sentences:
        sentences = [text]
    pieces = []
    for s in sentences:
        if len(s) <= max_chars:
            pieces.append(s)
            continue
        words = s.split()
        cur = ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > max_chars:
                pieces.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            pieces.append(cur)
    return pieces


def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segment_to_cues(seg: "Segment", text: str, min_cue_seconds: float = 0.8):
    pieces = _split_chunk_text(text)
    if not pieces:
        return []
    duration = max(seg.end - seg.start, 0.01)
    total_chars = sum(len(p) for p in pieces) or 1
    cues = []
    cursor = seg.start
    for i, piece in enumerate(pieces):
        is_last = i == len(pieces) - 1
        share = max(len(piece) / total_chars * duration, min(min_cue_seconds, duration / len(pieces)))
        cue_end = seg.end if is_last else min(cursor + share, seg.end)
        cues.append((cursor, cue_end, piece))
        cursor = cue_end
    return cues


def build_srt(segments: List[Segment], text_attr: str) -> str:
    lines = []
    idx = 1
    for seg in segments:
        text = getattr(seg, text_attr, "")
        if not text:
            continue
        for cue_start, cue_end, cue_text in segment_to_cues(seg, text):
            if cue_end <= cue_start:
                continue
            lines.append(str(idx))
            lines.append(f"{_format_srt_time(cue_start)} --> {_format_srt_time(cue_end)}")
            lines.append(cue_text)
            lines.append("")
            idx += 1
    return "\n".join(lines)


def write_captions(workdir: str, base_segments: List[Segment],
                    lang_segments: dict, lang_order: List[str]) -> List[dict]:
    """Builds one SRT per language (English + each target language) and
    returns subtitle-track descriptors ready for mux_tracks."""
    subtitle_tracks = []

    srt_en = build_srt(base_segments, "text_en")
    if srt_en.strip():
        en_path = os.path.join(workdir, "captions_eng.srt")
        with open(en_path, "w", encoding="utf-8") as f:
            f.write(srt_en)
        subtitle_tracks.append({"path": en_path, "lang_code": "eng", "title": "English"})

    for lang in lang_order:
        segs = lang_segments.get(lang)
        if not segs:
            continue
        srt_text = build_srt(segs, "text_translated")
        if not srt_text.strip():
            continue
        lang_name = LANG_NAME_BY_CODE[lang]
        path = os.path.join(workdir, f"captions_{file_tag(lang)}.srt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(srt_text)
        subtitle_tracks.append({"path": path, "lang_code": ISO6392_BY_CODE[lang], "title": lang_name})

    return subtitle_tracks


def mux_tracks(video_path: str, tracks: List[dict], output_path: str,
                bitrate: str = "192k", subtitle_tracks: Optional[List[dict]] = None):
    """tracks: list of {"path": wav_path, "lang_code": "hin", "title": "Hindi"}
    subtitle_tracks: same shape, pointing at .srt files instead of audio."""
    subtitle_tracks = subtitle_tracks or []
    cmd = ["ffmpeg", "-y", "-i", video_path]
    for t in tracks:
        cmd += ["-i", t["path"]]
    for s in subtitle_tracks:
        cmd += ["-i", s["path"]]

    cmd += ["-map", "0:v", "-map", "0:a"]
    for idx in range(len(tracks)):
        cmd += ["-map", f"{idx + 1}:a"]
    n_audio_inputs = len(tracks)
    for idx in range(len(subtitle_tracks)):
        cmd += ["-map", f"{n_audio_inputs + 1 + idx}:s"]

    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", bitrate]
    if subtitle_tracks:
        cmd += ["-c:s", "srt"]

    cmd += ["-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=English",
            "-disposition:a:0", "default"]
    for i, t in enumerate(tracks):
        stream_idx = i + 1
        cmd += [f"-metadata:s:a:{stream_idx}", f"language={t['lang_code']}",
                f"-metadata:s:a:{stream_idx}", f"title={t['title']}"]
    for i, s in enumerate(subtitle_tracks):
        cmd += [f"-metadata:s:s:{i}", f"language={s['lang_code']}",
                f"-metadata:s:s:{i}", f"title={s['title']}"]
        if i == 0:
            cmd += [f"-disposition:s:{i}", "default"]

    cmd.append(output_path)
    run(cmd)


def run_pipeline(video_path: str, api_key: str, target_langs: List[str], speaker: str,
                  workdir: str, output_path: str, progress_cb=None,
                  chunk_seconds: int = CHUNK_SECONDS, bitrate: str = "192k",
                  pace: Optional[float] = None, captions: bool = True,
                  api_timeout: float = DEFAULT_API_TIMEOUT):
    from sarvamai import SarvamAI
    client = SarvamAI(api_subscription_key=api_key, timeout=api_timeout)

    if progress_cb:
        progress_cb(0, 1, "Extracting audio")
    audio_path = extract_audio(video_path, workdir)
    total_duration = get_duration(video_path)

    if progress_cb:
        progress_cb(0, 1, "Splitting into chunks")
    base_segments = split_into_chunks(audio_path, workdir, chunk_seconds)

    if progress_cb:
        progress_cb(0, 1, "Transcribing (English)")
    transcribe_segments(client, base_segments,
                         lambda i, n, s: progress_cb(i, n, "Transcribing") if progress_cb else None)

    tracks = []
    lang_segments_by_lang = {}
    for lang_code in target_langs:
        tag = file_tag(lang_code)
        iso_code = ISO6392_BY_CODE[lang_code]
        lang_name = LANG_NAME_BY_CODE[lang_code]

        # work on a fresh copy of segments per language (translation/tts differ)
        segs = [Segment(start=s.start, end=s.end, text_en=s.text_en) for s in base_segments]

        translate_segments(client, segs, lang_code,
                            lambda i, n, s: progress_cb(i, n, f"Translating ({lang_name})") if progress_cb else None)
        lang_segments_by_lang[lang_code] = segs
        tts_segments(client, segs, lang_code, speaker, workdir, tag,
                     lambda i, n, s: progress_cb(i, n, f"Generating speech ({lang_name})") if progress_cb else None,
                     pace=pace)

        if progress_cb:
            progress_cb(0, 1, f"Aligning timing ({lang_name})")
        track_path = build_language_track(segs, workdir, tag, total_duration)
        tracks.append({"path": track_path, "lang_code": iso_code, "title": lang_name})

    subtitle_tracks = []
    if captions:
        if progress_cb:
            progress_cb(0, 1, "Building captions")
        subtitle_tracks = write_captions(workdir, base_segments, lang_segments_by_lang, target_langs)

    if progress_cb:
        progress_cb(0, 1, "Muxing final video")
    mux_tracks(video_path, tracks, output_path, bitrate=bitrate, subtitle_tracks=subtitle_tracks)
    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main_cli():
    parser = argparse.ArgumentParser(description="Dub one or more videos into Indian languages via Sarvam AI, "
                                                   "then convert each to a browser-playable HLS package")
    parser.add_argument("--video", required=True, nargs="+", help="Path(s) to source video(s)")
    parser.add_argument("--languages", nargs="+", required=True,
                         help="Target language codes, e.g. hi-IN ta-IN te-IN. "
                              "Use en-IN for an AI-narrated English track alongside the original.")
    parser.add_argument("--api-key", required=True, help="Sarvam AI API subscription key")
    parser.add_argument("--speaker", default="priya", choices=SPEAKERS)
    parser.add_argument("--library-dir", default=dub_library.DEFAULT_LIBRARY_ROOT,
                         help="Root folder for the video library. Each video gets its own subfolder named "
                              f"after its source filename (default: {dub_library.DEFAULT_LIBRARY_ROOT!r}, "
                              "override with $DUB_LIBRARY_DIR or this flag).")
    parser.add_argument("--chunk-seconds", type=int, default=CHUNK_SECONDS, help="Chunk length in seconds (10-30)")
    parser.add_argument("--bitrate", default="192k", help="Output AAC bitrate for muxed audio tracks")
    parser.add_argument("--pace", type=float, default=None, help="TTS speech pace 0.5-2.0 (bulbul:v3 default 1.0)")
    parser.add_argument("--api-timeout", type=float, default=DEFAULT_API_TIMEOUT,
                         help=f"Per-request timeout in seconds for Sarvam API calls (default: {DEFAULT_API_TIMEOUT:.0f})")
    parser.add_argument("--captions", dest="captions", action="store_true", default=True,
                         help="Embed time-accurate subtitle tracks (default: on)")
    parser.add_argument("--no-captions", dest="captions", action="store_false",
                         help="Skip generating/embedding subtitle tracks")
    parser.add_argument("--no-hls", dest="build_hls", action="store_false", default=True,
                         help="Skip the HLS conversion step (only produce the dubbed .mkv)")
    parser.add_argument("--hls-copy-video", action="store_true",
                         help="Copy the video stream during HLS conversion instead of re-encoding "
                              "(faster, but the source video codec must already be HLS-friendly, e.g. H.264)")
    parser.add_argument("--hls-segment-seconds", type=int, default=6)
    args = parser.parse_args()

    def cb(i, n, stage):
        print(f"  [{stage}] {i}/{n}" if n > 1 else f"  [{stage}]")

    for video_path in args.video:
        print(f"\n=== {video_path} ===")
        try:
            duration = validate_video(video_path)
        except ValueError as e:
            print(f"  Skipping: {e}")
            continue

        est = estimate_run(duration, len(args.languages), args.chunk_seconds)
        print(f"  Duration: {duration:.0f}s | chunks: {est['n_chunks']} | "
              f"up to {est['total_api_calls_max']} API calls | "
              f"rough estimate: ~{est['estimated_seconds'] / 60:.1f} min "
              f"(actual cost depends on your Sarvam AI plan)")

        paths = dub_library.paths_for(video_path, args.library_dir)
        os.makedirs(paths["video_dir"], exist_ok=True)
        print(f"  Library folder: {paths['video_dir']}")

        with tempfile.TemporaryDirectory() as workdir:
            try:
                run_pipeline(video_path, args.api_key, args.languages, args.speaker,
                             workdir, paths["dubbed_mkv"], progress_cb=cb, chunk_seconds=args.chunk_seconds,
                             bitrate=args.bitrate, pace=args.pace, captions=args.captions,
                             api_timeout=args.api_timeout)
                print(f"  Dubbed -> {paths['dubbed_mkv']}")
            except Exception as e:
                print(f"  Failed: {e}")
                continue

        if args.build_hls:
            print("  Converting to HLS...")
            try:
                hls_result = mkv_to_hls.convert(paths["dubbed_mkv"], paths["hls_dir"],
                                                 copy_video=args.hls_copy_video,
                                                 segment_seconds=args.hls_segment_seconds)
                print(f"  HLS ready -> {hls_result['master_playlist']}")
            except Exception as e:
                print(f"  HLS conversion failed (dubbed .mkv is still saved at {paths['dubbed_mkv']}): {e}")


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
# The functions below are only ever called from main_streamlit(), so
# `streamlit` is never imported when this module is used as a plain CLI
# script or imported for its pipeline functions.

def _get_client(api_key: str, api_timeout: float = DEFAULT_API_TIMEOUT):
    import streamlit as st
    from sarvamai import SarvamAI
    cache = st.session_state.setdefault("_clients", {})
    cache_key = (api_key, api_timeout)
    if cache_key not in cache:
        cache[cache_key] = SarvamAI(api_subscription_key=api_key, timeout=api_timeout)
    return cache[cache_key]


def _preview_speaker_audio(client, speaker: str, lang_code: str, cache: dict) -> bytes:
    key = (speaker, lang_code)
    if key in cache:
        return cache[key]
    preview_text_en = "Hello, this is a preview of this voice."
    if lang_code == "en-IN":
        text = preview_text_en
    else:
        resp = call_with_retries(lambda: client.text.translate(
            input=preview_text_en, source_language_code="en-IN", target_language_code=lang_code))
        text = resp.translated_text
    resp2 = call_with_retries(lambda: client.text_to_speech.convert(
        text=text, target_language_code=lang_code,
        model="bulbul:v3", speaker=speaker, output_audio_codec="wav"))
    audio_bytes = base64.b64decode(resp2.audios[0])
    cache[key] = audio_bytes
    return audio_bytes


def _cleanup_job(job: dict):
    shutil.rmtree(job.get("workdir", ""), ignore_errors=True)


def _new_job(video_path, video_name, api_key, target_langs, speaker, chunk_seconds, bitrate, pace,
             captions=True, api_timeout=DEFAULT_API_TIMEOUT, library_dir=dub_library.DEFAULT_LIBRARY_ROOT,
             build_hls=True, hls_copy_video=False, hls_segment_seconds=6):
    # Every output for this video lands in one library folder named after
    # the source filename — the workdir below is just scratch space for
    # intermediate chunks/tracks and gets deleted on cleanup either way.
    lib_paths = dub_library.paths_for(video_name, library_dir)
    os.makedirs(lib_paths["video_dir"], exist_ok=True)

    return {
        "id": uuid.uuid4().hex[:8],
        "video_path": video_path,
        "video_name": video_name,
        "api_key": api_key,
        "client": _get_client(api_key, api_timeout),
        "target_langs": list(target_langs),
        "speaker": speaker,
        "chunk_seconds": chunk_seconds,
        "bitrate": bitrate,
        "pace": pace,
        "captions": captions,
        "build_hls": build_hls,
        "hls_copy_video": hls_copy_video,
        "hls_segment_seconds": hls_segment_seconds,
        "workdir": tempfile.mkdtemp(prefix="dubstudio_job_"),
        "video_dir": lib_paths["video_dir"],
        "hls_dir": lib_paths["hls_dir"],
        "stage": "extract",
        "total_duration": None,
        "audio_path": None,
        "base_segments": None,
        "transcribe_cursor": 0,
        "lang_order": list(target_langs),
        "lang_idx": 0,
        "lang_segments": {},
        "lang_cursor": 0,
        "tracks": [],
        "output_path": lib_paths["dubbed_mkv"],
        "hls_master": None,
        "hls_error": None,
        "error": None,
        "added_to_history": False,
    }


def _start_next_batch_job():
    import streamlit as st
    path, name = st.session_state.batch_queue.pop(0)
    st.session_state.job = _new_job(path, name, **st.session_state.batch_settings)


# Stages that pause for user input, or that end the active-processing loop.
# run_job_stage() runs blocking work until it lands on one of these.
_PAUSE_STAGES = {"review_transcript", "done", "error", "cancelled"}


def _is_pause_stage(stage: str) -> bool:
    return stage in _PAUSE_STAGES or stage.startswith("review_translation:")


def run_job_stage(job: dict, progress_area):
    """Runs whole pipeline stages back-to-back as ONE blocking call, updating
    `progress_area` (an st.empty() placeholder) live via progress_cb, until the
    job reaches a stage that needs user input (review_transcript /
    review_translation:<lang>), completes ("done"), or errors out.

    This intentionally does NOT call st.rerun() per chunk/segment — chaining
    many internal reruns from plain function calls (not real widget clicks)
    is a known-fragile Streamlit pattern that can leave session_state and the
    rendered UI out of sync. Instead we do each whole stage synchronously in
    a single script run (same pattern as the "Start dubbing" button), and the
    caller triggers exactly one st.rerun() after this function returns, to
    cleanly render whichever stage we landed on."""
    try:
        while not _is_pause_stage(job["stage"]):
            stage = job["stage"]

            if stage == "extract":
                progress_area.progress(0.0, text="Extracting audio")
                job["total_duration"] = get_duration(job["video_path"])
                job["audio_path"] = extract_audio(job["video_path"], job["workdir"])
                job["stage"] = "chunk"

            elif stage == "chunk":
                progress_area.progress(0.0, text="Splitting into chunks")
                job["base_segments"] = split_into_chunks(job["audio_path"], job["workdir"], job["chunk_seconds"])
                job["transcribe_cursor"] = 0
                job["stage"] = "transcribe"

            elif stage == "transcribe":
                segs = job["base_segments"]
                n = len(segs)

                def cb(i, total, _label, n=n):
                    job["transcribe_cursor"] = i
                    progress_area.progress(i / n if n else 1.0, text=f"Transcribing ({i}/{n})")

                transcribe_segments(job["client"], segs, progress_cb=cb)
                job["stage"] = "review_transcript"

            elif stage == "start_translate":
                # Builds the first language's segment list the exact same way
                # the "align:" stage builds every subsequent language's: fresh
                # Segment copies sourced from job["base_segments"], AFTER the
                # review-transcript edits have been applied to it. This keeps
                # language #1 on the identical code path as language #2+, so
                # an edited transcript can never reach one but not the other.
                first_lang = job["lang_order"][0]
                job["lang_segments"][first_lang] = [
                    Segment(start=s.start, end=s.end, text_en=s.text_en) for s in job["base_segments"]
                ]
                job["lang_cursor"] = 0
                job["stage"] = f"translate:{first_lang}"

            elif stage.startswith("translate:"):
                lang = stage.split(":", 1)[1]
                lang_name = LANG_NAME_BY_CODE[lang]
                segs = job["lang_segments"][lang]
                n = len(segs)

                def cb(i, total, _label, n=n, lang_name=lang_name):
                    job["lang_cursor"] = i
                    progress_area.progress(i / n if n else 1.0, text=f"Translating to {lang_name} ({i}/{n})")

                translate_segments(job["client"], segs, lang, progress_cb=cb)
                job["stage"] = f"review_translation:{lang}"

            elif stage.startswith("tts:"):
                lang = stage.split(":", 1)[1]
                lang_name = LANG_NAME_BY_CODE[lang]
                tag = file_tag(lang)
                segs = job["lang_segments"][lang]
                n = len(segs)

                def cb(i, total, _label, n=n, lang_name=lang_name):
                    job["lang_cursor"] = i
                    progress_area.progress(i / n if n else 1.0, text=f"Generating speech in {lang_name} ({i}/{n})")

                tts_segments(job["client"], segs, lang, job["speaker"], job["workdir"], tag,
                             progress_cb=cb, pace=job["pace"])
                job["lang_cursor"] = 0
                job["stage"] = f"align:{lang}"

            elif stage.startswith("align:"):
                lang = stage.split(":", 1)[1]
                lang_name = LANG_NAME_BY_CODE[lang]
                tag = file_tag(lang)
                iso_code = ISO6392_BY_CODE[lang]
                progress_area.progress(0.99, text=f"Aligning timing for {lang_name}")
                segs = job["lang_segments"][lang]
                track_path = build_language_track(segs, job["workdir"], tag, job["total_duration"])
                job["tracks"].append({"path": track_path, "lang_code": iso_code, "title": lang_name})
                job["lang_idx"] += 1
                if job["lang_idx"] < len(job["lang_order"]):
                    next_lang = job["lang_order"][job["lang_idx"]]
                    job["lang_segments"][next_lang] = [
                        Segment(start=s.start, end=s.end, text_en=s.text_en) for s in job["base_segments"]
                    ]
                    job["lang_cursor"] = 0
                    job["stage"] = f"translate:{next_lang}"
                else:
                    job["stage"] = "mux"

            elif stage == "mux":
                subtitle_tracks = []
                if job.get("captions", True):
                    progress_area.progress(0.98, text="Building captions")
                    subtitle_tracks = write_captions(job["workdir"], job["base_segments"],
                                                      job["lang_segments"], job["lang_order"])
                progress_area.progress(0.99, text="Muxing final video")
                # job["output_path"] was already set to this video's library
                # folder (dub_library.paths_for) when the job was created.
                mux_tracks(job["video_path"], job["tracks"], job["output_path"], bitrate=job["bitrate"],
                           subtitle_tracks=subtitle_tracks)
                job["subtitle_tracks"] = subtitle_tracks
                job["stage"] = "hls" if job.get("build_hls", True) else "done"

            elif stage == "hls":
                progress_area.progress(0.995, text="Converting to HLS for browser playback")
                # A failure here shouldn't lose the dubbed .mkv, which is
                # already safely written to the library — so it's handled
                # locally rather than falling through to the job-level
                # except below, which would mark the whole job "error".
                try:
                    hls_result = mkv_to_hls.convert(
                        job["output_path"], job["hls_dir"],
                        copy_video=job.get("hls_copy_video", False),
                        segment_seconds=job.get("hls_segment_seconds", 6),
                    )
                    job["hls_master"] = hls_result["master_playlist"]
                except Exception as e:
                    job["hls_error"] = str(e)
                job["stage"] = "done"

            else:
                # Unknown stage — bail out rather than loop forever.
                break

    except Exception as e:
        job["error"] = str(e)
        job["stage"] = "error"


def _stage_label(job: dict) -> str:
    stage = job["stage"]
    if stage == "extract":
        return "Extracting audio"
    if stage == "chunk":
        return "Splitting into chunks"
    if stage == "transcribe":
        n = len(job["base_segments"]) if job["base_segments"] else 0
        return f"Transcribing ({job['transcribe_cursor']}/{n})"
    if stage == "mux":
        return "Muxing final video"
    if stage == "hls":
        return "Converting to HLS for browser playback"
    if stage.startswith("translate:"):
        lang = stage.split(":", 1)[1]
        n = len(job["lang_segments"].get(lang, []))
        return f"Translating to {LANG_NAME_BY_CODE[lang]} ({job['lang_cursor']}/{n})"
    if stage.startswith("tts:"):
        lang = stage.split(":", 1)[1]
        n = len(job["lang_segments"].get(lang, []))
        return f"Generating speech in {LANG_NAME_BY_CODE[lang]} ({job['lang_cursor']}/{n})"
    if stage.startswith("align:"):
        lang = stage.split(":", 1)[1]
        return f"Aligning timing for {LANG_NAME_BY_CODE[lang]}"
    return stage


def _overall_fraction(job: dict) -> float:
    order = ["extract", "chunk", "transcribe", "review_transcript", "start_translate"]
    for lang in job["lang_order"]:
        order += [f"translate:{lang}", f"review_translation:{lang}", f"tts:{lang}", f"align:{lang}"]
    order += ["mux", "hls", "done"]
    stage = job["stage"]
    try:
        idx = order.index(stage)
    except ValueError:
        idx = 0
    base = idx / len(order)
    extra = 0.0
    if stage == "transcribe" and job["base_segments"]:
        extra = (job["transcribe_cursor"] / max(1, len(job["base_segments"]))) / len(order)
    elif stage.startswith("translate:") or stage.startswith("tts:"):
        lang = stage.split(":", 1)[1]
        segs = job["lang_segments"].get(lang, [])
        if segs:
            extra = (job["lang_cursor"] / len(segs)) / len(order)
    return min(1.0, base + extra)


def _lang_progress(job: dict, lang: str):
    stage = job["stage"]
    idx_lang = job["lang_order"].index(lang) if lang in job["lang_order"] else -1
    cur_lang = stage.split(":", 1)[1] if ":" in stage else None
    cur_idx = job["lang_order"].index(cur_lang) if cur_lang in job["lang_order"] else None

    if idx_lang < 0:
        return 0.0, "pending"
    if stage in ("mux", "done"):
        return 1.0, "done"
    if cur_idx is None:
        return 0.0, "waiting"
    if idx_lang < cur_idx:
        return 1.0, "done"
    if idx_lang > cur_idx:
        return 0.0, "waiting"

    segs = job["lang_segments"].get(lang, [])
    n = len(segs) if segs else 1
    if stage.startswith("translate:"):
        return 0.5 * (job["lang_cursor"] / n), f"translating {job['lang_cursor']}/{n}"
    if stage.startswith("review_translation:"):
        return 0.5, "awaiting review"
    if stage.startswith("tts:"):
        return 0.5 + 0.5 * (job["lang_cursor"] / n), f"synthesizing {job['lang_cursor']}/{n}"
    if stage.startswith("align:"):
        return 0.95, "aligning timing"
    return 0.0, "waiting"


def render_review_transcript(job: dict):
    import streamlit as st
    st.subheader("Review transcript before translating")
    st.caption("Fix any misheard words, then continue. Leaving a chunk blank produces silence for that chunk in every language.")
    segs = job["base_segments"]
    for i, seg in enumerate(segs):
        key = f"transcript_{job['id']}_{i}"
        default = st.session_state.get(key, seg.text_en)
        st.text_area(f"{seg.start:.0f}s - {seg.end:.0f}s", value=default, key=key, height=70)

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("Continue to translation", type="primary", key=f"continue_transcript_{job['id']}"):
            for i, seg in enumerate(segs):
                seg.text_en = st.session_state.get(f"transcript_{job['id']}_{i}", seg.text_en)
            job["stage"] = "start_translate"
            st.rerun()
    with col2:
        if st.button("Cancel run", key=f"cancel_transcript_{job['id']}"):
            _cleanup_job(job)
            job["stage"] = "cancelled"
            st.rerun()


def render_review_translation(job: dict, lang: str):
    import streamlit as st
    lang_name = LANG_NAME_BY_CODE[lang]
    st.subheader(f"Review {lang_name} translation before voice synthesis")
    st.caption("Edit any chunk's translated text, then continue.")
    segs = job["lang_segments"][lang]
    for i, seg in enumerate(segs):
        key = f"translation_{job['id']}_{lang}_{i}"
        default = st.session_state.get(key, seg.text_translated)
        st.text_area(f"{seg.start:.0f}s - {seg.end:.0f}s  (EN: {seg.text_en[:60]})",
                     value=default, key=key, height=70)

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("Continue to voice synthesis", type="primary", key=f"continue_translation_{job['id']}_{lang}"):
            for i, seg in enumerate(segs):
                seg.text_translated = st.session_state.get(f"translation_{job['id']}_{lang}_{i}", seg.text_translated)
            job["lang_cursor"] = 0
            job["stage"] = f"tts:{lang}"
            st.rerun()
    with col2:
        if st.button("Cancel run", key=f"cancel_translation_{job['id']}_{lang}"):
            _cleanup_job(job)
            job["stage"] = "cancelled"
            st.rerun()


def render_done(job: dict):
    import streamlit as st
    import time as _time
    st.success("Dubbing complete.")
    st.caption(f"Saved to library folder: `{job['video_dir']}`")

    st.write("Preview each generated language track:")
    for t in job["tracks"]:
        st.caption(t["title"])
        with open(t["path"], "rb") as f:
            st.audio(f.read(), format="audio/wav")

    output_name = os.path.basename(job["output_path"])
    with open(job["output_path"], "rb") as f:
        data = f.read()

    if job.get("subtitle_tracks"):
        st.caption("Captions embedded: " + ", ".join(t["title"] for t in job["subtitle_tracks"]) +
                   " — switch via VLC's Subtitle Track menu.")

    if job.get("hls_master"):
        st.success(f"Ready to watch in a browser — run `streamlit run player.py` and pick "
                    f"**{os.path.basename(job['video_dir'])}** from the library.")
    elif job.get("hls_error"):
        st.warning(f"Dubbed file saved, but HLS conversion failed (the .mkv below is still fine "
                    f"to download and play in VLC): {job['hls_error']}")
    elif not job.get("build_hls", True):
        st.caption("HLS conversion was skipped for this run — only the .mkv below was produced.")

    st.download_button(f"Download {output_name}", data, file_name=output_name,
                        mime="video/x-matroska", key=f"dl_current_{job['id']}")
    st.caption("The .mkv above (with all switchable audio tracks) also stays on disk in the library "
               "folder shown at the top — no need to re-download it just to keep a copy.")

    if not job.get("added_to_history"):
        st.session_state.history.append({"name": output_name, "bytes": data, "when": _time.time()})
        st.session_state.history = st.session_state.history[-5:]
        job["added_to_history"] = True

    if st.session_state.batch_queue:
        remaining = len(st.session_state.batch_queue)
        if st.button(f"Continue to next video ({remaining} remaining)", key=f"next_batch_{job['id']}"):
            _cleanup_job(job)
            _start_next_batch_job()
            st.rerun()

    if st.button("Start a new run", key=f"restart_{job['id']}"):
        _cleanup_job(job)
        st.session_state.job = None
        st.rerun()


def render_job_progress(job: dict):
    import streamlit as st
    st.subheader(f"Dubbing: {job['video_name']}")
    stage = job["stage"]

    if stage == "error":
        st.error(f"Pipeline failed: {job['error']}")
        if st.button("Start a new run", key=f"restart_err_{job['id']}"):
            _cleanup_job(job)
            st.session_state.job = None
            st.rerun()
        return

    if stage == "cancelled":
        st.warning("Run cancelled.")
        if st.button("Start a new run", key=f"restart_cancel_{job['id']}"):
            st.session_state.job = None
            st.rerun()
        return

    if stage == "review_transcript":
        render_review_transcript(job)
        return

    if stage.startswith("review_translation:"):
        render_review_translation(job, stage.split(":", 1)[1])
        return

    if stage == "done":
        render_done(job)
        return

    # Active processing stage: show progress, offer cancel, then run the
    # whole stage (transcribe-all / translate-all / synthesize-all etc.) as
    # one blocking call with a live-updating progress bar in `progress_area`.
    for lang in job["lang_order"]:
        frac, label = _lang_progress(job, lang)
        st.progress(frac, text=f"{LANG_NAME_BY_CODE[lang]}: {label}")

    if st.button("Cancel run", key=f"cancel_active_{job['id']}"):
        _cleanup_job(job)
        job["stage"] = "cancelled"
        st.rerun()
        return

    progress_area = st.empty()
    progress_area.progress(_overall_fraction(job), text=_stage_label(job))
    run_job_stage(job, progress_area)
    # One rerun at the real stage boundary we landed on (review_transcript,
    # review_translation:<lang>, done, or error) — not one per chunk.
    st.rerun()


def render_setup_form():
    import streamlit as st

    st.title("Dub Studio")
    st.caption("Translate your video's audio into Indian languages, mux it into one file with "
               "switchable audio tracks, and convert it to HLS for browser playback — all in one run. "
               "Everything lands in a per-video library folder, ready for player.py.")

    api_key = st.text_input("Sarvam AI API key", type="password",
                             value=os.environ.get("SARVAM_API_KEY", ""), key="api_key_input")
    video_files = st.file_uploader("Upload video(s)", type=["mp4", "mov", "mkv", "avi"],
                                    accept_multiple_files=True, key="video_files_input")
    lang_names = st.multiselect("Target languages", list(LANGUAGES.keys()), default=["Hindi"], key="lang_select")
    target_codes = [LANGUAGES[n] for n in lang_names]
    library_dir = st.text_input("Library folder", value=dub_library.DEFAULT_LIBRARY_ROOT,
                                 help="Each video gets its own subfolder here, named after its source "
                                      "filename — dubbed.mkv and its HLS package both live there.",
                                 key="library_dir_input")

    speaker = st.selectbox("TTS voice", SPEAKERS, key="speaker_select")
    if st.button("Preview voice", key="preview_voice_btn"):
        if not api_key:
            st.warning("Enter an API key first to preview a voice.")
        else:
            preview_lang = target_codes[0] if target_codes else "hi-IN"
            try:
                client = _get_client(api_key)
                cache = st.session_state.setdefault("speaker_preview_cache", {})
                audio_bytes = _preview_speaker_audio(client, speaker, preview_lang, cache)
                st.audio(audio_bytes, format="audio/wav")
            except Exception as e:
                st.error(f"Couldn't generate preview: {e}")

    with st.expander("Advanced settings"):
        chunk_seconds = st.slider("Chunk length (seconds)", 10, 30, CHUNK_SECONDS,
                                   help="Shorter chunks stay further under the API's synchronous limits "
                                        "but mean more API calls.")
        bitrate = st.selectbox("Output audio bitrate", ["128k", "192k", "256k"], index=1)
        use_pace = st.checkbox("Adjust speech pace")
        pace = st.slider("Pace", 0.5, 2.0, 1.0, 0.05) if use_pace else None
        captions = st.checkbox("Add time-accurate captions (English + each target language)", value=True)
        api_timeout = st.slider("Per-request API timeout (seconds)", 30, 300, int(DEFAULT_API_TIMEOUT), 15,
                                 help="Raise this if runs are failing with 'read operation timed out' errors.")
        st.markdown("**HLS (browser playback)**")
        build_hls = st.checkbox("Convert to HLS after dubbing", value=True,
                                 help="Needed to watch the result in player.py. Turn off if you only want "
                                      "the .mkv for VLC.")
        hls_copy_video = st.checkbox("Copy video stream instead of re-encoding for HLS", value=False,
                                      help="Faster, but only works if the source video is already "
                                           "H.264 — otherwise the HLS conversion step will fail.")
        hls_segment_seconds = st.slider("HLS segment length (seconds)", 2, 12, 6)

    if "_upload_cache_dir" not in st.session_state:
        st.session_state["_upload_cache_dir"] = tempfile.mkdtemp(prefix="dubstudio_uploads_")
    if "_validated" not in st.session_state:
        st.session_state["_validated"] = {}
    validated_cache = st.session_state["_validated"]

    valid_files = []
    if video_files:
        for vf in video_files:
            path = os.path.join(st.session_state["_upload_cache_dir"], vf.name)
            if not os.path.exists(path):
                with open(path, "wb") as f:
                    f.write(vf.getbuffer())
            if path not in validated_cache:
                try:
                    duration = validate_video(path)
                    validated_cache[path] = ("ok", duration)
                except ValueError as e:
                    validated_cache[path] = ("error", str(e))
            status, info = validated_cache[path]
            if status == "ok":
                duration = info
                est = estimate_run(duration, max(1, len(target_codes)), chunk_seconds)
                st.success(f"**{vf.name}** — {duration:.0f}s · {est['n_chunks']} chunks · "
                           f"up to {est['total_api_calls_max']} API calls · "
                           f"rough estimate ~{est['estimated_seconds'] / 60:.1f} min "
                           f"(actual cost depends on your Sarvam AI plan)")
                valid_files.append((path, vf.name))
            else:
                st.error(f"**{vf.name}** — {info}")

    disabled = not (api_key and valid_files and target_codes)
    if st.button("Start dubbing", type="primary", disabled=disabled, key="start_btn"):
        st.session_state.batch_settings = dict(
            api_key=api_key, target_langs=target_codes, speaker=speaker,
            chunk_seconds=chunk_seconds, bitrate=bitrate, pace=pace, captions=captions,
            api_timeout=float(api_timeout), library_dir=library_dir, build_hls=build_hls,
            hls_copy_video=hls_copy_video, hls_segment_seconds=hls_segment_seconds,
        )
        st.session_state.batch_queue = list(valid_files[1:])
        path0, name0 = valid_files[0]
        st.session_state.job = _new_job(path0, name0, **st.session_state.batch_settings)
        st.rerun()


def main_streamlit():
    import streamlit as st

    st.set_page_config(page_title="Dub Studio", page_icon="🎬", layout="centered")

    if "history" not in st.session_state:
        st.session_state.history = []
    if "job" not in st.session_state:
        st.session_state.job = None
    if "batch_queue" not in st.session_state:
        st.session_state.batch_queue = []

    with st.sidebar:
        st.subheader("Run history")
        if not st.session_state.history:
            st.caption("Finished runs will appear here for re-download during this session.")
        for item in reversed(st.session_state.history):
            st.download_button(f"Download {item['name']}", item["bytes"], file_name=item["name"],
                                mime="video/x-matroska", key=f"hist_{item['name']}_{item['when']}")

    if st.session_state.job is None:
        render_setup_form()
    else:
        render_job_progress(st.session_state.job)


if __name__ == "__main__":
    # Detect whether we're running under `streamlit run` or plain `python`.
    try:
        import streamlit.runtime.scriptrunner as sr
        in_streamlit = sr.get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        main_streamlit()
    else:
        main_cli()
