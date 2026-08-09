# Dub Studio

Translate a video's audio into Indian languages, mux the result back into
the original video as switchable audio tracks (with optional subtitles),
and convert it into a browser-playable HLS package — all in one pipeline.
Everything lands in a per-video library folder, so there's nothing to
manually rename or path-paste between steps.

## How the pieces fit together

| File | Role |
|---|---|
| `dub_studio.py` | The pipeline itself: extract → chunk → transcribe → translate → TTS → align → mux → (HLS). Runs as a CLI **or** a Streamlit web UI. |
| `mkv_to_hls.py` | Converts any multi-audio-track `.mkv` into an HLS package (`master.m3u8` + segments) with a real audio/subtitle track selector. Called automatically by `dub_studio.py`, but also usable standalone on any MKV. |
| `dub_library.py` | Shared helpers that define the on-disk library layout. `dub_studio.py` writes to it, `player.py` reads from it — this is the only thing that keeps the two in sync (no path-copying). |
| `player.py` | A minimal Streamlit web player: serves an HLS package over local HTTP and embeds `hls.js` with an audio/subtitle track dropdown. |

**Import graph:** `dub_studio.py` imports `dub_library` and `mkv_to_hls`.
`player.py` imports `dub_library`. `mkv_to_hls.py` and `dub_library.py`
have no dependency on each other or on the other two scripts — all four
files must stay in the same folder for the relative imports to resolve.

## Library layout

Every video gets its own subfolder, named by slugifying the source
filename (see `dub_library.slugify`):

```
<library_dir>/<slug-of-source-filename>/
    dubbed.mkv   the muxed, VLC-ready file with all audio (+ subtitle) tracks
    hls/         the HLS package — master.m3u8 + segments, for player.py
```

`library_dir` defaults to `./dub_library`, overridable via the
`DUB_LIBRARY_DIR` environment variable, a `--library-dir` CLI flag, or the
"Library folder" field in either script's web UI. Re-dubbing a video with
the same filename overwrites its existing folder by design — the library
is keyed on filename, not on run id.

## Requirements

- **Python 3.9+**
- **ffmpeg** (and `ffprobe`) installed and on `PATH` — used directly for
  audio extraction/muxing/HLS packaging, and indirectly by `pydub`.
- A **Sarvam AI** API key for the dubbing step (transcription, translation,
  and text-to-speech). `mkv_to_hls.py` and `player.py` don't need one.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

| Package | Used for |
|---|---|
| `sarvamai` | Sarvam AI client — speech-to-text (Saaras v3), translation, text-to-speech (Bulbul v3) |
| `streamlit` | Web UI for both `dub_studio.py` and `player.py` |
| `pydub` | Audio segment manipulation (silence padding, concatenation, time-fitting) — requires ffmpeg |

Everything else used (`argparse`, `subprocess`, `tempfile`, `dataclasses`,
`http.server`, etc.) is Python's standard library.

## Usage

### 1. Dub a video

**Web UI** (batch upload, transcript/translation review, voice preview,
run history):

```bash
streamlit run dub_studio.py
```

**CLI** (one or more videos in a single run):

```bash
export SARVAM_API_KEY=your_key_here
python dub_studio.py --video input.mp4 --languages hi-IN ta-IN --api-key $SARVAM_API_KEY
python dub_studio.py --video a.mp4 b.mp4 --languages hi-IN --api-key $SARVAM_API_KEY --library-dir my_library/
```

Useful flags: `--speaker`, `--chunk-seconds`, `--bitrate`, `--pace`,
`--api-timeout`, `--no-captions`, `--no-hls`, `--hls-copy-video`,
`--hls-segment-seconds`. Run `python dub_studio.py --help` for the full list.

By default this also converts the muxed `.mkv` to HLS as the last pipeline
step (skip with `--no-hls` / the "Convert to HLS after dubbing" checkbox
if you only want the `.mkv` for VLC).

### 2. Watch the result in a browser

```bash
streamlit run player.py
```

Finished videos show up automatically in a dropdown (anything in
`library_dir` with a `hls/master.m3u8`). Pick one to get a real audio/
subtitle track selector powered by `hls.js`.

### 3. (Standalone) Convert any MKV to HLS directly

You don't need `dub_studio.py` for this — `mkv_to_hls.py` works on any
multi-audio-track MKV:

```bash
python mkv_to_hls.py --input video.mkv --output-dir hls_out
python mkv_to_hls.py --input video.mkv --output-dir hls_out --copy-video --segment-seconds 6
```

`--copy-video` skips re-encoding the video stream (faster) but only works
if the source is already an HLS-friendly codec like H.264.

## Notes

- The dubbing pipeline processes audio in `CHUNK_SECONDS`-second windows
  (25s by default) to stay under Sarvam API limits, then time-fits each
  translated/synthesized chunk back to its original window before
  concatenating — so the dubbed track stays in sync with the video.
- Captions (SRT, embedded per language) are on by default and derived from
  the same per-chunk timing, split at sentence boundaries.
- `mkv_to_hls.py`'s `convert()` fully owns and wipes its `output_dir` — always
  point it at a dedicated folder, never one with other files in it.
