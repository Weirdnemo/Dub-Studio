"""
mkv_to_hls.py — Convert a multi-audio-track MKV into an HLS package
(master.m3u8 + per-audio-track segments) that plays in any browser via
hls.js or native HLS, with a real track selector for switching audio
(and subtitles, if the source has any).

Normally you don't run this directly: dub_studio.py calls convert()
automatically as the last step of its pipeline, writing the HLS package
into that video's library folder (see dub_library.py). It's still usable
standalone for any other .mkv:

    python mkv_to_hls.py --input video.mkv --output-dir hls_out
    python mkv_to_hls.py --input video.mkv --output-dir hls_out --copy-video

Playback is handled separately by player.py.
"""

import argparse
import json
import os
import re
import shutil
import subprocess


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")
    return result


def get_duration(path):
    out = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).stdout.strip()
    return float(out)


def probe_streams(path):
    out = run([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type,codec_name:stream_tags=language,title",
        "-of", "json", path
    ]).stdout
    data = json.loads(out)
    video, audio, subs = [], [], []
    for s in data.get("streams", []):
        tags = s.get("tags", {}) or {}
        entry = {
            "index": s["index"],
            "codec": s.get("codec_name", ""),
            "language": (tags.get("language") or "").strip(),
            "title": (tags.get("title") or "").strip(),
        }
        kind = s.get("codec_type")
        if kind == "video":
            video.append(entry)
        elif kind == "audio":
            audio.append(entry)
        elif kind == "subtitle":
            subs.append(entry)
    return video, audio, subs


def _label_for(entry, kind, i):
    label = entry["title"] or (entry["language"].upper() if entry["language"] else "") or f"{kind} {i + 1}"
    return _m3u8_escape(label)


def _m3u8_escape(value: str) -> str:
    """HLS quoted-strings can't safely contain a double quote or newline —
    strip/replace anything that would break the attribute syntax."""
    return value.replace('"', "'").replace("\n", " ").replace("\r", " ").strip()


def extract_subtitles(input_path, subs, output_dir, total_duration):
    """Extracts each subtitle stream to a WebVTT sidecar, then wraps it in a
    minimal single-segment HLS media playlist — required because
    EXT-X-MEDIA:TYPE=SUBTITLES must point at a .m3u8 playlist, not a raw
    .vtt file directly (hls.js will try to parse the VTT as a manifest and
    fail if you skip this). Skips streams that fail to convert (e.g.
    bitmap subtitle formats like PGS)."""
    tracks = []
    for i, s in enumerate(subs):
        vtt_path = os.path.join(output_dir, f"sub_{i}.vtt")
        try:
            run(["ffmpeg", "-y", "-i", input_path, "-map", f"0:{s['index']}", "-c:s", "webvtt", vtt_path])
        except RuntimeError:
            continue

        playlist_path = os.path.join(output_dir, f"sub_{i}.m3u8")
        with open(playlist_path, "w") as f:
            f.write(
                "#EXTM3U\n"
                "#EXT-X-VERSION:3\n"
                f"#EXT-X-TARGETDURATION:{int(total_duration) + 1}\n"
                "#EXT-X-MEDIA-SEQUENCE:0\n"
                "#EXT-X-PLAYLIST-TYPE:VOD\n"
                f"#EXTINF:{total_duration:.3f},\n"
                f"sub_{i}.vtt\n"
                "#EXT-X-ENDLIST\n"
            )

        tracks.append({
            "path": playlist_path,
            "lang": s["language"] or f"sub{i}",
            "title": _label_for(s, "Subtitle", i),
        })
    return tracks


def build_hls(input_path, output_dir, audio, copy_video, segment_seconds):
    n_audio = len(audio)
    if n_audio == 0:
        raise RuntimeError("No audio streams found in the input file.")

    cmd = ["ffmpeg", "-y", "-i", input_path, "-map", "0:v"]
    for a in audio:
        cmd += ["-map", f"0:{a['index']}"]

    cmd += ["-c:v", "copy" if copy_video else "libx264"]
    if not copy_video:
        cmd += ["-preset", "veryfast", "-crf", "20"]
    cmd += ["-c:a", "aac", "-b:a", "128k"]

    var_map_parts = []
    for i, a in enumerate(audio):
        lang = a["language"] or "und"
        default = "yes" if i == 0 else "no"
        var_map_parts.append(f"a:{i},agroup:aud,language:{lang},default:{default}")
    var_map_parts.append("v:0,agroup:aud")

    cmd += [
        "-var_stream_map", " ".join(var_map_parts),
        "-master_pl_name", "master.m3u8",
        "-f", "hls", "-hls_time", str(segment_seconds), "-hls_playlist_type", "vod",
        "-hls_segment_filename", os.path.join(output_dir, "stream_%v", "seg_%03d.ts"),
        os.path.join(output_dir, "stream_%v", "playlist.m3u8"),
    ]
    run(cmd)

    # ffmpeg's var_stream_map doesn't reliably honor a friendly NAME for
    # audio renditions (it falls back to "audio_0", "audio_1", ...), so
    # rewrite the master playlist's NAME= fields ourselves, in the same
    # order the audio tracks were mapped above.
    master_path = os.path.join(output_dir, "master.m3u8")
    with open(master_path) as f:
        lines = f.read().splitlines()

    audio_seen = 0
    for i, line in enumerate(lines):
        if line.startswith("#EXT-X-MEDIA:TYPE=AUDIO"):
            label = _label_for(audio[audio_seen], "Track", audio_seen)
            lines[i] = re.sub(r'NAME="[^"]*"', f'NAME="{label}"', line)
            audio_seen += 1

    with open(master_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    return master_path


def add_subtitles_to_master(master_path, subtitle_tracks, output_dir):
    if not subtitle_tracks:
        return
    with open(master_path) as f:
        lines = f.read().splitlines()

    media_lines = []
    for i, t in enumerate(subtitle_tracks):
        rel = os.path.relpath(t["path"], output_dir)
        default = "YES" if i == 0 else "NO"
        safe_title = _m3u8_escape(t["title"])
        safe_lang = _m3u8_escape(t["lang"])
        media_lines.append(
            f'#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="{safe_title}",'
            f'DEFAULT={default},LANGUAGE="{safe_lang}",URI="{rel}"'
        )

    last_audio_idx = max(i for i, l in enumerate(lines) if l.startswith("#EXT-X-MEDIA:TYPE=AUDIO"))
    out_lines = []
    for i, line in enumerate(lines):
        out_lines.append(line)
        if i == last_audio_idx:
            out_lines.extend(media_lines)

    for i, line in enumerate(out_lines):
        if line.startswith("#EXT-X-STREAM-INF") and "SUBTITLES=" not in line:
            out_lines[i] = line.rstrip() + ',SUBTITLES="subs"'

    with open(master_path, "w") as f:
        f.write("\n".join(out_lines) + "\n")


def convert(input_path, output_dir, copy_video=False, segment_seconds=6, include_subtitles=True):
    """Converts input_path (.mkv) into an HLS package written to output_dir.
    output_dir is wiped and fully owned by this function — every file inside
    it belongs to this conversion, so callers should point it at a dedicated
    folder (e.g. dub_library's per-video hls/ subfolder), never at a folder
    with other files in it."""
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    video, audio, subs = probe_streams(input_path)
    if not video:
        raise RuntimeError("No video stream found in the input file.")

    master_path = build_hls(input_path, output_dir, audio, copy_video, segment_seconds)

    subtitle_tracks = []
    if include_subtitles and subs:
        total_duration = get_duration(input_path)
        subtitle_tracks = extract_subtitles(input_path, subs, output_dir, total_duration)
        add_subtitles_to_master(master_path, subtitle_tracks, output_dir)

    return {
        "output_dir": output_dir,
        "master_playlist": master_path,
        "audio_tracks": [_label_for(a, "Track", i) for i, a in enumerate(audio)],
        "subtitle_tracks": [t["title"] for t in subtitle_tracks],
    }


def main():
    parser = argparse.ArgumentParser(description="Convert an MKV with multiple audio tracks into HLS for web playback")
    parser.add_argument("--input", required=True, help="Path to source .mkv")
    parser.add_argument("--output-dir", required=True, help="Directory to write the HLS package into")
    parser.add_argument("--copy-video", action="store_true",
                         help="Copy the video stream instead of re-encoding (faster, but source must already be an HLS-friendly codec like H.264)")
    parser.add_argument("--segment-seconds", type=int, default=6)
    parser.add_argument("--no-subtitles", dest="include_subtitles", action="store_false", default=True)
    args = parser.parse_args()

    result = convert(args.input, args.output_dir, args.copy_video, args.segment_seconds, args.include_subtitles)
    print(f"Master playlist: {result['master_playlist']}")
    print(f"Audio tracks: {', '.join(result['audio_tracks']) or '(none)'}")
    if result["subtitle_tracks"]:
        print(f"Subtitle tracks: {', '.join(result['subtitle_tracks'])}")


if __name__ == "__main__":
    main()
