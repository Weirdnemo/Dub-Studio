"""
player.py — minimal web player for videos produced by dub_studio.py.
Serves an HLS package over local HTTP and embeds hls.js with an audio
(and subtitle, if present) track selector.

Reads from the same on-disk library dub_studio.py writes to (see
dub_library.py), so finished videos just show up in a dropdown here —
no copying paths between scripts.

Run:
    streamlit run player.py
"""

import functools
import http.server
import mimetypes
import os
import socket
import threading

import streamlit as st
import streamlit.components.v1 as components

import dub_library

mimetypes.add_type("application/vnd.apple.mpegurl", ".m3u8")
mimetypes.add_type("video/mp2t", ".ts")
mimetypes.add_type("text/vtt", ".vtt")


class _CORSHandler(http.server.SimpleHTTPRequestHandler):
    """Adds permissive CORS headers so hls.js — running inside Streamlit's
    sandboxed component iframe (an opaque/"null"-origin context) — is
    allowed to fetch playlists/segments from this local server. Browsers
    treat that iframe as untrusted and require a successful CORS preflight
    (OPTIONS) — including explicit Private Network Access opt-in — before
    letting it reach a localhost server; without do_OPTIONS here, hls.js's
    requests fail with an opaque network error."""

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass  # keep the Streamlit terminal output clean


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve_directory(directory: str) -> int:
    """Starts a background HTTP server for `directory`, once per directory,
    cached across Streamlit reruns via session_state. Returns its port."""
    cache = st.session_state.setdefault("_hls_servers", {})
    key = os.path.abspath(directory)
    if key in cache:
        return cache[key]

    port = _free_port()
    handler = functools.partial(_CORSHandler, directory=directory)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    cache[key] = port
    return port


def main():
    st.set_page_config(page_title="Dub Studio Player", page_icon="🎬", layout="centered")
    st.title("🎬 Dub Studio Player")
    st.caption("Plays videos from your dub_studio.py library, with a real audio/subtitle track selector.")

    library_dir = st.sidebar.text_input(
        "Library folder", value=st.session_state.get("_library_dir", dub_library.DEFAULT_LIBRARY_ROOT),
        help="Should match the library folder dub_studio.py wrote to.",
    )
    st.session_state["_library_dir"] = library_dir

    entries = dub_library.list_library(library_dir)

    hls_dir = None
    if entries:
        labels = [e["slug"] for e in entries]
        choice = st.selectbox("Video", labels)
        hls_dir = next(e["hls_dir"] for e in entries if e["slug"] == choice)
    else:
        st.info(f"No finished videos found in `{library_dir}` yet. Run `streamlit run dub_studio.py` "
                 "(or the CLI) first — this list updates automatically once a video's HLS conversion finishes.")

    with st.expander("Play from a custom folder instead"):
        custom_dir = st.text_input(
            "Path to an HLS output directory (the folder containing master.m3u8)",
            placeholder="/path/to/hls_out",
        )
        if custom_dir:
            hls_dir = custom_dir

    if not hls_dir:
        return

    master_path = os.path.join(hls_dir, "master.m3u8")
    if not os.path.isfile(master_path):
        st.error(f"No master.m3u8 found at: {master_path}")
        return

    with open(master_path) as f:
        master_content = f.read()
    n_audio_in_playlist = master_content.count("#EXT-X-MEDIA:TYPE=AUDIO")
    n_subs_in_playlist = master_content.count("#EXT-X-MEDIA:TYPE=SUBTITLES")
    st.caption(f"master.m3u8 on disk lists {n_audio_in_playlist} audio track(s) and "
               f"{n_subs_in_playlist} subtitle track(s).")
    if n_audio_in_playlist <= 1 and n_subs_in_playlist == 0:
        st.warning("Only one (or zero) tracks are actually in this master.m3u8 — that means the "
                   "conversion step didn't detect multiple tracks in your source MKV, not a player issue. "
                   "Double check the source file actually has multiple audio streams, and that this "
                   "hls_out folder is from the latest run of mkv_to_hls.py.")

    port = _serve_directory(hls_dir)
    master_url = f"http://localhost:{port}/master.m3u8"
    st.caption(f"Serving locally at http://localhost:{port}/")

    components.html(f"""
    <style>
      .player-card {{
        font-family: -apple-system, 'Segoe UI', sans-serif;
        background: #12141b;
        border: 1px solid #262a35;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.35);
      }}
      .video-wrap {{
        border-radius: 10px;
        overflow: hidden;
        background: #000;
        box-shadow: 0 4px 16px rgba(0,0,0,0.5);
      }}
      video {{
        width: 100%;
        max-height: 480px;
        display: block;
        background: #000;
      }}
      .controls-row {{
        display: flex;
        gap: 28px;
        margin-top: 16px;
        padding-top: 14px;
        border-top: 1px solid #232733;
      }}
      .control-group {{
        display: flex;
        flex-direction: column;
        gap: 6px;
      }}
      .control-label {{
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #9aa0ae;
        display: flex;
        align-items: center;
        gap: 6px;
      }}
      select {{
        appearance: none;
        -webkit-appearance: none;
        background: #1b1f29 url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="12" height="8" viewBox="0 0 12 8"><path d="M1 1l5 5 5-5" stroke="%239aa0ae" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>') no-repeat right 10px center;
        border: 1px solid #2c3140;
        border-radius: 8px;
        color: #e8e9ec;
        font-size: 13px;
        padding: 7px 30px 7px 12px;
        min-width: 140px;
        cursor: pointer;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
      }}
      select:hover {{ border-color: #3d4358; }}
      select:focus {{
        outline: none;
        border-color: #7c5cff;
        box-shadow: 0 0 0 3px rgba(124,92,255,0.25);
      }}
      select:disabled {{ opacity: 0.4; cursor: not-allowed; }}
      #status {{
        margin: 12px 0 0 0;
        font-size: 12px;
        color: #6b7280;
        font-family: -apple-system, 'Segoe UI', sans-serif;
      }}
      #status.warn {{ color: #f0b429; }}
      #status.fatal {{ color: #ff6b6b; }}
    </style>

    <div class="player-card">
      <div class="video-wrap">
        <video id="video" controls></video>
      </div>
      <div class="controls-row">
        <div class="control-group">
          <label class="control-label" for="audioSelect">&#128266; Audio</label>
          <select id="audioSelect"></select>
        </div>
        <div class="control-group">
          <label class="control-label" for="subSelect">&#128172; Subtitles</label>
          <select id="subSelect"><option value="-1">Off</option></select>
        </div>
      </div>
      <p id="status"></p>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/hls.js@latest"></script>
    <script>
      const video = document.getElementById('video');
      const audioSelect = document.getElementById('audioSelect');
      const subSelect = document.getElementById('subSelect');
      const status = document.getElementById('status');
      const src = "{master_url}";

      function setStatus(text, level) {{
        status.textContent = text;
        status.className = level || '';
      }}

      if (window.Hls && Hls.isSupported()) {{
        const hls = new Hls({{ subtitleDisplay: true }});
        hls.loadSource(src);
        hls.attachMedia(video);

        function populateAudioTracks() {{
          audioSelect.innerHTML = '';
          hls.audioTracks.forEach((t, i) => {{
            const opt = document.createElement('option');
            opt.value = i;
            opt.textContent = t.name || t.lang || ('Track ' + (i + 1));
            audioSelect.appendChild(opt);
          }});
          if (hls.audioTracks.length) audioSelect.value = hls.audioTrack;
          setStatus(hls.audioTracks.length + " audio track(s), " +
                     (hls.subtitleTracks || []).length + " subtitle track(s) detected.");
        }}

        function populateSubtitleTracks() {{
          subSelect.innerHTML = '<option value="-1">Off</option>';
          (hls.subtitleTracks || []).forEach((t, i) => {{
            const opt = document.createElement('option');
            opt.value = i;
            opt.textContent = t.name || t.lang || ('Subtitle ' + (i + 1));
            subSelect.appendChild(opt);
          }});
          setStatus(hls.audioTracks.length + " audio track(s), " +
                     (hls.subtitleTracks || []).length + " subtitle track(s) detected.");
        }}

        hls.on(Hls.Events.MANIFEST_PARSED, populateAudioTracks);
        hls.on(Hls.Events.AUDIO_TRACKS_UPDATED, populateAudioTracks);
        hls.on(Hls.Events.SUBTITLE_TRACKS_UPDATED, populateSubtitleTracks);

        hls.on(Hls.Events.ERROR, function (event, data) {{
          console.error('hls.js error:', data);
          const detail = [
            data.type, data.details,
            data.url ? ('url=' + data.url) : null,
            data.response ? ('http_status=' + data.response.code) : null,
            data.reason ? ('reason=' + data.reason) : null,
          ].filter(Boolean).join(' | ');
          setStatus((data.fatal ? 'FATAL: ' : 'warning: ') + detail, data.fatal ? 'fatal' : 'warn');
        }});

        audioSelect.addEventListener('change', () => {{ hls.audioTrack = Number(audioSelect.value); }});
        subSelect.addEventListener('change', () => {{
          hls.subtitleTrack = Number(subSelect.value);
          video.textTracks && Array.from(video.textTracks).forEach((tt, i) => {{
            tt.mode = (i === Number(subSelect.value)) ? 'showing' : 'disabled';
          }});
        }});

      }} else if (video.canPlayType('application/vnd.apple.mpegurl')) {{
        // Safari: native HLS, exposes its own audio/subtitle UI via the
        // built-in control bar rather than the dropdowns above.
        video.src = src;
        audioSelect.disabled = true;
        subSelect.disabled = true;
        setStatus("Native HLS playback (Safari) — use the player's own track menu.");
      }} else {{
        setStatus("This browser doesn't support HLS playback.", 'fatal');
      }}
    </script>
    """, height=640)


if __name__ == "__main__":
    main()
