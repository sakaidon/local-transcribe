"""Web UI for mojiokoshi (video/audio transcription)."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (no overwrite)."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(Path(__file__).parent / ".env")


import gradio as gr
from gradio.blocks import Blocks
from gradio.data_classes import ListFiles

from transcribe import (
    Segment,
    assign_speaker,
    diarize,
    extract_audio,
    format_live_line,
    format_plain,
    format_srt,
    format_timestamped,
    is_diarization_available,
    transcribe_segments,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# Workaround for Gradio 4.44: a single-file upload to a file_count="multiple"
# component arrives as a bare FileData dict, causing `ListFiles(root=<dict>)`
# pydantic validation to fail with "Input should be a valid list". Hook
# preprocess_data so that any such component receives a list.
def _is_list_files_model(model) -> bool:
    try:
        return isinstance(model, type) and issubclass(model, ListFiles)
    except TypeError:
        return False


_orig_preprocess_data = Blocks.preprocess_data


async def _patched_preprocess_data(self, block_fn, inputs, state, explicit_call=False):
    for i, block in enumerate(block_fn.inputs):
        if i >= len(inputs):
            break
        if _is_list_files_model(getattr(block, "data_model", None)) and isinstance(
            inputs[i], dict
        ):
            inputs[i] = [inputs[i]]
    return await _orig_preprocess_data(self, block_fn, inputs, state, explicit_call)


Blocks.preprocess_data = _patched_preprocess_data

# ---------------------------------------------------------------------------
# i18n strings
# ---------------------------------------------------------------------------

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "subtitle": "Transcribe video and audio locally with Whisper.",
        "files_label": "Files",
        "files_hint": "Upload media files to begin",
        "model_label": "Model",
        "model_info": "",
        "language_label": "Language",
        "diar_title": "Speaker Diarization",
        "diar_ready_badge": "Ready",
        "diar_off_badge": "Not configured",
        "diar_ready_desc": (
            "Speaker diarization is configured. Enable it below to identify "
            "speakers in each segment."
        ),
        "diar_off_desc": (
            "Optional. Identify speakers per segment via pyannote.audio. "
            "Requires a free HuggingFace token."
        ),
        "diar_setup_summary": "Setup guide",
        "diar_setup_title": "Enable speaker diarization",
        "diar_setup_intro": (
            "Speaker diarization runs locally with pyannote.audio. "
            "HuggingFace is used only to verify that you've accepted the "
            "model's license (free)."
        ),
        "diar_step1": "Accept both model licenses (same HF account as the token)",
        "diar_step2": "Create an access token",
        "diar_step3": "Paste the token into .env and restart app.py",
        "diar_close": "Close",
        "diar_enable": "Enable speaker diarization",
        "speaker_count": "Speaker count (0 = auto)",
        "transcribe_btn": "Transcribe",
        "transcribe_btn_processing": "Processing…",
        "transcribe_btn_disabled": "Upload files to start",
        "live_label": "Live transcript",
        "live_placeholder": "Segments will stream here as they are transcribed.",
        "downloads_label": "Downloads",
        "err_no_files": "Please upload at least one file.",
        "warn_diar_unavailable": (
            "Speaker diarization is not configured "
            "(HF_TOKEN missing or pyannote not installed). "
            "Proceeding without diarization."
        ),
        "progress_done": "Done",
        "progress_error": "Error",
        "progress_complete_label": "Completed",
        "progress_all_complete": "All files processed",
        "progress_extracting": "Extracting audio",
        "progress_diarize_running": "Running speaker diarization...",
        "progress_diarize_complete": "Diarization complete",
        "progress_diarize_skipped": "Diarization skipped",
        "progress_transcribing": "Transcribing...",
        "unit_segments": "segments",
    },
    "ja": {
        "subtitle": "動画・音声ファイルをローカルで文字起こしします。",
        "files_label": "ファイル",
        "files_hint": "メディアファイルをアップロードしてください",
        "model_label": "モデル",
        "model_info": "",
        "language_label": "言語",
        "diar_title": "話者判別",
        "diar_ready_badge": "有効",
        "diar_off_badge": "未設定",
        "diar_ready_desc": (
            "話者判別が利用可能です。下のチェックボックスをオンにすると、"
            "各セグメントで話者を識別します。"
        ),
        "diar_off_desc": (
            "オプション。pyannote.audio を使ってセグメントごとに話者を識別します。"
            "無料の HuggingFace トークンが必要です。"
        ),
        "diar_setup_summary": "セットアップ手順",
        "diar_setup_title": "話者判別を有効化する",
        "diar_setup_intro": (
            "話者判別は pyannote.audio によりローカルで動作します。"
            "HuggingFace はライセンス同意の確認にのみ使われます(無料)。"
        ),
        "diar_step1": "2つのモデルのライセンスに同意(トークンと同じHFアカウントで)",
        "diar_step2": "アクセストークンを発行",
        "diar_step3": ".env にトークンを記述し、app.py を再起動",
        "diar_close": "閉じる",
        "diar_enable": "話者判別を有効にする",
        "speaker_count": "話者数(0 = 自動判定)",
        "transcribe_btn": "文字起こし開始",
        "transcribe_btn_processing": "処理中…",
        "transcribe_btn_disabled": "ファイルをアップロードしてください",
        "live_label": "ライブ文字起こし",
        "live_placeholder": "セグメントが生成されるとここに順次表示されます。",
        "downloads_label": "ダウンロード",
        "err_no_files": "ファイルを1つ以上アップロードしてください。",
        "warn_diar_unavailable": (
            "話者判別が設定されていません"
            "(HF_TOKEN 未設定 または pyannote 未インストール)。"
            "話者判別なしで処理を続行します。"
        ),
        "progress_done": "完了",
        "progress_error": "エラー",
        "progress_complete_label": "完了",
        "progress_all_complete": "全ファイルの処理が完了しました",
        "progress_extracting": "音声抽出中",
        "progress_diarize_running": "話者判別中...",
        "progress_diarize_complete": "話者判別完了",
        "progress_diarize_skipped": "話者判別をスキップ",
        "progress_transcribing": "文字起こし中...",
        "unit_segments": "セグメント",
    },
}

DEFAULT_LANG = "en"


def translate_progress(msg: str, lang: str) -> str:
    if lang == "en":
        return msg
    s = STRINGS[lang]
    if msg.startswith("Extracting audio:"):
        return msg.replace("Extracting audio:", s["progress_extracting"] + ":", 1)
    if msg.startswith("Running speaker diarization..."):
        return s["progress_diarize_running"]
    if msg.startswith("Diarization complete:"):
        return msg.replace(
            "Diarization complete:", s["progress_diarize_complete"] + ":", 1
        )
    if msg.startswith("Diarization skipped"):
        return msg.replace("Diarization skipped", s["progress_diarize_skipped"], 1)
    if msg.startswith("Transcribing..."):
        return s["progress_transcribing"]
    return msg


# ---------------------------------------------------------------------------
# Inference handler
# ---------------------------------------------------------------------------


def run(
    files,
    model_name: str,
    language: str,
    diarize_speakers: bool,
    num_speakers: float,
    ui_lang: str,
    progress=gr.Progress(),
):
    s = STRINGS.get(ui_lang, STRINGS[DEFAULT_LANG])

    if not files:
        raise gr.Error(s["err_no_files"])

    if isinstance(files, str):
        files = [files]

    if diarize_speakers and not is_diarization_available():
        gr.Warning(s["warn_diar_unavailable"])
        diarize_speakers = False

    lang = "" if language == "auto" else language
    num_spk = int(num_speakers) if num_speakers and num_speakers > 0 else None

    live_text = ""
    download_files: list[str] = []

    total = len(files)
    for idx, path in enumerate(files):
        name = Path(path).name
        progress(idx / total, desc=f"({idx + 1}/{total}) {name}")

        live_text += f"\n━━━━━━ {name} ({idx + 1}/{total}) ━━━━━━\n"
        yield (live_text, download_files)

        segments: list[Segment] = []

        try:
            live_text += f"  ▸ {s['progress_extracting']}: {name}\n"
            yield (live_text, download_files)
            audio_path = extract_audio(path, OUTPUT_DIR)

            turns: list[dict] = []
            if diarize_speakers:
                live_text += f"  ▸ {s['progress_diarize_running']}\n"
                base_text = live_text
                yield (live_text, download_files)

                # Run pyannote in a worker thread so we can stream hook
                # events (segmentation/embeddings/clustering progress) into
                # the live log while the blocking call runs.
                msg_q: queue.Queue = queue.Queue()
                result: dict = {}

                def _hook(step_name, step_artifact=None, file=None,
                          total=None, completed=None):
                    if total and completed is not None:
                        msg_q.put(f"{step_name}: {completed}/{total}")
                    else:
                        msg_q.put(str(step_name))

                def _worker():
                    try:
                        result["turns"] = diarize(
                            audio_path, num_speakers=num_spk, hook=_hook
                        )
                    except Exception as e:
                        result["error"] = e
                    finally:
                        msg_q.put(None)

                t = threading.Thread(target=_worker, daemon=True)
                t.start()

                done = False
                while not done:
                    try:
                        msg = msg_q.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if msg is None:
                        break
                    # Drain backlog, keeping only the latest message so we
                    # don't flood the UI when the hook fires rapidly.
                    latest = msg
                    while True:
                        try:
                            nxt = msg_q.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            done = True
                            break
                        latest = nxt
                    live_text = base_text + f"    · {latest}\n"
                    yield (live_text, download_files)
                t.join()

                live_text = base_text
                if "error" in result:
                    err = result["error"]
                    live_text += f"  ▸ {s['progress_diarize_skipped']} ({err})\n"
                    gr.Warning(f"{s['progress_diarize_skipped']}: {err}")
                else:
                    turns = result.get("turns", [])
                    speaker_set = sorted({t["speaker"] for t in turns})
                    live_text += (
                        f"  ▸ {s['progress_diarize_complete']}: "
                        f"{len(speaker_set)} ({', '.join(speaker_set)})\n"
                    )
                yield (live_text, download_files)

            live_text += f"  ▸ {s['progress_transcribing']}\n"
            yield (live_text, download_files)
            for seg in transcribe_segments(
                audio_path,
                model_name=model_name,
                language=lang or "ja",
            ):
                if turns:
                    seg.speaker = assign_speaker(seg.start, seg.end, turns)
                segments.append(seg)
                live_text += format_live_line(seg) + "\n"
                yield (live_text, download_files)
        except Exception as e:
            live_text += f"  ⚠ {s['progress_error']}: {e}\n"
            yield (live_text, download_files)
            continue

        stem = Path(path).stem
        txt_p = OUTPUT_DIR / f"{stem}.txt"
        srt_p = OUTPUT_DIR / f"{stem}.srt"
        ts_p = OUTPUT_DIR / f"{stem}.timestamped.txt"
        txt_p.write_text(format_plain(segments), encoding="utf-8")
        srt_p.write_text(format_srt(segments), encoding="utf-8")
        ts_p.write_text(format_timestamped(segments), encoding="utf-8")

        download_files.extend([str(txt_p), str(srt_p), str(ts_p)])

        live_text += f"  ✓ {s['progress_done']} ({len(segments)} {s['unit_segments']})\n"
        yield (live_text, download_files)

    progress(1.0, desc=s["progress_complete_label"])
    live_text += f"\n━━━━━━ {s['progress_all_complete']} ━━━━━━\n"
    yield (live_text, download_files)


# ---------------------------------------------------------------------------
# Diarization card (with modal popup for the setup guide)
# ---------------------------------------------------------------------------


def diarization_card_html(lang: str, available: bool) -> str:
    s = STRINGS[lang]
    dialog_id = "mjk-setup-dialog"
    if available:
        badge = (
            f'<span class="mjk-status ok">'
            f'<span class="mjk-status-dot"></span>{s["diar_ready_badge"]}</span>'
        )
        desc = s["diar_ready_desc"]
    else:
        badge = (
            f'<span class="mjk-status off">'
            f'<span class="mjk-status-dot"></span>{s["diar_off_badge"]}</span>'
        )
        desc = s["diar_off_desc"]

    return f"""
<div class="mjk-card">
  <div class="mjk-card-header">
    <h3 class="mjk-card-title">{s['diar_title']}</h3>
    {badge}
  </div>
  <p class="mjk-desc">{desc}</p>
  <button
    type="button"
    class="mjk-link-btn"
    onclick="document.getElementById('{dialog_id}').showModal()"
  >
    {s['diar_setup_summary']} →
  </button>
</div>

<dialog id="{dialog_id}" class="mjk-dialog">
  <div class="mjk-dialog-inner">
    <div class="mjk-dialog-header">
      <h3 class="mjk-dialog-title">{s['diar_setup_title']}</h3>
      <button
        type="button"
        class="mjk-dialog-close"
        onclick="document.getElementById('{dialog_id}').close()"
        aria-label="Close"
      >&times;</button>
    </div>
    <p class="mjk-dialog-desc">{s['diar_setup_intro']}</p>
    <ol class="mjk-steps">
      <li class="mjk-step">
        <span class="mjk-step-num">1</span>
        <div class="mjk-step-content">
          <div class="mjk-step-title">{s['diar_step1']}</div>
          <a href="https://hf.co/pyannote/speaker-diarization-3.1" target="_blank" rel="noopener">
            hf.co/pyannote/speaker-diarization-3.1
          </a>
          <a href="https://hf.co/pyannote/segmentation-3.0" target="_blank" rel="noopener">
            hf.co/pyannote/segmentation-3.0
          </a>
        </div>
      </li>
      <li class="mjk-step">
        <span class="mjk-step-num">2</span>
        <div class="mjk-step-content">
          <div class="mjk-step-title">{s['diar_step2']}</div>
          <a href="https://hf.co/settings/tokens" target="_blank" rel="noopener">
            hf.co/settings/tokens
          </a>
        </div>
      </li>
      <li class="mjk-step">
        <span class="mjk-step-num">3</span>
        <div class="mjk-step-content">
          <div class="mjk-step-title">{s['diar_step3']}</div>
          <code class="mjk-code">HF_TOKEN=hf_xxxx</code>
        </div>
      </li>
    </ol>
    <div class="mjk-dialog-footer">
      <button
        type="button"
        class="mjk-dialog-ok"
        onclick="document.getElementById('{dialog_id}').close()"
      >{s['diar_close']}</button>
    </div>
  </div>
</dialog>
""".strip()


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------


CUSTOM_CSS = """
footer { display: none !important; }

/* Suppress Gradio's transient pending / loading indicators that flash on
   component updates (e.g. when switching languages) and cause layout jank. */
.progress-text,
.progress-level,
.progress-bar,
.progress,
.generating,
.loader,
.wrap.generating,
.block > .progress-text,
.block > .generating,
.svelte-1ipelgc,
[data-testid="progress"],
[class*="toast-body"][class*="info"] { display: none !important; }
.block.generating::after,
.block.pending::after,
.block[class*="generating"]::after { display: none !important; content: none !important; }

/* Stable heights for text that changes on language switch so the layout
   doesn't shift while the update rolls in. */
.mjk-header-title h1 { min-height: 24px; }
.mjk-subtitle p { min-height: 16px; }

/* Accent palette (blue). The --mjk-green* aliases are kept because some
   rules below still reference them. */
:root {
  --mjk-accent: #3B82F6;
  --mjk-accent-dark: #2563EB;
  --mjk-accent-darker: #1E40AF;
  --mjk-accent-contrast: #FFFFFF;
  --mjk-green: var(--mjk-accent);
  --mjk-green-dark: var(--mjk-accent-dark);
  --mjk-green-darker: var(--mjk-accent-darker);
  --mjk-green-contrast: var(--mjk-accent-contrast);
}

/* Global */
html, body { height: 100%; }
.gradio-container {
  max-width: 1400px !important;
  padding: 10px 16px 12px !important;
}
.block.padded { padding: 8px !important; }
.form > .block { border-radius: 8px; }

/* Header */
.mjk-header-row {
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  margin: 0 !important;
  flex: 0 0 auto !important;
}
.mjk-header-title-col {
  flex: 1 1 auto !important;
  min-width: 0;
  padding: 0 !important;
  gap: 0 !important;
}
.mjk-header-title { padding: 0 !important; }
.mjk-header-title h1 {
  margin: 0 !important;
  font-size: 20px !important;
  letter-spacing: -0.02em !important;
  line-height: 1.15 !important;
}
.mjk-subtitle { padding: 0 !important; }
.mjk-subtitle p {
  margin: 0 !important;
  font-size: 11.5px !important;
  color: var(--body-text-color-subdued);
  line-height: 1.35;
}

/* Language switcher */
.mjk-lang-switcher {
  border: none !important;
  padding: 0 !important;
  margin: 0 !important;
  background: transparent !important;
  flex: 0 0 auto !important;
  align-self: center;
  width: auto !important;
  min-width: 0 !important;
}
.mjk-lang-switcher > .wrap.full,
.mjk-lang-switcher > .wrap {
  display: inline-flex !important;
  flex-direction: row !important;
  gap: 0 !important;
  padding: 3px !important;
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 999px !important;
  background: var(--background-fill-secondary) !important;
  width: auto !important;
}
.mjk-lang-switcher label {
  cursor: pointer;
  padding: 3px 12px !important;
  border-radius: 999px !important;
  color: var(--body-text-color-subdued) !important;
  font-size: 11px !important;
  font-weight: 600 !important;
  letter-spacing: 0.03em;
  margin: 0 !important;
  border: none !important;
  background: transparent !important;
  transition: background 0.12s, color 0.12s;
}
.mjk-lang-switcher label:has(input:checked) {
  background: var(--body-text-color) !important;
  color: var(--background-fill-primary) !important;
}
.mjk-lang-switcher input[type="radio"] { display: none !important; }

/* Main row fills the remaining viewport height.
   The small offset accounts for the header + page padding + gap. */
.mjk-main-row {
  min-height: calc(100vh - 110px) !important;
  align-items: stretch !important;
}

/* Columns — stretch to the row height, children distribute the space. */
.mjk-col-left,
.mjk-col-right {
  align-self: stretch !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 6px !important;
  min-height: 0 !important;
}

/* ---- Files dropzone: flex-grow to absorb spare space ---- */
.mjk-files {
  flex: 1 1 auto !important;
  display: flex !important;
  flex-direction: column !important;
  padding: 0 !important;
  min-height: 120px !important;
  border: 1.5px dashed rgba(59, 130, 246, 0.45) !important;
  background: rgba(59, 130, 246, 0.04) !important;
  transition: border-color 0.2s, background 0.2s, box-shadow 0.2s;
}
.mjk-files:hover {
  border-color: var(--mjk-green) !important;
  background: rgba(59, 130, 246, 0.09) !important;
}
.mjk-files.mjk-files-loaded {
  border-style: solid !important;
  border-color: var(--border-color-primary) !important;
  background: transparent !important;
  animation: none !important;
}
.mjk-files.mjk-files-loaded svg,
.mjk-files.mjk-files-loaded .upload-container,
.mjk-files.mjk-files-loaded .wrap { animation: none !important; }
.mjk-files.mjk-files-loaded svg { color: inherit !important; }

.mjk-files .block,
.mjk-files [data-testid="file-component"] {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  display: flex !important;
  flex-direction: column !important;
}
.mjk-files .wrap,
.mjk-files .upload-container,
.mjk-files .file-preview {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  padding: 10px !important;
  display: flex !important;
  flex-direction: column !important;
  justify-content: center !important;
  align-items: center !important;
}
/* Hide the small label-chip page icon — the upload arrow in the centre is
   enough and the chip icon overflows the dashed border. */
.mjk-files [data-testid="block-label"] {
  padding: 3px 8px !important;
  font-size: 11px !important;
}
.mjk-files [data-testid="block-label"] svg { display: none !important; }
/* Cap the centre upload icon's intrinsic size so it stays compact even
   when the dropzone grows on tall viewports. */
.mjk-files svg {
  height: 20px !important;
  width: 20px !important;
  max-height: 20px !important;
  max-width: 20px !important;
}
.mjk-files .icon-wrap,
.mjk-files .wrap > svg:first-child {
  width: 36px !important;
  height: 36px !important;
  max-width: 36px !important;
  max-height: 36px !important;
  margin: 0 auto 4px !important;
}
.mjk-files .or { font-size: 11px !important; }

/* ---- Attention animation on the dropzone (stops once files loaded) ---- */
@keyframes mjk-ring {
  0% {
    box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.45);
    border-color: rgba(59, 130, 246, 0.55);
  }
  70% {
    box-shadow: 0 0 0 10px rgba(59, 130, 246, 0);
    border-color: rgba(59, 130, 246, 0.35);
  }
  100% {
    box-shadow: 0 0 0 0 rgba(59, 130, 246, 0);
    border-color: rgba(59, 130, 246, 0.45);
  }
}
@keyframes mjk-float {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-4px); }
}
.mjk-files:not(.mjk-files-loaded) {
  animation: mjk-ring 2.4s ease-out infinite;
}
/* The centre upload icon: float + green accent to tie it to the glow. */
.mjk-files:not(.mjk-files-loaded) .wrap > svg:first-child,
.mjk-files:not(.mjk-files-loaded) .upload-container > svg:first-child,
.mjk-files:not(.mjk-files-loaded) .icon-wrap {
  animation: mjk-float 2.4s ease-in-out infinite;
  color: var(--mjk-green-dark) !important;
}
.mjk-files:not(.mjk-files-loaded) .icon-wrap svg,
.mjk-files:not(.mjk-files-loaded) .wrap svg {
  color: var(--mjk-green-dark) !important;
  stroke: var(--mjk-green-dark) !important;
}
@media (prefers-reduced-motion: reduce) {
  .mjk-files:not(.mjk-files-loaded),
  .mjk-files:not(.mjk-files-loaded) .wrap > svg:first-child,
  .mjk-files:not(.mjk-files-loaded) .upload-container > svg:first-child,
  .mjk-files:not(.mjk-files-loaded) .icon-wrap { animation: none !important; }
}

/* ---- Live transcript: flex-grow ---- */
.mjk-col-right > *:has(.mjk-live),
.mjk-col-right .mjk-live {
  flex: 1 1 auto !important;
  min-height: 120px !important;
  display: flex !important;
  flex-direction: column !important;
}
.mjk-col-right .mjk-live > .wrap,
.mjk-col-right .mjk-live > div,
.mjk-col-right .mjk-live label {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
.mjk-col-right .mjk-live textarea {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  max-height: none !important;
  height: auto !important;
}

/* Compact form fields */
.mjk-col-left label > span:first-child,
.mjk-col-left .block label > span {
  font-size: 11px !important;
  margin-bottom: 1px !important;
  line-height: 1.2 !important;
}
.mjk-col-left .info,
.mjk-col-left .block .info { display: none !important; }
.mjk-col-left > .form {
  flex: 0 0 auto !important;
  padding: 0 !important;
  background: transparent !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 2px !important;
}
.mjk-col-left .form > .block { padding: 3px 8px !important; }
.mjk-col-left input:not([type="checkbox"]),
.mjk-col-left select,
.mjk-col-left .wrap-inner,
.mjk-col-left .secondary-wrap {
  min-height: 28px !important;
  padding: 2px 8px !important;
  font-size: 12px !important;
}
.mjk-col-left .block { padding: 4px 8px !important; }
.mjk-col-left .block.padded { padding: 4px 8px !important; }
/* Fixed-size blocks (diarization card etc.) don't grow. */
.mjk-col-left > .block:not(.mjk-files) { flex: 0 0 auto !important; }

/* ---- Primary action button ---- */
button.mjk-action {
  flex: 0 0 auto !important;
  background: var(--mjk-green) !important;
  color: var(--mjk-green-contrast) !important;
  border: 1px solid var(--mjk-green-dark) !important;
  border-radius: 8px !important;
  padding: 10px 18px !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  letter-spacing: -0.005em !important;
  line-height: 1.3 !important;
  height: auto !important;
  min-height: 38px !important;
  width: 100% !important;
  margin-top: 2px !important;
  box-shadow:
    0 1px 2px rgba(30, 64, 175, 0.18),
    0 0 0 1px rgba(30, 64, 175, 0.05),
    inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
  transition: background 0.15s ease, transform 0.08s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
  cursor: pointer !important;
}
button.mjk-action:hover:not(:disabled) {
  background: var(--mjk-green-dark) !important;
  filter: brightness(1.03) !important;
  box-shadow:
    0 2px 6px rgba(30, 64, 175, 0.25),
    0 0 0 1px rgba(30, 64, 175, 0.08),
    inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
}
button.mjk-action:active:not(:disabled) {
  transform: translateY(1px) !important;
  filter: brightness(0.96) !important;
}
button.mjk-action:focus-visible {
  outline: 2px solid var(--mjk-green-dark) !important;
  outline-offset: 2px !important;
}
button.mjk-action:disabled,
button.mjk-action[disabled] {
  background: color-mix(in srgb, var(--body-text-color) 12%, transparent) !important;
  color: var(--body-text-color-subdued) !important;
  border-color: color-mix(in srgb, var(--body-text-color) 15%, transparent) !important;
  box-shadow: none !important;
  cursor: not-allowed !important;
  opacity: 1 !important;
  filter: none !important;
}

/* ---- Diarization card ---- */
.mjk-card {
  border: 1px solid var(--border-color-primary);
  border-radius: 10px;
  padding: 10px 14px;
  background: var(--background-fill-secondary);
}
.mjk-card-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
}
.mjk-card-title {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  color: var(--body-text-color);
  letter-spacing: -0.01em;
}
.mjk-status {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 10.5px;
  font-weight: 500;
  padding: 2px 8px;
  border-radius: 999px;
  line-height: 1.4;
}
.mjk-status.ok { color: var(--mjk-accent-dark); background: rgba(59, 130, 246, 0.12); }
.mjk-status.off {
  color: var(--body-text-color-subdued);
  background: var(--background-fill-primary);
  border: 1px solid var(--border-color-primary);
}
.mjk-status-dot { width: 5px; height: 5px; border-radius: 50%; background: currentColor; }
.mjk-desc {
  color: var(--body-text-color-subdued);
  font-size: 11.5px;
  margin: 0 0 6px 0;
  line-height: 1.5;
}
.mjk-link-btn {
  background: transparent;
  border: none;
  padding: 0;
  cursor: pointer;
  font-size: 11.5px;
  font-weight: 500;
  color: var(--body-text-color);
}
.mjk-link-btn:hover { opacity: 0.75; }

/* ---- Dialog (modal popup) ---- */
.mjk-dialog {
  padding: 0;
  border: 1px solid var(--border-color-primary);
  border-radius: 12px;
  background: var(--background-fill-primary);
  color: var(--body-text-color);
  max-width: 480px;
  width: 90vw;
  max-height: 85vh;
  box-shadow: 0 24px 48px -12px rgba(0, 0, 0, 0.25);
}
/* Center the native <dialog> on screen regardless of browser defaults. */
.mjk-dialog[open] {
  position: fixed;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  margin: 0;
}
.mjk-dialog::backdrop {
  background: rgba(0, 0, 0, 0.4);
  backdrop-filter: blur(2px);
}
.mjk-dialog-inner { padding: 20px; }
.mjk-dialog-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}
.mjk-dialog-title {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  color: var(--body-text-color);
}
.mjk-dialog-close {
  background: transparent;
  border: none;
  font-size: 22px;
  line-height: 1;
  cursor: pointer;
  color: var(--body-text-color-subdued);
  padding: 4px 8px;
  border-radius: 6px;
}
.mjk-dialog-close:hover { background: var(--background-fill-secondary); }
.mjk-dialog-desc {
  font-size: 12.5px;
  color: var(--body-text-color-subdued);
  margin: 0 0 14px 0;
  line-height: 1.55;
}
.mjk-dialog-footer { display: flex; justify-content: flex-end; margin-top: 16px; }
.mjk-dialog-ok {
  padding: 8px 16px;
  border-radius: 8px;
  background: var(--body-text-color);
  color: var(--background-fill-primary);
  border: none;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
}
.mjk-dialog-ok:hover { opacity: 0.9; }

.mjk-steps {
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.mjk-step { display: flex; gap: 10px; align-items: flex-start; }
.mjk-step-num {
  flex-shrink: 0;
  width: 20px; height: 20px;
  border-radius: 50%;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 10.5px; font-weight: 600;
  color: var(--body-text-color);
  margin-top: 1px;
}
.mjk-step-content { flex: 1; min-width: 0; font-size: 12.5px; }
.mjk-step-title { color: var(--body-text-color); margin-bottom: 1px; }
.mjk-step a {
  display: block;
  color: var(--link-text-color, #3b82f6);
  text-decoration: none;
  font-size: 12px;
  word-break: break-all;
  margin-top: 2px;
}
.mjk-step a:hover { text-decoration: underline; }
.mjk-code {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  color: var(--body-text-color);
}

"""


# ---------------------------------------------------------------------------
# JS: persistent translation of Gradio's built-in File component text
# ---------------------------------------------------------------------------


_FILE_TEXT_MAP = {
    "Drop File Here": {"en": "Drop Files Here", "ja": "ファイルをここにドロップ"},
    "Drop Files Here": {"en": "Drop Files Here", "ja": "ファイルをここにドロップ"},
    "or": {"en": "or", "ja": "または"},
    "Click to Upload": {"en": "Click to Upload", "ja": "クリックしてアップロード"},
    "ファイルをここにドロップ": {"en": "Drop Files Here", "ja": "ファイルをここにドロップ"},
    "ここにファイルをドロップ": {"en": "Drop Files Here", "ja": "ファイルをここにドロップ"},
    "ファイルをドロップ": {"en": "Drop Files Here", "ja": "ファイルをここにドロップ"},
    "または": {"en": "or", "ja": "または"},
    "クリックしてアップロード": {"en": "Click to Upload", "ja": "クリックしてアップロード"},
}


def _build_js_setup() -> str:
    map_json = json.dumps(_FILE_TEXT_MAP, ensure_ascii=False)
    return (
        "() => {\n"
        f"  const MAP = {map_json};\n"
        "  window.MJK_LANG = window.MJK_LANG || 'en';\n"
        "  const translateNode = (node) => {\n"
        "    const lang = window.MJK_LANG;\n"
        "    if (node.nodeType === 3) {\n"
        "      const raw = node.textContent;\n"
        "      const trimmed = raw.trim();\n"
        "      if (!trimmed) return;\n"
        "      const entry = MAP[trimmed];\n"
        "      if (!entry) return;\n"
        "      const target = entry[lang];\n"
        "      if (!target || target === trimmed) return;\n"
        "      node.textContent = raw.replace(trimmed, target);\n"
        "    } else if (node.nodeType === 1) {\n"
        "      for (const child of node.childNodes) translateNode(child);\n"
        "    }\n"
        "  };\n"
        "  window.mjkTranslateAll = (lang) => {\n"
        "    window.MJK_LANG = lang;\n"
        "    translateNode(document.body);\n"
        "    document.documentElement.setAttribute('data-lang', lang);\n"
        "  };\n"
        "  if (!window.MJK_OBSERVER) {\n"
        "    const obs = new MutationObserver(muts => {\n"
        "      for (const m of muts) {\n"
        "        m.addedNodes.forEach(translateNode);\n"
        "        if (m.type === 'characterData') translateNode(m.target);\n"
        "      }\n"
        "    });\n"
        "    obs.observe(document.body, {childList: true, subtree: true, characterData: true});\n"
        "    window.MJK_OBSERVER = obs;\n"
        "  }\n"
        "  window.mjkTranslateAll(window.MJK_LANG);\n"
        "}"
    )


JS_SETUP = _build_js_setup()
JS_LANG_SWITCH = (
    "(lang) => { if (window.mjkTranslateAll) window.mjkTranslateAll(lang); return lang; }"
)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


_DIAR_AVAIL = is_diarization_available()


def _apply_lang(lang: str):
    s = STRINGS.get(lang, STRINGS[DEFAULT_LANG])
    return (
        gr.update(value=s["subtitle"]),
        gr.update(label=s["files_label"]),
        gr.update(label=s["model_label"], info=s["model_info"]),
        gr.update(label=s["language_label"], value=lang),
        gr.update(value=diarization_card_html(lang, _DIAR_AVAIL)),
        gr.update(label=s["diar_enable"]),
        gr.update(label=s["speaker_count"]),
        gr.update(value=s["transcribe_btn"]),
        gr.update(label=s["live_label"], placeholder=s["live_placeholder"]),
        gr.update(label=s["downloads_label"]),
    )


def _on_files_change(files):
    has_files = bool(files) and (not isinstance(files, list) or len(files) > 0)
    return gr.update(interactive=has_files)


def _on_run_start(lang: str):
    s = STRINGS.get(lang, STRINGS[DEFAULT_LANG])
    return gr.update(value=s["transcribe_btn_processing"], interactive=False)


def _on_run_end(lang: str):
    s = STRINGS.get(lang, STRINGS[DEFAULT_LANG])
    return gr.update(value=s["transcribe_btn"], interactive=True)


with gr.Blocks(title="mojiokoshi", css=CUSTOM_CSS) as demo:
    _s0 = STRINGS[DEFAULT_LANG]

    with gr.Row(elem_classes=["mjk-header-row"]):
        with gr.Column(elem_classes=["mjk-header-title-col"]):
            gr.Markdown("# mojiokoshi", elem_classes=["mjk-header-title"])
            subtitle_md = gr.Markdown(_s0["subtitle"], elem_classes=["mjk-subtitle"])
        lang_radio = gr.Radio(
            choices=[("EN", "en"), ("JP", "ja")],
            value=DEFAULT_LANG,
            show_label=False,
            container=False,
            elem_classes=["mjk-lang-switcher"],
        )

    with gr.Row(elem_classes=["mjk-main-row"]):
        with gr.Column(scale=1, elem_classes=["mjk-col-left"]):
            files_input = gr.File(
                label=_s0["files_label"],
                file_count="multiple",
                file_types=[
                    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
                    ".mp3", ".wav", ".m4a", ".flac", ".aac",
                ],
                type="filepath",
                elem_classes=["mjk-files"],
            )
            model_dropdown = gr.Dropdown(
                choices=["tiny", "base", "small", "medium", "large-v3"],
                value="small",
                label=_s0["model_label"],
                info=_s0["model_info"],
            )
            language_dropdown = gr.Dropdown(
                choices=["ja", "en", "zh", "ko", "auto"],
                value=DEFAULT_LANG,
                label=_s0["language_label"],
            )
            diar_card = gr.HTML(diarization_card_html(DEFAULT_LANG, _DIAR_AVAIL))
            diarize_check = gr.Checkbox(
                label=_s0["diar_enable"],
                value=False,
                interactive=_DIAR_AVAIL,
            )
            num_speakers_input = gr.Number(
                label=_s0["speaker_count"],
                value=0,
                precision=0,
                minimum=0,
                maximum=20,
                interactive=_DIAR_AVAIL,
            )
            run_btn = gr.Button(
                _s0["transcribe_btn"],
                size="lg",
                interactive=False,
                elem_classes=["mjk-action"],
            )

        with gr.Column(scale=2, elem_classes=["mjk-col-right"]):
            live_box = gr.Textbox(
                label=_s0["live_label"],
                lines=6,
                max_lines=200,
                show_copy_button=True,
                autoscroll=True,
                placeholder=_s0["live_placeholder"],
                elem_classes=["mjk-live"],
            )
            files_output = gr.Files(label=_s0["downloads_label"])

    demo.load(fn=None, inputs=None, outputs=None, js=JS_SETUP)

    lang_radio.change(
        fn=_apply_lang,
        inputs=lang_radio,
        outputs=[
            subtitle_md,
            files_input,
            model_dropdown,
            language_dropdown,
            diar_card,
            diarize_check,
            num_speakers_input,
            run_btn,
            live_box,
            files_output,
        ],
        js=JS_LANG_SWITCH,
        show_progress="hidden",
        queue=False,
    )

    files_input.change(
        fn=_on_files_change,
        inputs=files_input,
        outputs=run_btn,
        js=(
            "(files) => {"
            " const el = document.querySelector('.mjk-files');"
            " if (el) el.classList.toggle('mjk-files-loaded', !!(files && files.length));"
            " return files;"
            "}"
        ),
    )

    run_btn.click(
        fn=_on_run_start,
        inputs=lang_radio,
        outputs=run_btn,
        queue=False,
        show_progress="hidden",
    ).then(
        fn=run,
        inputs=[
            files_input,
            model_dropdown,
            language_dropdown,
            diarize_check,
            num_speakers_input,
            lang_radio,
        ],
        outputs=[live_box, files_output],
        show_progress="minimal",
    ).then(
        fn=_on_run_end,
        inputs=lang_radio,
        outputs=run_btn,
        queue=False,
        show_progress="hidden",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7861"))
    demo.queue(max_size=10).launch(
        server_name=os.environ.get("HOST", "127.0.0.1"),
        server_port=port,
        inbrowser=True,
        max_file_size="2gb",
        show_error=True,
        show_api=False,
        favicon_path=str(Path(__file__).parent / "assets" / "favicon.svg"),
    )
