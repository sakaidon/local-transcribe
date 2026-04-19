**English** | [日本語](README.ja.md)

# mojiokoshi

Local-first video and audio transcription powered by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) with optional
speaker diarization via [pyannote.audio](https://github.com/pyannote/pyannote-audio).

Ships with both a Gradio web UI and a command line interface. Everything runs
on your machine: no audio data leaves the host.

## Features

- Batch upload and transcribe multiple files in one run
- Segment-by-segment streaming output in the web UI
- Optional speaker diarization (`SPEAKER_00`, `SPEAKER_01`, ...)
- Three output formats per file: plain text, timestamped text, and SRT
- Bilingual UI (English / Japanese) — toggle from the header
- Single system dependency on FFmpeg; everything else is Python

## Requirements

- Python 3.9 or later
- [FFmpeg](https://ffmpeg.org/) available on `PATH`

```bash
# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt install ffmpeg
```

## Installation

```bash
git clone https://github.com/sakaidon/local-transcribe.git
cd local-transcribe

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Whisper models are downloaded lazily on first use (`tiny` ≈ 75 MB,
`large-v3` ≈ 3 GB) and cached under `~/.cache/huggingface/hub`.

### Configuration (`.env`)

Copy the template and edit it if you want to enable speaker diarization or
override the host/port:

```bash
cp .env.sample .env
```

Values in `.env` are loaded automatically by `app.py` at startup. Existing
shell environment variables take precedence, so you can also set them with
`export` instead.

## Usage

### Web UI

```bash
python app.py
```

Opens http://127.0.0.1:7861 in your browser. Drop files, choose a model and
language, then click **Transcribe**. Use the **EN / JP** toggle in the
header to switch the interface language.

Environment variables:

| Variable   | Default     | Description                           |
| ---------- | ----------- | ------------------------------------- |
| `PORT`     | `7861`      | Port for the Gradio server            |
| `HOST`     | `127.0.0.1` | Bind address (use `0.0.0.0` for LAN)  |
| `HF_TOKEN` | _(unset)_   | HuggingFace token for diarization     |

### Command line

```bash
python transcribe.py path/to/video.mp4
python transcribe.py clip1.mp4 clip2.mp4 -m medium -l ja
python transcribe.py meeting.m4a --diarize --num-speakers 3
```

Options:

| Flag                      | Description                                                     | Default   |
| ------------------------- | --------------------------------------------------------------- | --------- |
| `-o`, `--output-dir DIR`  | Directory for output files                                      | `outputs` |
| `-m`, `--model NAME`      | `tiny` / `base` / `small` / `medium` / `large-v3`               | `small`   |
| `-l`, `--language CODE`   | ISO language code (e.g. `ja`, `en`); empty string = auto-detect | `ja`      |
| `--diarize`               | Enable speaker diarization (requires `HF_TOKEN`)                | off       |
| `--num-speakers N`        | Force a specific number of speakers                             | auto      |

## Speaker diarization (optional)

Diarization uses
[`pyannote/speaker-diarization-3.1`](https://hf.co/pyannote/speaker-diarization-3.1).
The model is free and runs locally; HuggingFace is used only to verify that
you have accepted its license.

1. Create a HuggingFace account at https://huggingface.co/join
2. Accept the licenses for both models (with the same account as the token):
   - https://hf.co/pyannote/speaker-diarization-3.1
   - https://hf.co/pyannote/segmentation-3.0
3. Create an access token at https://hf.co/settings/tokens
4. Add it to `.env` (copied from `.env.sample`) and restart `app.py`:

   ```env
   HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"
   ```

The checkbox in the web UI becomes interactive once `HF_TOKEN` is set.

## Output

Each input file produces the following artifacts in `outputs/`:

| File                      | Contents                                             |
| ------------------------- | ---------------------------------------------------- |
| `<name>.wav`              | 16 kHz mono audio extracted from the source          |
| `<name>.txt`              | Plain transcript (grouped by speaker when available) |
| `<name>.timestamped.txt`  | `[MM:SS] [SPEAKER_00] text` per segment              |
| `<name>.srt`              | Standard SubRip subtitle file                        |

## Model comparison

| Model      | Size    | Relative speed | Accuracy |
| ---------- | ------- | -------------- | -------- |
| `tiny`     | ~75 MB  | Fastest        | Basic    |
| `base`     | ~140 MB | Fast           | Fair     |
| `small`    | ~460 MB | Balanced       | Good     |
| `medium`   | ~1.5 GB | Slow           | Better   |
| `large-v3` | ~3 GB   | Slowest        | Best     |

## Project layout

```
local-transcribe/
├── app.py              # Gradio web UI
├── transcribe.py       # Core library and CLI
├── requirements.txt
├── .env.sample         # Copy to .env and edit
├── README.md
├── README.ja.md
├── LICENSE
└── outputs/            # Generated at runtime (gitignored)
```

## Troubleshooting

**Browser shows `Connection errored out. Failed to fetch`.**
Hard-reload the page or open it in a private window. Stale frontend assets
from an older server session can cause this.

**Speaker diarization checkbox is disabled.**
Set `HF_TOKEN` and make sure you have accepted the model license.

**Transcription is very slow.**
Switch to `tiny` or `base`. Large models are CPU-bound unless a compatible
GPU is available.

## License

Released under the [MIT License](LICENSE).

This project depends on other open-source software with their own licenses:

- `faster-whisper` (MIT)
- `openai-whisper` model weights (MIT)
- `pyannote.audio` and `pyannote/speaker-diarization-3.1` (custom research
  license — review before commercial use)
- `gradio` (Apache-2.0)

## Contributing

Issues and pull requests are welcome. Please open an issue first for
significant changes so we can discuss the approach.
