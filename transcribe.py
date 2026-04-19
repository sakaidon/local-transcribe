"""Core transcription library and CLI for mojiokoshi.

Pipeline:
  video/audio --(ffmpeg)--> WAV 16kHz mono --(faster-whisper)--> segments

Speaker diarization is optional and activates when pyannote.audio is
installed and the ``HF_TOKEN`` environment variable is set.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------


def extract_audio(
    video_path: str | Path,
    output_dir: str | Path,
    progress: Optional[Callable[[str], None]] = None,
) -> Path:
    """Extract a 16 kHz mono WAV track from any media file using FFmpeg."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video_path.stem}.wav"

    if progress:
        progress(f"Extracting audio: {video_path.name}")

    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")
    return audio_path


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Segment:
    """A transcribed chunk of speech."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None


# ---------------------------------------------------------------------------
# Transcription (faster-whisper)
# ---------------------------------------------------------------------------


_WHISPER_CACHE: dict[str, object] = {}


def get_whisper_model(model_name: str):
    """Lazily load and cache a faster-whisper model instance."""
    from faster_whisper import WhisperModel

    if model_name not in _WHISPER_CACHE:
        # device="auto" selects CUDA when available and falls back to CPU.
        # int8 is the most stable and fastest compute type on Apple Silicon.
        _WHISPER_CACHE[model_name] = WhisperModel(
            model_name,
            device="auto",
            compute_type="int8",
        )
    return _WHISPER_CACHE[model_name]


def transcribe_segments(
    audio_path: str | Path,
    model_name: str = "small",
    language: str = "ja",
) -> Iterator[Segment]:
    """Yield :class:`Segment` objects as faster-whisper produces them."""
    model = get_whisper_model(model_name)
    segments_gen, _info = model.transcribe(
        str(audio_path),
        language=language if language else None,
        beam_size=5,
        vad_filter=True,
    )
    for seg in segments_gen:
        yield Segment(
            start=float(seg.start),
            end=float(seg.end),
            text=seg.text.strip(),
        )


# ---------------------------------------------------------------------------
# Speaker diarization (pyannote.audio, optional)
# ---------------------------------------------------------------------------


_DIAR_PIPELINE = None


def is_diarization_available() -> bool:
    """Return True when both ``HF_TOKEN`` and ``pyannote.audio`` are ready."""
    if not os.environ.get("HF_TOKEN"):
        return False
    try:
        import pyannote.audio  # noqa: F401
        return True
    except ImportError:
        return False


def get_diarization_pipeline():
    """Lazily load the pyannote diarization pipeline."""
    global _DIAR_PIPELINE
    if _DIAR_PIPELINE is None:
        from pyannote.audio import Pipeline

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "Speaker diarization requires the HF_TOKEN environment variable. "
                "Create a token at https://hf.co/settings/tokens and accept the "
                "license at https://hf.co/pyannote/speaker-diarization-3.1."
            )

        # PyTorch 2.6 changed torch.load's default to weights_only=True, which
        # rejects pyannote's checkpoints because they reference several
        # pyannote-internal classes. Allowlisting each would be fragile, so we
        # temporarily restore the pre-2.6 behavior. Safe here because the
        # checkpoint comes from the official pyannote HF repo the user just
        # authenticated against.
        import torch

        _orig_load = torch.load

        def _load_trusted(*args, **kwargs):
            kwargs["weights_only"] = False
            return _orig_load(*args, **kwargs)

        torch.load = _load_trusted
        try:
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token,
            )
        finally:
            torch.load = _orig_load
        if pipeline is None:
            raise RuntimeError(
                "Failed to load pyannote/speaker-diarization-3.1. Make sure you "
                "accepted the model license at both "
                "https://hf.co/pyannote/speaker-diarization-3.1 and "
                "https://hf.co/pyannote/segmentation-3.0 using the account that "
                "owns HF_TOKEN."
            )
        _DIAR_PIPELINE = pipeline
    return _DIAR_PIPELINE


def diarize(
    audio_path: str | Path,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    hook: Optional[Callable] = None,
) -> list[dict]:
    """Run speaker diarization and return a list of speaker turns.

    ``hook`` is forwarded to pyannote's Pipeline; it's called throughout
    segmentation/embedding/clustering and is handy for progress reporting.
    """
    pipeline = get_diarization_pipeline()
    kwargs: dict = {}
    if num_speakers:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers:
            kwargs["min_speakers"] = min_speakers
        if max_speakers:
            kwargs["max_speakers"] = max_speakers
    if hook is not None:
        kwargs["hook"] = hook
    diarization = pipeline(str(audio_path), **kwargs)
    return [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]


def assign_speaker(seg_start: float, seg_end: float, turns: list[dict]) -> Optional[str]:
    """Pick the speaker whose turn overlaps the segment most."""
    if not turns:
        return None
    best_speaker = None
    best_overlap = 0.0
    for t in turns:
        overlap = max(0.0, min(seg_end, t["end"]) - max(seg_start, t["start"]))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = t["speaker"]
    return best_speaker


# ---------------------------------------------------------------------------
# High level streaming API
# ---------------------------------------------------------------------------


def transcribe_video_stream(
    video_path: str | Path,
    output_dir: str | Path,
    model_name: str = "small",
    language: str = "ja",
    diarize_speakers: bool = False,
    num_speakers: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Iterator[Segment]:
    """Extract audio, optionally diarize, then yield transcribed segments.

    Callers may consume the iterator to drive live UI updates.
    """
    audio_path = extract_audio(video_path, output_dir, progress=progress)

    turns: list[dict] = []
    if diarize_speakers:
        if progress:
            progress("Running speaker diarization...")
        try:
            turns = diarize(audio_path, num_speakers=num_speakers)
            if progress:
                speaker_set = sorted({t["speaker"] for t in turns})
                progress(
                    f"Diarization complete: {len(speaker_set)} speaker(s): "
                    f"{', '.join(speaker_set)}"
                )
        except Exception as e:
            if progress:
                progress(f"Diarization skipped ({e})")

    if progress:
        progress("Transcribing...")
    for seg in transcribe_segments(
        audio_path, model_name=model_name, language=language
    ):
        if turns:
            seg.speaker = assign_speaker(seg.start, seg.end, turns)
        yield seg


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------


def _fmt_srt_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    ms = int((t - int(t)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_mmss(t: float) -> str:
    m = int(t // 60)
    s = int(t % 60)
    return f"{m:02d}:{s:02d}"


def format_srt(segments: list[Segment]) -> str:
    """Render segments as a SubRip (SRT) subtitle file."""
    out: list[str] = []
    for i, seg in enumerate(segments, 1):
        text = f"[{seg.speaker}] {seg.text}" if seg.speaker else seg.text
        out.append(str(i))
        out.append(f"{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(seg.end)}")
        out.append(text)
        out.append("")
    return "\n".join(out)


def format_timestamped(segments: list[Segment]) -> str:
    """Render segments as ``[MM:SS] [SPEAKER] text`` lines."""
    out = []
    for seg in segments:
        prefix = f"[{_fmt_mmss(seg.start)}]"
        if seg.speaker:
            prefix += f" [{seg.speaker}]"
        out.append(f"{prefix} {seg.text}")
    return "\n".join(out)


def format_plain(segments: list[Segment]) -> str:
    """Render a readable transcript; groups consecutive turns by speaker."""
    if not segments:
        return ""
    has_speaker = any(s.speaker for s in segments)
    if not has_speaker:
        return "".join(s.text for s in segments).strip()

    out: list[str] = []
    current_speaker: Optional[str] = None
    buf: list[str] = []
    for seg in segments:
        if seg.speaker != current_speaker:
            if buf:
                out.append("".join(buf))
                buf = []
            current_speaker = seg.speaker
            spk_label = seg.speaker if seg.speaker else "UNKNOWN"
            out.append(f"\n[{spk_label}]")
        buf.append(seg.text)
    if buf:
        out.append("".join(buf))
    return "\n".join(out).strip()


def format_live_line(seg: Segment) -> str:
    """Single-line representation used for UI streaming."""
    prefix = f"[{_fmt_mmss(seg.start)}]"
    if seg.speaker:
        prefix += f" [{seg.speaker}]"
    return f"{prefix} {seg.text}"


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Transcribe video/audio files with faster-whisper.",
    )
    parser.add_argument("inputs", nargs="+", help="one or more media files")
    parser.add_argument("-o", "--output-dir", default="outputs")
    parser.add_argument(
        "-m", "--model", default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
    )
    parser.add_argument("-l", "--language", default="ja",
                        help="ISO language code; empty string for auto-detect")
    parser.add_argument("--diarize", action="store_true",
                        help="enable speaker diarization (requires HF_TOKEN)")
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="force a specific number of speakers")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in args.inputs:
        print(f"\n=== {path} ===")
        segments: list[Segment] = []
        for seg in transcribe_video_stream(
            path,
            output_dir=out_dir,
            model_name=args.model,
            language=args.language,
            diarize_speakers=args.diarize,
            num_speakers=args.num_speakers,
            progress=lambda m: print(f"[info] {m}"),
        ):
            print(format_live_line(seg))
            segments.append(seg)

        stem = Path(path).stem
        (out_dir / f"{stem}.txt").write_text(format_plain(segments), encoding="utf-8")
        (out_dir / f"{stem}.srt").write_text(format_srt(segments), encoding="utf-8")
        (out_dir / f"{stem}.timestamped.txt").write_text(
            format_timestamped(segments), encoding="utf-8"
        )
        print(f"Wrote: {out_dir / (stem + '.txt')}")


if __name__ == "__main__":
    _main()
