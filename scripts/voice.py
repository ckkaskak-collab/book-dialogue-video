"""Generate one short role turn with the series' saved Qwen voice prompt."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "voices"
MODEL = "Qwen3-TTS-12Hz-0.6B-Base"
REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"
DEFAULT_SPEED = 1.15


def tight_trim(samples, rate, thresh=0.010):
    """Trim dead silence while keeping natural lead-in (15ms) and tail (55ms)."""
    import numpy as np

    active = np.where(np.abs(samples) > thresh)[0]
    if not active.size:
        return samples
    start = max(0, int(active[0]) - int(0.015 * rate))
    end = min(len(samples), int(active[-1]) + int(0.055 * rate))
    out = samples[start:end].copy()
    fade = min(int(0.006 * rate), len(out) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=out.dtype)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def apply_tempo(samples, rate, speed):
    """Apply pitch-preserving tempo adjustment via FFmpeg atempo."""
    import numpy as np
    import soundfile as sf

    if abs(speed - 1.0) < 1e-3:
        return samples
    with TemporaryDirectory() as tmp:
        raw_wav = Path(tmp) / "raw.wav"
        fast_wav = Path(tmp) / "fast.wav"
        sf.write(str(raw_wav), samples, rate, format="WAV", subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_wav),
                "-filter:a", f"atempo={speed:.4f}",
                "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le",
                str(fast_wav),
            ],
            check=True,
        )
        out, _ = sf.read(str(fast_wav), dtype="float32")
    return np.asarray(out, dtype=np.float32).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("reader", "book"))
    parser.add_argument("text", help="One spoken turn, including punctuation")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=os.environ.get("QWEN_TTS_MODEL_DIR"))
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help="Pitch-preserving tempo factor (0.5-2.0, default 1.15)")
    parser.add_argument("--no-trim", action="store_true",
                        help="Keep raw leading/trailing silence without tight trim")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or not args.text.strip():
        parser.error("Supply spoken text and a .wav output path")
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0")
    if args.output.exists():
        parser.error("Output already exists")

    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    from safetensors import safe_open

    folder = args.model or snapshot_download(
        "Qwen/" + MODEL, revision=REVISION, local_files_only=True
    )
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(49)
    model = Qwen3TTSModel.from_pretrained(
        str(folder), device_map="cpu", dtype=torch.float32,
        attn_implementation="sdpa", local_files_only=True
    )
    with safe_open(str(ASSETS / (args.role + ".safetensors")), framework="pt") as f:
        prompt = VoiceClonePromptItem(
            ref_code=f.get_tensor("ref_code"), ref_spk_embedding=f.get_tensor("ref_spk_embedding"),
            ref_text=f.metadata()["ref_text"], x_vector_only_mode=False, icl_mode=True
        )
    audio, rate = model.generate_voice_clone(
        text=args.text, language="Chinese", voice_clone_prompt=[prompt],
        non_streaming_mode=True, max_new_tokens=240, temperature=.82, top_k=42
    )
    samples = np.asarray(audio[0], dtype=np.float32).reshape(-1)
    if not samples.size or not np.isfinite(samples).all() or np.max(np.abs(samples)) < .005:
        raise ValueError("Empty or invalid generated audio")
    samples = apply_tempo(samples, rate, args.speed)
    if not args.no_trim:
        samples = tight_trim(samples, rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        sf.write(output, samples, rate, format="WAV", subtype="PCM_16")
    print(f"{args.output} ({len(samples) / rate:.2f}s)")


if __name__ == "__main__":
    main()
