"""Generate one short role turn with the series' saved Qwen voice prompt."""
import argparse
import os
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "voices"
MODEL = "Qwen3-TTS-12Hz-0.6B-Base"
REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("reader", "book"))
    parser.add_argument("text", help="One spoken turn, including punctuation")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=os.environ.get("QWEN_TTS_MODEL_DIR"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or not args.text.strip():
        parser.error("Supply spoken text and a .wav output path")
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
    samples = np.asarray(audio[0]).reshape(-1)
    if not samples.size or not np.isfinite(samples).all() or np.max(np.abs(samples)) < .005:
        raise ValueError("Empty or invalid generated audio")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        sf.write(output, samples, rate, format="WAV", subtype="PCM_16")
    print(f"{args.output} ({len(samples) / rate:.2f}s)")


if __name__ == "__main__":
    main()
