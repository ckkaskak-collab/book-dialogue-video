param([string]$ModelDir)
$ErrorActionPreference = 'Stop'
$runtime = Join-Path $env:LOCALAPPDATA 'book-dialogue-video\py312'
$python = Join-Path $runtime 'Scripts\python.exe'
function Check-Step($label) {
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE)" }
}
if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue) -or !(Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    throw 'Install FFmpeg with winget install --id Gyan.FFmpeg -e, then open a new terminal.'
}
if (!(Test-Path -LiteralPath $python)) {
    & py -3.12 -m venv $runtime
    Check-Step 'Create Python 3.12 environment'
}
& $python -m pip install 'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cpu
Check-Step 'CPU PyTorch'
& $python -m pip install 'qwen-tts==0.1.1' 'transformers==4.57.3' 'pillow==13.0.0' 'opencv-python-headless==4.14.0.94' soundfile
Check-Step 'Voice and video dependencies'
if ($ModelDir) {
    $env:QWEN_TTS_MODEL_DIR = (Resolve-Path -LiteralPath $ModelDir).Path
    if (!(Test-Path -LiteralPath (Join-Path $env:QWEN_TTS_MODEL_DIR 'speech_tokenizer/model.safetensors'))) {
        throw 'ModelDir must include the model and speech_tokenizer.'
    }
    Write-Output 'Pass --model with this directory to voice.py in future sessions.'
} else {
    & $python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-Base', revision='5d83992436eae1d760afd27aff78a71d676296fc')"
    Check-Step 'Download model'
}
Write-Output "Ready. Python: $python"
