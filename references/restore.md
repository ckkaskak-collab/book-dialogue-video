# 安装与配音

在新电脑上，用有权访问此私有仓库的 GitHub 账号克隆到 Codex skills 目录。以下使用 Windows 默认位置。

```powershell
$skillDir = Join-Path $env:USERPROFILE '.codex\skills\book-dialogue-video'
git clone https://github.com/ckkaskak-collab/book-dialogue-video.git $skillDir
Set-Location -LiteralPath $skillDir
```

打开新的 Codex 对话即可调用「女读者与绿皮书」。下文命令均从仓库根目录运行。

## 角色原声与节奏样片

| 角色 | 音色参考 | 千问角色参数 |
| --- | --- | --- |
| 女读者 · 团子3.0 | [reader.mp3](../assets/voices/reader.mp3) · 用户提供的「团子3.0」录音 | `assets/voices/reader.safetensors` |
| 绿皮书 · 机灵小伙 | [book.mp3](../assets/voices/book.mp3) · [来源 voice_151](https://resource.sud.tech/audio/ai-voice/151.mp3) | `assets/voices/book.safetensors` |

每份千问参数包含该角色的声纹、参考语音编码和参考台词。播放原声无需安装模型。可播放[原版节奏样片](rhythm/dialogue.wav)对照语速和换人停顿，也可用配套的[字幕时间线](rhythm/cues.json)复现这段样片。制作新稿时按该集配音重新定时。

## 安装 Windows 运行环境

准备 Python 3.12（含 `py` 启动器）以及 PATH 可见的 FFmpeg、ffprobe。缺少时可用 `winget install --id Python.Python.3.12 -e` 和 `winget install --id Gyan.FFmpeg -e` 安装，再打开新终端。运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\restore.ps1
$python = "$env:LOCALAPPDATA\book-dialogue-video\py312\Scripts\python.exe"
```

脚本准备独立 CPU 环境并下载固定版本的千问 0.6B Base（含语音分词器，约 2.52 GB）。此后可离线配音。已有完整模型时，给安装脚本加 `-ModelDir "模型文件夹"` 跳过下载，并在生成时传入 `--model "模型文件夹"`。也可以给当前终端设置 `QWEN_TTS_MODEL_DIR`。模型目录中应同时有 `model.safetensors` 和 `speech_tokenizer/model.safetensors`。

## 配新台词

```powershell
& $python .\scripts\voice.py reader "等等，这有区别吗？" .\本集\女读者01.wav
& $python .\scripts\voice.py book "区别大了。" .\本集\绿皮书02.wav
```

一次输入一小段完整发言。较长段落在意思完整处拆开，逐段听校末字、重音和换气，再按剧本排成单轨，用实际发声起点对齐字幕。脚本默认做 `1.15` 倍不变调提速（FFmpeg `atempo`）并紧裁首尾死静音（保留自然前气口与尾音），如需原速或微调可传入 `--speed 1.0`（或其它 0.5～2.0 倍率）及 `--no-trim`。输出为单声道 PCM WAV。可用包内的音频与字幕时间线渲染示例视频。

```powershell
& $python .\scripts\render.py .\references\rhythm\cues.json .\节奏核对.mp4 --audio .\references\rhythm\dialogue.wav
```
