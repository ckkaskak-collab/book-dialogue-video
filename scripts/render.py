"""Render the book dialogue series from an editorial cue sheet."""
import argparse
import bisect
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FPS = 30
POSES = {"reader": {"write": 0, "ask": 1}, "book": {"open": 2, "point": 3}}
cv2.setNumThreads(3)


def display_text(text):
    text = text.translate(str.maketrans({"?": "？", "!": "！"}))
    return "".join(c for c in text if c in "*？！" or not unicodedata.category(c).startswith("P")).strip()


def load_cues(path, audio):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cues = data["cues"]
    if not cues:
        raise ValueError("至少需要一条对白")
    starts = []
    elapsed = 0.0
    previous = None
    timed = "start" in cues[0]
    if audio and not timed:
        raise ValueError("配音模式需要实际字幕起点 start")
    for index, cue in enumerate(cues):
        role = cue["role"]
        if role not in POSES or not isinstance(cue["rows"], list) or not 1 <= len(cue["rows"]) <= 2:
            raise ValueError(f"第 {index+1} 屏需指定角色和一至两行字幕")
        rows = [display_text(row) for row in cue["rows"]]
        visible = [row.replace("*", "") for row in rows]
        if any(not text for text in visible):
            raise ValueError(f"第 {index+1} 屏出现空行")
        cue["rows"] = rows
        default = "ask" if role == "reader" else "open"
        if previous and previous["role"] == role:
            default = previous["pose"]
        cue.setdefault("pose", default)
        if cue["pose"] not in POSES[role]:
            raise ValueError(f"第 {index+1} 屏姿势与角色不符")
        if timed != ("start" in cue):
            raise ValueError("同一条时间线应统一使用实际起点或自动估时")
        start = round(float(cue["start"] if timed else elapsed) * FPS)
        if (index == 0 and start != 0) or (starts and start <= starts[-1]):
            raise ValueError("第一屏从 0 秒开始，各屏起点需严格递增")
        starts.append(start)
        elapsed += max(1.05, sum(map(len, visible)) / 4.8 + 0.25)
        previous = cue
    if audio:
        length = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                          "-show_entries", "stream=duration", "-of", "csv=p=0", str(audio)], text=True).strip()
        if not length or length == "N/A":
            raise ValueError("请将配音解码为 WAV 再读取时长")
        duration = float(length)
    else:
        duration = float(data["duration"] if timed else elapsed)
    frames = math.ceil(duration * FPS - 1e-6)
    if starts[-1] >= frames:
        raise ValueError("末条字幕起点超出成片时长")
    return cues, starts, frames


def load_art():
    sheet = Image.open(ASSETS / "cast.png").convert("RGBA")
    sprites = []
    for j in range(4):
        col, row = j % 2, j // 2
        cell = sheet.crop((col*627, row*627, (col+1)*627, (row+1)*627))
        cell = cell.crop(cell.getchannel("A").point(lambda x: 255 if x > 22 else 0).getbbox())
        height = 736 if j < 2 else 819
        cell = cell.resize((round(cell.width*height/cell.height), height), Image.Resampling.LANCZOS)
        img = np.array(cell)
        img[:, :, :3] = img[:, :, :3].astype(np.float32) * (img[:, :, 3:4] / 255)
        sprites.append(img)
    motion = {}
    for role, prefix in [("reader", "w"), ("book", "b")]:
        track = np.load(ASSETS / (prefix + "-motion.npy"))[:, :2]
        motion[role] = 3 * (cv2.GaussianBlur(track, (1, 5), .85) - track.mean(axis=0))
    bg = Image.open(ASSETS / "paper.png").convert("RGB").resize((1920, 1080), Image.Resampling.BICUBIC)
    return sprites, motion, Image.blend(bg, Image.new("RGB", bg.size, "#f6f0e6"), .65)


def subtitle_line(text, font):
    width = math.ceil(font.getlength(text.replace("*", ""))) + 45
    layer = Image.new("RGBA", (width, 180))
    pen = ImageDraw.Draw(layer)
    x = 14
    for index, run in enumerate(text.split("*")):
        pen.text((x, 3), run, font=font, fill=("#24211e", "#cf651c")[index % 2], anchor="lt")
        x += font.getlength(run)
    ink = layer.crop(layer.getbbox())
    ink = ink.resize((max(1, round(ink.width*.735)), ink.height), Image.Resampling.LANCZOS)
    if ink.width > 995:
        raise ValueError(f"字幕过宽，请按意群拆行或另起一屏：{text}")
    return ink.transform((ink.width+18, ink.height), Image.Transform.AFFINE,
                         (1, .11, -.11*ink.height, 0, 1, 0), Image.Resampling.BICUBIC)


def eased(t):
    t = min(1, max(0, t))
    return t*t*(3-2*t)


def paint_actor(frame, role, img, path, f, scale):
    t = f % (2*len(path)-2)
    dx, dy = path[min(t, 2*len(path)-2-t)]
    reader = role == "reader"
    center = 427 if reader else 1480
    ax, ay = (-125, 1145) if reader else (2030, -80)
    def xx(n):
        return round(ax + (n-ax)*scale)
    def yy(n):
        return round(ay + (n-ay)*scale)
    if not reader:
        cv2.ellipse(frame, (xx(1484+dx), yy(965+dy)), (max(1, round(191*scale)), max(1, round(16*scale))),
                    0, 0, 360, (215, 202, 184), -1, cv2.LINE_AA)
    x = xx(center-img.shape[1]/2+dx)
    y = yy(970-img.shape[0]+dy)
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(1920, x+img.shape[1]), min(1080, y+img.shape[0])
    if left >= right or top >= bottom:
        return
    fg = img[top-y:bottom-y, left-x:right-x]
    roi = frame[top:bottom, left:right]
    roi[:] = fg[:, :, :3] + (roi.astype(np.uint16)*(255-fg[:, :, 3:4])//255).astype(np.uint8)


def render(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cues, starts, count = load_cues(args.timeline, args.audio)
    sprites, motion, bg = load_art()
    paper = np.array(bg)
    font = ImageFont.truetype(str(args.font), 121)
    font.set_variation_by_axes([800])

    @lru_cache(maxsize=10)
    def lines(i):
        return [subtitle_line(text, font) for text in cues[i]["rows"]]

    @lru_cache(maxsize=12)
    def plate(i, age=8):
        canvas = bg.copy()
        rows = lines(i)
        cx = 1260 if cues[i]["role"] == "reader" else 593
        y = round(482-(sum(row.height for row in rows)+9*(len(rows)-1))/2)
        short = len(rows) == 1 and len(cues[i]["rows"][0].replace("*", "")) <= 5
        for n, row in enumerate(rows):
            t = min(1, max(0, (age+1-n*2)/(4 if short else 6)))
            if t:
                ease = 1-(1-t)**2
                scale = .955+.045*ease
                art = row if t == 1 else row.resize((round(row.width*scale), round(row.height*scale)), Image.Resampling.LANCZOS)
                mask = art.getchannel("A")
                if t < 1:
                    mask = mask.point(lambda v: round(v*(1-(1-t)**1.7)))
                canvas.paste(art, (cx-art.width//2, y+round((1-ease)*32+(row.height-art.height)/2)), mask)
            y += row.height+9
        return np.asarray(canvas)

    def actor(frame, i, f, scale=1):
        cue = cues[i]
        role = cue["role"]
        paint_actor(frame, role, sprites[POSES[role][cue["pose"]]], motion[role], f, scale)

    switches = {}
    for i in range(1, len(cues)):
        if cues[i]["role"] == cues[i-1]["role"]:
            continue
        boundary = starts[i]
        before = min(4, (boundary-starts[i-1])//2)
        after = min(5, ((starts[i+1] if i+1<len(starts) else count)-boundary-1)//2)
        for f in range(boundary-before, boundary+after+1):
            switches[f] = i, (f-boundary+before)/max(1, before+after)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "render.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1920x1080", "-r", str(FPS), "-i", "pipe:0"]
        if args.audio:
            cmd += ["-i", str(args.audio), "-map", "0:v", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(stage)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for f in range(count):
                    i = bisect.bisect_right(starts, f)-1
                    frame = plate(i, min(8, f-starts[i])).copy()
                    if f in switches:
                        k, t = switches[f]
                        if f < starts[k]:
                            fade = eased((t-.12)/.41)
                            frame = cv2.addWeighted(plate(k-1), 1-fade, paper, fade, 0)
                        e = eased(t)
                        actor(frame, k-1, f, 1-.96*e)
                        actor(frame, k, f, .04+.96*e)
                    else:
                        actor(frame, i, f)
                    enc.stdin.write(frame.tobytes())
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError("FFmpeg 渲染失败")
        os.link(stage, args.output)
    print(f"{args.output}  {count} frames / {count/FPS:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--font", type=Path, default=ASSETS / "fonts" / "NotoSerifSC-VF.ttf")
    render(parser.parse_args())
