#!/usr/bin/env python3
"""Assemble WAN 2.2 scene clips into a vertical 30-second, 30-FPS Roblox short."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CAPTIONS = [
    ("I grew up in a small town.", "small town"),
    ("They thought I was too small.", "too small"),
    ("But I dreamed of the biggest stage.", "biggest stage"),
    ("The world finally noticed my talent.", "noticed"),
    ("Barcelona became my kingdom.", "my kingdom"),
    ("Together, we reached the top.", "the top"),
    ("Then I left the kingdom I knew.", "left"),
    ("Paris called. A new throne.", "Paris"),
    ("Pain tested everything I had.", "tested"),
    ("But my heart never left home.", "home"),
]

def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)

def ass_time(seconds: float) -> str:
    total_cs = round(seconds * 100)
    hours = total_cs // 360000
    minutes = (total_cs // 6000) % 60
    secs = (total_cs // 100) % 60
    centis = total_cs % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"

def write_ass(path: Path) -> None:
    header = """[Script Info]
Title: The Kingdom I Left - Roblox football story
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,38,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,42,42,235,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for i, (caption, highlight) in enumerate(CAPTIONS):
        start = i * 3.125
        end = (i + 1) * 3.125
        if highlight in caption:
            marked = caption.replace(
                highlight,
                r"{\c&H0000FFFF&}" + highlight + r"{\c&H00FFFFFF&}",
                1,
            )
        else:
            marked = caption
        lines.append(
            f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{marked}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")

def main() -> int:
    root = Path.cwd()
    scenes_dir = root / "rendered" / "scenes"
    work_dir = root / "output" / "processed"
    final_dir = root / "output" / "final"
    work_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    source_clips = [scenes_dir / f"scene_{i:02d}.avi" for i in range(1, 11)]
    missing = [p.name for p in source_clips if not p.exists() or p.stat().st_size < 1024]
    if missing:
        (final_dir / "missing_scenes.txt").write_text("\n".join(missing), encoding="utf-8")
        print("Missing WAN scene checkpoints: " + ", ".join(missing), file=sys.stderr)
        return 2

    for i, source in enumerate(source_clips, start=1):
        output = work_dir / f"scene_{i:02d}_30fps.mp4"
        if output.exists() and output.stat().st_size > 1024:
            print(f"[checkpoint] Keeping processed scene {i:02d}.")
            continue
        # Motion-compensated interpolation is performed at native render size;
        # the result is then enlarged to the reference video's 720x1280 portrait canvas.
        vf = (
            "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
            "scale=720:1280:flags=lanczos,"
            "eq=contrast=1.04:saturation=1.10:brightness=0.005,"
            "unsharp=5:5:0.25:3:3:0.0,setsar=1"
        )
        run([
            "ffmpeg", "-y", "-i", str(source),
            "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-r", "30", "-fps_mode", "cfr",
            str(output),
        ])

    concat_file = work_dir / "concat.txt"
    concat_file.write_text(
        "".join(f"file '{(work_dir / f'scene_{i:02d}_30fps.mp4').as_posix()}'\n" for i in range(1, 11)),
        encoding="utf-8",
    )
    merged = work_dir / "all_scenes.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(merged)])

    subtitles = final_dir / "captions.ass"
    write_ass(subtitles)
    final_video = final_dir / "roblox_kingdom_30sec_30fps.mp4"
    vf_final = (
        f"ass={subtitles.as_posix()}:fontsdir=/usr/share/fonts/truetype/dejavu,"
        "fade=t=in:st=0:d=0.35,fade=t=out:st=29.5:d=0.5"
    )
    run([
        "ffmpeg", "-y", "-i", str(merged),
        "-vf", vf_final, "-t", "30", "-frames:v", "900",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", "30", "-fps_mode", "cfr",
        "-movflags", "+faststart", str(final_video),
    ])

    run([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
        "-show_entries", "format=duration,size", "-of", "json", str(final_video),
    ])

    run([
        "ffmpeg", "-y", "-i", str(final_video), "-ss", "14",
        "-frames:v", "1", "-q:v", "2", str(final_dir / "thumbnail.jpg"),
    ])
    run([
        "ffmpeg", "-y", "-i", str(final_video),
        "-vf", "fps=1/3,scale=180:320,tile=5x2",
        "-frames:v", "1", str(final_dir / "contact_sheet.jpg"),
    ])

    manifest = {
        "title": "The Kingdom I Left - Roblox football story",
        "duration_seconds": 30,
        "frame_rate": "30 fps CFR",
        "resolution": "720x1280",
        "aspect_ratio": "9:16",
        "scene_count": 10,
        "native_wan_fps": 8,
        "frame_interpolation": "FFmpeg motion-compensated minterpolate to 30 FPS",
        "upscale": "Lanczos from the validated WAN working resolution to 720x1280",
        "audio": "No soundtrack included; add a licensed or user-provided track separately.",
        "captions": "Burned-in bold white captions with selected yellow words and black outline.",
        "final_video": final_video.name,
        "captions_file": subtitles.name,
    }
    (final_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
