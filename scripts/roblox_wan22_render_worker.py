#!/usr/bin/env python3
"""Render two checkpointed WAN 2.2 Roblox football scenes per GitHub Actions worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCENES: list[dict[str, Any]] = [
    {
        "id": "01",
        "caption": "I grew up in a small town.",
        "highlight": "small town",
        "prompt": (
            "Vertical cinematic 3D Roblox football animation. Establishing shot of a small Brazilian "
            "neighborhood at warm sunrise, dusty five-a-side court between colorful low-rise houses. "
            "A young blocky Roblox football avatar, tan square face, simple black dot eyes, thick dark "
            "brown swept-back spiky hair, compact athletic block proportions, wears a yellow shirt with "
            "green trim and number 10, gently taps a football and starts dribbling toward camera. "
            "Low tracking camera, warm volumetric sunlight, floating dust, detailed stylized game world, "
            "expressive but unmistakably blocky Roblox character, cinematic depth of field, natural motion."
        ),
    },
    {
        "id": "02",
        "caption": "They thought I was too small.",
        "highlight": "too small",
        "prompt": (
            "Vertical cinematic Roblox 3D football action. The same young blocky Brazilian football avatar "
            "with tan square face, small black eyes, swept-back dark spiky hair and yellow-green number 10 "
            "kit performs quick close-control dribbles on the dusty neighborhood court, slips between two "
            "older blocky defenders and accelerates into sunlight. Ground-level camera follows the ball, "
            "then rises to a confident close shot of the avatar. Bright late-afternoon gold light, dust trails, "
            "stylized Roblox proportions, clear readable movement, polished game-cinematic render."
        ),
    },
    {
        "id": "03",
        "caption": "But I dreamed of the biggest stage.",
        "highlight": "biggest stage",
        "prompt": (
            "Epic vertical Roblox 3D football cinematic. The same dark-spiky-haired blocky Brazilian number "
            "10 avatar in yellow and green walks from a shadowy stadium tunnel onto an enormous floodlit "
            "football pitch. A vast packed crowd rises around him, flags wave, bright stadium lamps flare "
            "through a little haze. Camera cranes from behind the player to reveal the full arena, then tracks "
            "beside him as he steps onto the grass. Grand scale, dramatic cool stadium light with warm highlights, "
            "high-detail stylized Roblox environment, unmistakably blocky avatar."
        ),
    },
    {
        "id": "04",
        "caption": "The world finally noticed my talent.",
        "highlight": "noticed",
        "prompt": (
            "Vertical cinematic 3D Roblox award moment. The same blocky Brazilian football avatar with swept-back "
            "dark hair and simple square face stands beneath one golden spotlight in a dark awards hall, wearing "
            "his yellow-green number 10 kit. A gleaming elegant football award trophy rests on a pedestal; the "
            "avatar steps forward and lifts it proudly as golden particles drift through the light. Slow camera "
            "push-in, rich gold reflections, dramatic black background, polished Roblox game animation, blocky hands "
            "and unmistakable square avatar silhouette."
        ),
    },
    {
        "id": "05",
        "caption": "Barcelona became my kingdom.",
        "highlight": "my kingdom",
        "prompt": (
            "Vertical cinematic Roblox 3D football animation at a legendary European stadium. The same male blocky "
            "avatar with tan square face and swept-back dark spiky hair now wears a blue-and-red vertically striped "
            "number 11 football kit with no visible real-world logos. He stands at the center circle beside two "
            "blocky teammates in matching colors; the packed stadium glows under night floodlights. Camera makes "
            "a smooth half-orbit around the player as he looks across the crowd. Confetti in the air, vivid green "
            "pitch, cinematic sports lighting, detailed Roblox stadium, consistent square avatar design."
        ),
    },
    {
        "id": "06",
        "caption": "Together, we reached the top.",
        "highlight": "the top",
        "prompt": (
            "Dynamic vertical Roblox football match highlight in a giant packed stadium. The same blocky dark-haired "
            "number 11 avatar in a blue-and-red striped kit bursts past a defender, swings his leg and sends the ball "
            "into the goal; teammates rush toward him in celebration. Fast sideline tracking camera follows the run, "
            "then rises toward the cheering crowd and falling confetti. Clear ball movement, energetic but readable "
            "sports action, cinematic stadium lights, polished 3D Roblox game aesthetic, blocky bodies and faces."
        ),
    },
    {
        "id": "07",
        "caption": "Then I left the kingdom I knew.",
        "highlight": "left",
        "prompt": (
            "Emotional vertical Roblox 3D cinematic. The same dark-spiky-haired blocky football star in a blue-and-red "
            "number 11 kit walks alone through a long stadium tunnel toward the exit, glances back at the glowing pitch "
            "behind him, then continues into the night. Camera slowly tracks backward in front of him, dramatic light "
            "rays from the stadium, reflective polished floor, quiet emotional mood, stylized blocky Roblox avatar, "
            "cinematic contrast and realistic environment lighting."
        ),
    },
    {
        "id": "08",
        "caption": "Paris called. A new throne.",
        "highlight": "Paris",
        "prompt": (
            "Vertical cinematic Roblox 3D football sequence in Paris at blue hour. An aerial view sweeps past the "
            "Eiffel Tower and glowing Paris streets, then descends toward a modern football stadium. The same tan-faced "
            "blocky avatar with swept-back dark hair now wears a navy football kit with red center stripe and number 10, "
            "no real club logos. He steps into a bright stadium spotlight as the crowd waves flags. Smooth descending "
            "camera, blue-and-gold city lighting, dramatic haze, high-detail Roblox city and stadium."
        ),
    },
    {
        "id": "09",
        "caption": "Pain tested everything I had.",
        "highlight": "tested",
        "prompt": (
            "Emotional vertical Roblox 3D sports cinematic about injury and comeback. The same blocky dark-haired "
            "number 10 avatar in a navy-and-red kit sits alone on a locker-room bench with a wrapped ankle; brief "
            "clinical x-ray light panels glow in the background. He rises, walks slowly into an empty training pitch "
            "at dawn and carefully begins running again. Camera moves from intimate close-up to wide shot, cool blue "
            "shadows gradually warmed by sunrise, clear readable Roblox block character, hopeful cinematic mood."
        ),
    },
    {
        "id": "10",
        "caption": "But my heart never left home.",
        "highlight": "home",
        "prompt": (
            "Moving emotional final vertical Roblox 3D football scene. The same blocky male football avatar with tan "
            "square face and swept-back dark spiky hair has returned to his small Brazilian hometown at golden sunset. "
            "He wears a simple yellow-green number 10 shirt, walks onto the old dusty court and gently passes the ball "
            "to a little blocky child. Camera circles them as neighborhood kids run into frame, warm sun flares behind "
            "the rooftops, nostalgic cinematic composition, detailed stylized Roblox world, hopeful ending."
        ),
    },
]

NEGATIVE = (
    "completely black frame, blank frame, frozen pose, still image, slideshow, low quality, blurry, "
    "distorted anatomy, extra limbs, extra fingers, broken ball, photorealistic human, realistic skin, "
    "real club logo, readable text, subtitles, watermark, UI overlay, duplicated character"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_scene(scene: dict[str, Any], output_dir: Path, cli: str) -> None:
    scene_id = scene["id"]
    avi = output_dir / f"scene_{scene_id}.avi"
    log = output_dir / f"scene_{scene_id}.log"
    manifest = output_dir / f"scene_{scene_id}.json"

    if avi.exists() and avi.stat().st_size > 1024 and manifest.exists():
        print(f"[checkpoint] Scene {scene_id} already exists; keeping it.")
        return

    prompt = scene["prompt"]
    width = int(os.getenv("WAN_WIDTH", "512"))
    height = int(os.getenv("WAN_HEIGHT", "896"))
    steps = int(os.getenv("WAN_STEPS", "4"))
    frames = int(os.getenv("WAN_FRAMES", "25"))
    fps = int(os.getenv("WAN_FPS", "8"))
    seed = int(os.getenv("WAN_BASE_SEED", "4100")) + int(scene_id)

    cmd = [
        cli, "-M", "vid_gen",
        "--diffusion-model", os.environ["WAN_DIFFUSION_MODEL"],
        "--vae", os.environ["WAN_VAE"],
        "--t5xxl", os.environ["WAN_TEXT_ENCODER"],
        "-p", prompt, "-n", NEGATIVE,
        "--cfg-scale", "6.0",
        "--sampling-method", "euler",
        "--steps", str(steps),
        "--flow-shift", "3.0",
        "--linear-scale", os.getenv("WAN_LINEAR_SCALE", "0.0078125"),
        "--attn-scale", os.getenv("WAN_ATTN_SCALE", "0.0078125"),
        "-W", str(width), "-H", str(height),
        "--video-frames", str(frames), "--fps", str(fps),
        "--temporal-tiling", "--vae-tiling", "--vae-tile-size", "256x256",
        "--extra-tiling-args", "temporal_tile_frames=4,temporal_decode_frames=1",
        "--offload-to-cpu",
        "-s", str(seed),
        "-o", str(avi),
        "-v",
    ]

    print(f"[render] Scene {scene_id}: {scene['caption']}")
    with log.open("w", encoding="utf-8") as f:
        f.write("COMMAND: " + json.dumps(cmd) + "\n\n")
        f.flush()
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)

    if result.returncode != 0 or not avi.exists() or avi.stat().st_size < 1024:
        raise RuntimeError(f"WAN 2.2 failed on scene {scene_id}; see {log}")

    entry = {
        "scene": scene_id,
        "caption": scene["caption"],
        "highlight": scene["highlight"],
        "prompt": prompt,
        "seed": seed,
        "width": width,
        "height": height,
        "frames": frames,
        "native_fps": fps,
        "steps": steps,
        "status": "complete",
        "file": avi.name,
        "bytes": avi.stat().st_size,
        "sha256": sha256(avi),
    }
    manifest.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    print(f"[complete] Scene {scene_id}: {avi.stat().st_size:,} bytes")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--output-dir", default="output/scenes")
    parser.add_argument("--cli", default=os.getenv("SDCLI", "engine/sd-cli"))
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cli = str(Path(args.cli).resolve())

    start = (args.worker - 1) * 2
    assigned = SCENES[start:start + 2]
    print(f"Worker {args.worker} owns scenes {[s['id'] for s in assigned]}")
    for scene in assigned:
        run_scene(scene, out, cli)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
