# Roblox football short — WAN 2.2 workflow

This is an isolated, checkpointed GitHub Actions workflow based on the user-supplied vertical Roblox football reference.

## Reference characteristics

The source clip is 720x1280 (9:16), 30 fps, and 73.62 seconds. Its visual language is a blocky 3D Roblox football world, cinematic stadium and city shots, warm golden-hour lighting, floodlit arenas, fast scene changes, and bold white captions with black outlines and selected yellow words.

## Target output

- 30-second vertical short
- 720x1280 output resolution
- Constant 30 fps, 900 frames
- Ten story scenes with hard cinematic cuts
- Burned-in captions (white bold text, black outline, yellow emphasis)
- MP4/H.264 output with a contact sheet, thumbnail, and render manifest

The story is an original 30-second adaptation of the reference arc: hometown beginnings, street-football skill, breakthrough, award moment, Barcelona chapter, stadium glory, departure, Paris chapter, injury/comeback, and return home.

## How the render works

Five GitHub-hosted CPU workers each render two WAN 2.2 TI2V-5B scenes. Each scene is a 25-frame video at 8 fps, using Q4 diffusion weights, Q3 UMT5 and the Wan 2.2 VAE. The initial working target is 512x896 with four sampling steps and VAE/temporal tiling. The final assembly uses motion-compensated frame interpolation to 30 fps, Lanczos enlargement to 720x1280, light sharpening, and ASS captions.

**Important:** the final file is 30 fps, but WAN's CPU render is sampled at 8 fps and motion-interpolated to 30 fps. It is not native 30-fps WAN inference. The working render is 512x896; the final 720x1280 is upscaled. This is the best quality/speed compromise being tested on the available 4-core, ~15-GiB RAM CPU runner; it is not a guarantee of pixel-level parity with the 720p reference.

## Black-frame workaround

The official stable-diffusion.cpp troubleshooting guide documents black/white video caused by numerical overflow on some GGML backends and weight formats. The scene script therefore uses:

`--linear-scale 0.0078125 --attn-scale 0.0078125`

The scale overrides are applied to the WAN render command. If the runner still produces black or near-black output, inspect the scene log before retrying with smaller positive scale values such as 0.00390625.

## Checkpoints and resuming

Each worker uploads its generated AVI files, logs and JSON manifests as a separate artifact for seven days. If one worker fails, re-run that failed worker job: it first attempts to restore its prior artifact and skips any scene with both a valid AVI and manifest. The final assembly job combines the ten scene checkpoints only when all are present.

## Run and retrieve

Open the [Roblox WAN 2.2 30-FPS workflow](https://github.com/praveenplayz-insta/MEI-QX/actions/workflows/roblox-wan22-30fps.yml) on branch `temp/roblox-wan22-30fps-20261225`. The final artifact is named `roblox-wan22-final-30fps`.

No soundtrack is included. Add a licensed or user-provided music track separately; the uploaded reference's soundtrack is not copied.
