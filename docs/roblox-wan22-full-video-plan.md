# The Kingdom I Left — Roblox Football Story

## Target
- 30.0 seconds, vertical 9:16, 720×1280 delivery, exactly 30 FPS (900 frames).
- WAN source clips: 15 scenes × 33 frames at 16 FPS; the final edit uses optical-flow interpolation to 30 FPS.
- Visual direction: Roblox-style cinematic 3D, blocky toy-like football avatar, warm golden-hour hometown scenes, epic night stadium lighting, cinematic camera movement, shallow depth of field, expressive but non-photoreal characters.
- Main avatar anchor: the reference-video opening frame, cropped without its original caption. Keep the same blocky face, dark spiky hair, skin tone, body proportions and footballer identity throughout.
- Sound: newly synthesized instrumental sports-cinematic bed; no source-video audio is reused.
- Captions: bold white with dark outline; key words in yellow.

## 15-scene story
Each clip is generated as WAN 2.2 image-to-video from the same source-derived avatar anchor, with a scene-specific prompt and deterministic seed.

1. **The street** — Childhood avatar, yellow-and-green number 10 kit, old hometown street, ball at his feet, warm dusty sunlight. Caption: “It began on these streets.”
2. **The dream** — A cinematic view from the neighbourhood toward a huge floodlit stadium; the avatar looks toward the lights. Caption: “But my dream was bigger.”
3. **The work** — Training alone on a rough local pitch, tight dribbling, close footwork and determined expression. Caption: “Every day, I kept going.”
4. **The breakthrough** — The avatar bursts past a defender and scores under stadium lights; net ripples, crowd rises. Caption: “Then the world noticed.”
5. **The award** — A golden football award on a pedestal; the avatar stands proudly in a dramatic ceremony. Caption: “A moment that changed everything.”
6. **The new colours** — The same avatar arrives in a red-and-blue striped number 11 club kit, walking into a giant stadium tunnel. No readable sponsor or official crest. Caption: “A new chapter began.”
7. **The team** — Fast passing and a fluid attacking move with teammates in matching red-and-blue colours. Caption: “I found my people.”
8. **The crown** — The avatar celebrates before a packed stadium, arms open, confetti and spotlights. Caption: “For a moment, I had it all.”
9. **The departure** — A quiet airport departure shot, avatar with a travel bag looking back through glass at the city. Caption: “But every kingdom has a goodbye.”
10. **Paris** — A sweeping Paris night skyline with the Eiffel Tower and a stadium glowing in the distance; the avatar arrives. Caption: “A different city. A different fight.”
11. **The pressure** — The avatar in a dark navy number 10 kit under intense stadium lights, walking alone through the tunnel. Caption: “The lights were brighter.”
12. **The setback** — A dramatic, non-graphic football injury moment; avatar seated on the pitch, medical staff approaching, stadium lights blurred. Caption: “Then came the hardest night.”
13. **The comeback** — Rehabilitation and solo training, careful touches becoming a sprint, sun rising through the training ground. Caption: “I was not finished.”
14. **The return** — The avatar returns to the familiar hometown street; local children stop their game and recognise him. Caption: “I remembered where it began.”
15. **The legacy** — The avatar gently passes the ball to a child, then walks toward the warm sunset as the children keep playing. Caption: “The kingdom was never a place.”

## Production checkpoints
1. Verify all model checksums and preserve the model bundle as a short-lived Actions artifact.
2. Generate and upload each numbered scene as its own artifact, including its inference log.
3. Do not assemble unless all 15 scene artifacts exist and are non-empty.
4. Interpolate each scene to 30 FPS, upscale to 720×1280, add captions and original music.
5. Verify 900 frames, 30/1 FPS, 720×1280 and exactly 30 seconds before uploading the final MP4.


## Production fixes and conditioning
- The first and hometown-return scenes use the source avatar image as WAN image-to-video conditioning.
- The other thirteen scenes use FastWan 2.2 text-to-video with a shared, explicit protagonist identity description; this avoids repeating the same frozen first frame at every cut.
- The input reference image is normalized to PNG with FFmpeg before it is passed to the WAN image loader.
- Every scene is trimmed to exactly 2.0 seconds and encoded to 60 frames at 30 FPS after motion-compensated interpolation.
- The final target is exactly 900 frames, 30.0 seconds, 720×1280 portrait.
