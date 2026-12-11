---
name: gacha-animator
description: Turn Gacha Club/Life green-screen pose screenshots into edited, animated episodes: cutouts, pose swaps, lip-flap, blinks, movement, camera, effects, SFX and music.
---

# Gacha Animator

Use this when the user sends Gacha character screenshots (green screen), backgrounds, music or a script and wants scenes or episodes edited into video. The look is "screenshots that feel animated": pose swaps, mouth flaps, blinks, body motion, camera moves and impact effects. No frame-by-frame drawing.

Stack: Python + Pillow + numpy + scipy for compositing, ffmpeg for encoding. Render raw RGB frames into an ffmpeg pipe and encode once.

## 1. What to ask the user for

Ask for poses per scene, not the whole episode at once. One act per batch.

For every speaking character, the minimum set is:
- the main pose with mouth closed, mouth open and eyes closed (talking + blinking)
- the expression set the scene needs: neutral, talk, blink, grin, angry, shocked, blush, sad or crying, plus any action poses (point, punch, run, hit, fall, sit, hold item)

Screenshot rules to give them:
- same solid green screen behind every shot (Gacha's #04F40D-ish green)
- same zoom and character slot for every pose of a character, so swaps don't jump
- no green clothing or accessories if they can avoid it. If they can't, the cutout needs `keep_center` (see 2)
- props the game doesn't have (tickets, compass, ledger, popcorn, phone screens) are drawn in code. Just ask for a pose with the hand out
- name files `character_pose.jpg` when possible

Phone screenshots are usually 2340x1080 with black bars. Crop columns 232:2190 before keying. Check the first frame of a new batch, because bar widths vary by device.

## 2. Cutout (green-screen key) – what actually works

A plain "remove green" key fails in three known ways. Use a connectivity key:

```python
def key(path, keep_center=False):
    from scipy.ndimage import binary_dilation, label, center_of_mass
    a = np.array(Image.open(path).convert('RGB')).astype(np.int32)[:, 232:2190]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dist = np.sqrt((r - 4) ** 2 + (g - 244) ** 2 + (b - 13) ** 2)   # distance to screen green
    km = dist < 70
    lab, n = label(km)
    bgl = int(np.bincount(lab.ravel())[1:].argmax()) + 1              # background = LARGEST green blob
    fg = (lab != bgl)[8:-8, 8:-8]; ys, xs = np.where(fg); ys += 8; xs += 8
    top, bot, left, right = ys.min(), ys.max(), xs.min(), xs.max()
    cxm, hgt, wid = (left + right) / 2, bot - top, right - left
    keep = np.zeros_like(km)
    for i, (cy, cx) in enumerate(center_of_mass(km, lab, range(1, n + 1)), start=1):
        if i != bgl and keep_center and abs(cx - cxm) < 0.12 * wid and top + 0.35 * hgt < cy < top + 0.75 * hgt:
            keep |= lab == i                                           # costume detail in screen green (a bow)
    alpha = np.clip((dist - 45) * 255 / 55, 0, 255); alpha[keep] = 255
    ring = binary_dilation(km & ~keep, iterations=3) & ~keep
    gx = g - np.maximum(r, b)
    g = np.where(ring & (gx > 15), np.maximum(r, b), g)                # despill edges only
    alpha = np.where(ring & (gx > 40), alpha * 0.3, alpha)
    alpha = np.where(~keep & (g > 140) & (gx > 90), 0, alpha)          # hair-gap specks
    if not keep_center:
        alpha = np.where((a[..., 1] - np.maximum(r, b)) > 50, 0, alpha)  # dark-green floor shadow
    return np.dstack([r, g, b, alpha]).astype(np.uint8)
```

Failure modes this fixes:
- **Green clothes** (a dark green skirt) disappear under a hue key. The distance-to-key-color threshold keeps them.
- **Costume pieces in the exact screen green** (a bow) vanish under any color key. Keep enclosed green blobs near the body center, and only for characters flagged as having green clothes.
- **Hair gaps** enclose real background pockets. Remove enclosed blobs away from the center, plus leftover bright green.
- **Floor shadows** are dark green ellipses under the feet. Remove strongly green pixels for characters without green clothes.
- Use the largest blob as background, never pixel (0,0). The crop edge can be dark.

Always check a zoomed still of every new character before rendering.

## 3. Anchoring: why poses don't jump

Every pose image gets an anchor at **feet center, bottom**. Take the lowest opaque row, look at the bottom 50 px, and use the x-midpoint of opaque pixels. Place each sprite so its anchor sits on `(x, FLOOR - back)`. Then pose swaps line up even when the user's screenshots drift.

```python
ys, xs = np.where(al > 128); bottom = ys.max()
feet = np.where(al[bottom - 50:bottom + 1].max(axis=0) > 128)[0]
anchor = ((feet.min() + feet.max()) / 2, bottom)
```

- Crop each cutout to its bbox, keep the anchor offset, pre-scale once and cache by `(char, pose, scale, mirror)`.
- **Mirroring:** flip the image and set `ax = width - ax`. Mirror so characters in a conversation face each other.
- **Hand anchors:** store `(x, y)` in source-image coordinates for poses that hold props, and transform them with crop, mirror and scale. Draw props at the hand: tickets, compass, ledger, phone.
- **Depth:** a `back` offset raises the floor contact point and draws the character first, smaller (scale 0.9–1.0). Use it for background characters.

## 4. Making stills feel alive

**Talking (lip-flap).** Alternate mouth-open and mouth-closed every 0.13 s while a line plays. When real voice audio exists, drive it from loudness instead: compute RMS per video frame (1600 samples at 48 kHz, 30 fps). Mouth is open when the RMS is above about 30% of the line's peak, with a 2-frame hold so it doesn't flicker.

**Blinking.** Swap to the eyes-closed pose for 3–4 frames (0.1–0.13 s) every 2.5–4.5 s. Randomize per character with a seeded RNG and never blink on the same frame as another character. If there's no closed-eye talking pose, skip blinks while talking.

**Idle life:**
- breathing: scale the sprite vertically 1.000→1.012 on a 3–4 s sine, anchored at the feet
- talk bounce: `-abs(sin(t*9))*5` px while speaking. Use this when a character has no mouth-open pose
- tiny sway: rotate ±0.6° on a 5 s sine around the feet anchor (`im.rotate(a, center=anchor)`)

**Expressions as beats.** Change pose on the word that motivates it, not at the start of the line. Hold reactions 1.5–3 s with no dialogue.

## 5. Movement toolkit (fake animation)

Ease everything. Never move linearly except for comic snaps.

```python
smooth = lambda p: p*p*(3-2*p)
out_back = lambda p, s=1.7: 1 + (s+1)*(p-1)**3 + s*(p-1)**2   # overshoot then settle
```

| Move | Recipe |
|---|---|
| Walk | x lerp with smooth; bob `-abs(sin(t*7))*10`; ±1.5° lean toward the direction of travel |
| Run | faster bob `abs(sin(t*18))*14`; 4° lean; dust puffs (grey circles, fading) spawned behind the feet every 0.15 s |
| Slide-in entrance | x from offscreen with `out_back` over 0.35–0.45 s, plus a 0.3 s screen shake on arrival |
| Jump | anticipation squash (scale y 0.92, x 1.05) for 4 frames, then stretch (y 1.08) while rising, parabola, squash on landing |
| Hit reaction | swap to the hit pose on the impact frame, knock back 40–80 px with `out_back`, rotate 6° away, then recover |
| Knockback / launch | arc path (x linear, y = parabola), spin 360–720°, shrink to 0, end with a twinkle star and a "ding" |
| Turn around | 2-frame smear (horizontal motion blur), then the mirrored sprite |
| Fade out / exit | alpha ramp on the sprite; for magical exits, grow a white radial glow and blend to white |
| Afterimage | draw the last 3 positions at 35/20/10% alpha during fast moves |

**Timing at 30 fps:** anticipation 4–6 frames, action 2–3 frames, impact hold 2–4 frames, follow-through 8–12 frames. Comedy reactions land 6–8 frames after the joke line ends.

**Head-only motion (advanced, optional).** Split a sprite at the neck row with a 6 px feathered mask, so the head layer can nod (±3°) or bob independently. Only use it on front-facing poses where the neck is a clean horizontal line. Check the seam on a still.

## 6. Camera language

- **Zoom by cropping a canvas region and resizing.** Ease between z0 and z1 across the shot (a slow push of 4–10% feels alive).
- **Framing (FLOOR near H-30):**
  - wide: 1.0–1.15
  - medium two-shot: 1.4–1.6
  - close-up: 1.8–2.2
  - extreme close-up: 2.3–2.6
- **Face focus:** around `FLOOR - 0.82 * sprite_height`. Check it on a still, since sitting and leaning poses differ. Clamp the crop inside the frame.
- **Cutting:** cut on line changes. Alternate close-ups in arguments, use a wide shot for group beats and two-shots for chemistry moments. Keep the 180° rule: whoever is on the left stays on the left.
- **Thought lines:** darken with a tint blend (dark blue for one character, pink for another) plus an echo on the voice.
- **Freeze-frame gag:** desaturate to 20% color, big outlined text, scoreboard.

## 7. Effects library (draw in code)

- **Impact:**
  - white flash, 1–2 frames
  - inverted-color frame, 3 frames, for big hits
  - zoom punch (+0.15–0.2 for 0.15 s)
  - screen shake (amplitude decaying over 0.3–0.6 s, using `sin(t*90)` and `cos(t*70)`)
- **Speed lines:** 60–80 radial white lines starting 350–600 px from the impact point, reseeded every frame.
- **Energy glow:** stacked blurred ellipses added onto the frame, colored, pulsing with a sine. Use red for power charge-up.
- **Glass shatter:** white or blue triangles flying outward with gravity.
- **Screen crack:** 14 random walk lines from one point, drawn over 0.15 s.
- **Rain:** about 260 slanted streaks per frame at alpha 120, reseeded per frame. Lightning is a 0.35 s white blend.
- **Light swallow:** a growing radial glow, then a blend to white.
- **Subtitles:** a bold colored name plus a medium white line, black stroke 6, wrapped to 1700 px, bottom-centered. Give each character a fixed name color.
- **Title cards:** background art darkened to 45%, with large stroked text fading in.

## 8. Timing and audio

- **No voices yet:** a line lasts `max(1.6, 0.32 * words + 0.6)` s. Then hand the user a timing sheet.
- **Voices delivered:** each line's audio length plus 0.25 s padding sets its shot length. Re-cut the shots to fit.
- **Mix all audio in numpy, then mux one WAV.** Don't chain ffmpeg `adelay`/`apad` into `amix`: it silently dropped the delayed stream in testing. Decode each source to 48 kHz stereo WAV once (`ffmpeg -i x.mp3 -ar 48000 -ac 2 x.wav`).
- **Check music for leading silence** (`silencedetect=n=-40dB:d=0.5`) and trim it, or it sounds like the music "starts late."
- **Duck music** to about 0.22 under dialogue and 0.32 otherwise, smoothing the envelope with a 0.1 s window. Fade 0.5 s in and 1.5 s out.
- **Synthesized SFX that sound right:**
  - punch: 85 Hz→60 Hz pitched sine with a fast decay, plus a band-passed noise snap
  - thunder: a 900–6000 Hz crackle burst, then a 35–220 Hz band-passed rumble with 4–5 random Gaussian swells over about 6 s. A single low sine "boom" sounds fake and annoying
  - glass: high-passed noise burst plus 14 random 2.5–6.5 kHz decaying sine tinkles
  - whistle: 2.9 kHz sine with a 28 Hz trill, two blasts
  - whoosh: band-passed noise under a `sin²` envelope
  - ding: 2.7 kHz + 5.4 kHz decaying sine
- **Verify with numbers, not ears:** check `volumedetect` per 1–2 s window across the whole render. Any -91 dB gap inside music is a bug.

## 9. Workflow

1. Map every new screenshot to character and pose. Look at each one and say which pose you think it is if unsure. Ask the user only when identities are ambiguous.
2. Build or extend the shot list as data: one dict per shot, with duration, background, actors (character, pose function, x function, mirror, scale, bob, back), camera, line, effects and SFX.
3. Render 4–12 stills at key times into a contact sheet and look at it. Fix framing, overlaps, cutout artifacts and subtitle collisions.
4. Encode once: `libx264 -preset veryfast -crf 20 -pix_fmt yuv420p`, `aac 192k`, 1920x1080, 30 fps.
5. Check the audio levels (section 8), then deliver with a short shot-by-shot summary and the next pose list the user needs to screenshot.

## 10. Performance

Cache keyed sprites and scaled variants. Precompute static backgrounds and glows once per shot. Keep frames as uint8, and use OpenCV for heavy blends if renders get slow. Render a still before every full encode. A 2-minute 1080p episode should render in a few minutes.
