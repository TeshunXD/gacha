# Mate in One: gacha series project

A romance-comedy gacha series in the style of Kaguya-sama. Two genius students, Aiden and Sera, refuse to confess first. Episodes are built from Gacha green-screen screenshots, which `engine/build_mate_in_one.py` cuts out, animates (pose swaps, lip-flap, blinks, walking, camera, effects) and renders to MP4.

Use the project skill `.claude/skills/gacha-animator/SKILL.md` for any editing, posing, movement or effects work.

## Layout
- `engine/build_mate_in_one.py`: shot list and renderer for all of Episode 1 (cold open, Acts 1–3, stinger)
  - `python engine/build_mate_in_one.py` renders `renders/Mate_in_One_Ep1.mp4` (frames on all cores; audio mixed in numpy; about 7 min)
  - `python engine/build_mate_in_one.py 12 45.5` saves stills at those seconds into `renders/` instead
- `assets/characters/<char>_<pose>.jpg`: green-screen screenshots
- `assets/backgrounds/*.jpg`: council room, hallway, school day and night, both bedrooms, two night streets
- `assets/music/`: `comedy_song.mp3` (has 7.2 s of silence at the start) and `lonesome_journey_piano.mp3`
- `script/Mate_in_One_Ep1_The_First_Move.md`: the full 10-minute Episode 1 script

Needs Python 3 with pillow, numpy and scipy, plus ffmpeg. The fonts are Poppins and DejaVu at `/usr/share/fonts/truetype/google-fonts/` and `/usr/share/fonts/truetype/dejavu/`. Change the `GF` path in the engine if your machine differs.

## Cast and pose files
| Character | Who | Poses on file |
|---|---|---|
| Aiden Vale | VP, cold genius (brown hair in a bun, face bandage) | neutral, talk, talkclosed, blink, shock, facepalm, grin, blushtalk |
| Sera Lune | President, secretly dramatic (long black hair, green sailor uniform; her bow is the exact screen green, so the cutout uses `keep_center`) | neutral, blink, angry, blush, smile, deadpan, rage, bigeyes. **No mouth-open pose yet**, so she talks with a bounce and her eyes closed |
| Theo Brooks | Aiden's oblivious best friend (black hair, red glasses) | point, pointtalk, pointblink, neutral, lolly. Pointing poses have a hand anchor for the drawn tickets |
| Juno Park | Sera's deadpan assistant (glasses, freckles, black suit) | neutral, talk, talkclosed, blink, walk |
| Kit Marlowe | Chaos agent and Matchmaker suspect (pink hair, beret) | neutral, blink, talk, talkclosed, nervous, phone, pose, grin |
| stu1, stu2, stu3 | Hallway students | neutral |

## Status
- Done: cold open (0:00–0:40) and all of Act 1 through "Zero moves" (ends at about 2:01). Unchanged from the approved render.
- Done (first pass, awaiting review): Act 2, "The Matchmaker" (2:01–3:52). "THAT NIGHT..." card, Aiden's room, @TheMatchmaker chat, Sera's room, split screen, Matchmaker dark room, "NEXT MORNING" hallway, ends on Aiden's facepalm.
- Done (first pass, awaiting review): Act 3, "The Heist" (3:52–5:12) and the stinger (5:12–5:32). "THAT EVENING..." card, sneak-in, grabbing hands freeze, Theo and Juno, "SATURDAY, 7:00 PM" split, "MONDAY", popcorn reveal, whiteout, full-screen scoreboard, Matchmaker's two chats marked Seen, pawn on the board, TO BE CONTINUED. Total 5:32 (script target was 10:00; voices and longer holds will stretch it).
- Audio is now mixed in numpy (`build_audio`). Act 1 music levels match the approved render. Act 2: piano continues under the night scenes, drone for the Matchmaker, comedy song returns in the hallway. Act 3: synthesized heist pluck loop (`heist()`, stand-in for spy music), piano from Theo's invite, silence on Monday, comedy song from the popcorn entrance, comedy song again as the ending theme. Synthesized SFX per shot in the `sfx` field: typing, send, ding, shatter, buzzer, trombone, thump, sting, twinkle, pop, bell, drone, tick (optionally slowing), creak, thud, orch, crickets, sigh, scratch, fanfare, clack.
- No voices yet. Subtitles stand in for dialogue. When Applio voice lines arrive (one file per line, numbered), re-time the shots to them and drive the lip-flap from audio.

## Act 2 stand-ins (swap when the real poses arrive)
- No phone-holding poses: phone light is a screen-space `glow`, chats are full-screen `chat` overlays.
- Aiden "evil smirk" = `grin` + dark tint + orange under-glow. Sera "sparkly eyes" = `bigeyes` + drawn sparkles. Sera kicking feet = `blush` with a fast bob.
- Theo salute = `pointtalk` + big "DISCREETLY!" text. Kit leaning = `phone` + drawn gum bubble (mouth position hardcoded at 1000,772 for that framing).
- Matchmaker room: hands, phones and shoulders drawn in code.
- Still wanted from the user: Aiden phone + sweating, Sera phone + happy + **mouth-open neutral**, Kit leaning, Theo saluting.

## Act 3 stand-ins
- Juno "crouching" = `walk` pose, small, dark room. Theo army crawl = `neutral` rotated 90° (actor `rot`).
- The two grabbing hands, the popcorn bucket (`POPCORN`, held via the hand anchor with `tix=POPCORN`) and Juno's blush (`JUNO_BLUSH`, screen position for that framing) are drawn.
- Jaw-drop "white-out eyes" = `shock` / `bigeyes` + desaturated white wash. Theo nervous smile = `neutral` with a wobble.
- Still wanted: Juno crouch + blush, Theo crawl + nervous + popcorn hold, Aiden and Sera jaw drop, real heist and ending music.

## Next
- User review of Acts 2–3, then swap in real poses and voice lines.
- Episode 2 (school festival) teased by the stinger.

## Conventions
- Characters face each other in conversations: mirror whoever is on the right.
- Wide shots in the council room use these x positions: Kit 105 (back 85), Aiden 430, Sera 1000 (mirrored), Juno 1320 (mirrored, back 45), Theo 1620 (mirrored). The tickets sit on the table at about x 650.
- Scoreboard text lives in each shot's `sb` field.
- Before a full encode, render stills and look at them.
