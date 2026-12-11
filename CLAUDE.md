# Mate in One: gacha series project

A romance-comedy gacha series in the style of Kaguya-sama. Two genius students, Aiden and Sera, refuse to confess first. Episodes are built from Gacha green-screen screenshots, which `engine/build_mate_in_one.py` cuts out, animates (pose swaps, lip-flap, blinks, walking, camera, effects) and renders to MP4.

Use the project skill `.claude/skills/gacha-animator/SKILL.md` for any editing, posing, movement or effects work.

## Layout
- `engine/build_mate_in_one.py`: shot list and renderer for Episode 1 (cold open, Act 1, Act 2)
  - `python engine/build_mate_in_one.py` renders `renders/Mate_in_One_Ep1_Act1-2.mp4` (frames on all cores; audio mixed in numpy)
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
- Done (first pass, awaiting review): Act 2, "The Matchmaker" (2:01–3:54). "THAT NIGHT..." card, Aiden's room, @TheMatchmaker chat, Sera's room, split screen, Matchmaker dark room, "NEXT MORNING" hallway, ends on Aiden's facepalm and TO BE CONTINUED.
- Audio is now mixed in numpy (`build_audio`). Act 1 music levels match the approved render. Act 2: piano continues under the night scenes, drone for the Matchmaker, comedy song returns in the hallway. Synthesized SFX per shot in the `sfx` field: typing, send, ding, shatter, buzzer, sad trombone, thump, sting, twinkle, pop, bell, drone.
- No voices yet. Subtitles stand in for dialogue. When Applio voice lines arrive (one file per line, numbered), re-time the shots to them and drive the lip-flap from audio.

## Act 2 stand-ins (swap when the real poses arrive)
- No phone-holding poses: phone light is a screen-space `glow`, chats are full-screen `chat` overlays.
- Aiden "evil smirk" = `grin` + dark tint + orange under-glow. Sera "sparkly eyes" = `bigeyes` + drawn sparkles. Sera kicking feet = `blush` with a fast bob.
- Theo salute = `pointtalk` + big "DISCREETLY!" text. Kit leaning = `phone` + drawn gum bubble (mouth position hardcoded at 1000,772 for that framing).
- Matchmaker room: hands, phones and shoulders drawn in code.
- Still wanted from the user: Aiden phone + sweating, Sera phone + happy + **mouth-open neutral**, Kit leaning, Theo saluting.

## Next: Act 3 (the Heist), see the script
Needs: council room evening, Juno crouching, Theo army crawl, Theo nervous smile, Juno tiny blush, Theo with popcorn bucket, Aiden and Sera jaw drop / white-out eyes, the stinger silhouette. Spy/heist music and soft piano.

## Conventions
- Characters face each other in conversations: mirror whoever is on the right.
- Wide shots in the council room use these x positions: Kit 105 (back 85), Aiden 430, Sera 1000 (mirrored), Juno 1320 (mirrored, back 45), Theo 1620 (mirrored). The tickets sit on the table at about x 650.
- Scoreboard text lives in each shot's `sb` field.
- Before a full encode, render stills and look at them.
