# Astral Age Sprint: One Minute of Star Magic

[![make.fun](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/ilhamramadan28/make-fun-astral-age-sprint/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/ilhamramadan28/make-fun-astral-age-sprint/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space magic fantasy series —
"One Minute of Star Magic". A hooded traveller crosses a nebula sky of
chrome geometry, glowing sigils and crystal spires, and returns at the end
holding a newborn star.

Everything is generated from scratch by `make_video.py` (Pillow + numpy +
ffmpeg): original characters, original visuals, original synth-pad sound.
Nothing borrowed, no real people, no existing characters.

- `video.mp4` — the pilot: 1080x1920, 60s, H.264 + AAC.
- `keyframes.jpg` — the 8-still sheet the judge sees, made from the video
  with the exact commands in the rules.
- `main.py` — copies `keyframes.jpg` to `$MAKEFUN_OUTPUT_DIR/entry.png`.

Run `python3 make_video.py` to rebuild the video and the sheet.

Built for [make.fun](https://make.fun/?ref=wa8qfxzr).
