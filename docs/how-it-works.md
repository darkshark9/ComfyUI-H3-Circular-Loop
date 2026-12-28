# How it works

Each step below starts with the idea in plain words. The **Under the hood** part after it has the technical detail, and you can skip those without losing the thread.

- [The short version](#the-short-version)
- [1. How the model tells time](#1-how-the-model-tells-time)
- [2. Making the end meet the start](#2-making-the-end-meet-the-start)
- [3. Hiding the start from the prompt](#3-hiding-the-start-from-the-prompt)
- [4. Decoding around the join](#4-decoding-around-the-join)
- [What happens to the sound](#what-happens-to-the-sound)
- [Reference clips and sounds](#reference-clips-and-sounds)
- [Does it work?](#does-it-work)
- [What it can't do](#what-it-cant-do)
- [The other method: layer shift](#the-other-method-layer-shift)
- [Prior work](#prior-work)

## The short version

A normal clip has a first frame and a last frame, and the model treats them as far apart in time. Play it on repeat and you see a jump.

These nodes change the model's sense of time so that it runs in a circle. The moment after the last frame *is* the first frame. The model then keeps those two frames consistent for the same reason it keeps any two neighbouring frames consistent, so there is no join to hide.

It happens inside one ordinary render. There is no crossfade, no second pass and no training.

## 1. How the model tells time

MiniMax H3 doesn't draw a video frame by frame. It starts with noise for the whole clip and cleans up all the frames at once, with every frame looking at every other.

To know which frames are neighbours, it gives each one a timestamp. Picture that timestamp as **16 clock hands turning at different speeds**. The fastest goes round about 32 times in a 5-second clip, and the slowest hardly moves. Two frames whose hands point in nearly the same directions are close in time.

Now look at one hand in a 5-second clip. It makes 3.2 turns. It started at 12 o'clock and ends at about 2 o'clock. Most of the other hands are off too, so to the model the end of the clip is a different time from the start.

> **Under the hood.** This is rotary position encoding (RoPE) on the time axis. Attention between two tokens depends on the angles `f · (t1 − t2)`, for 16 frequencies `f = 10000^(−i/16)`. One video frame is 5/3 units of `t`, so a 119-frame loop is 198.3 units long. Height and width have their own frequencies, which are left alone.

## 2. Making the end meet the start

The fix is to adjust each hand's speed slightly, so that it makes a **whole number of turns** per loop. The hand that made 3.2 turns now makes exactly 3, and ends back at 12 o'clock.

Do that to all 16, and the end of the clip has the same timestamp as the start:

![The 16 clock hands after one lap. Stock H3's hands point in different directions. With circular time they all point straight up, and the 8 slowest have stopped.](images/clock-hands.png)

The slowest 8 hands made less than half a turn, so they round down to zero and stop. Those hands are how the model tells "early in the clip" from "late in the clip". A loop has neither, so losing them is the point.

You can see the effect by asking how close each frame seems to frame 0. In a stock clip, frames drift away and stay away. In the loop, they come back:

![How near each frame looks to frame 0. For stock H3 it falls and stays low. With circular time it climbs back to 1 at the end of the lap.](images/nearness.png)

> **Under the hood.** For a loop of length `P`:
>
> ```python
> turn = 2 * pi / P
> f = round(f / turn) * turn
> ```
>
> An angle one lap later is then the same angle, so the two ends are neighbours in every layer and at every sampling step. It adds no tokens and no steps. The cost is a small error in distances: `f` moves by at most `pi / P`, which for two frames one second apart averages 0.21 radians (12°) in a 5-second loop and 0.10 in an 11-second one. In the code: `snap_frequencies`.

## 3. Hiding the start from the prompt

There is one leak. The text of your prompt also has a place on the time axis, just *before* frame 0. So even with circular time, the prompt can tell which frame comes first, and that could bring back a beginning.

The text can't join the circle, because it isn't part of the video. Instead, **the circle is turned to a new position at every sampling step**. The frames keep their places relative to each other, but a different one sits next to the prompt each time, so none of them gets treated as the first.

> **Under the hood.** The turn is a whole number of 17-frame blocks. Golden-ratio ordering spreads consecutive steps around the lap, and visits every block once before repeating. An opening picture belongs to the video, so it turns with the frames. In the code: `ring_turn`.

## 4. Decoding around the join

The model works on a compressed version of the video, and a decoder turns that into real frames. It works in blocks of 17 frames and blends each block into the next. A normal decode has nothing to blend at the very start or end, so it would put back a seam that the model never made.

The loop decoder gives it something: **a copy of the last block in front, and the start of the first block behind**. It decodes all of that and keeps the middle. The join is then blended like any other block boundary.

> **Under the hood.** This is why loops are multiples of 17 frames, and 5 frames shorter than the *length* you set. H3 clips are 17n + 5 frames, where the last 5 only let the final block blend out. In a loop, the first block does that job. In the code: `decode_ring_frames`.

## What happens to the sound

**The sound loops too, in the same way and at the same time.** H3 makes picture and sound together, on the same clock, so rounding the hands bends both into the same circle. They stay in sync, and there is nothing extra to set up.

### No gap at the start of each lap

This is the difference you are most likely to hear. All four stock clips measured for this page started quieter than they went on, and two of them started almost silent. On repeat, that becomes a dropout every lap. A loop has no beginning to be quiet at:

![Loudness of the carousel over two laps. Stock H3 drops to near silence for a fifth of a second at the join. With circular time the level carries straight on.](images/sound.png)

This table compares the change in sound at the join with an ordinary change from one tenth of a second to the next. 1× means the join is no different from anywhere else.

| Scene | Stock H3 | Circular time |
|---|---|---|
| Paper boat: rain and running water | 3.5× | 1.0× |
| Knitted fox: footsteps and birdsong | 2.3× | 1.0× |
| Tin carousel: ticking and music box | 9.8× | 1.0× |

### What to expect from different sounds

| Sound | How it loops |
|---|---|
| **Steady sound** such as rain, wind, engines or a crowd | The best case. Nothing marks the join |
| **A beat** | Can loop perfectly, but only if a whole number of bars fits the lap. The model has to find that fit itself, and doesn't always (see below) |
| **Speech** | Words survive the join, but the sentence can start anywhere in the lap, so the file may open halfway through it (see below) |
| **A melody** | Not tested. Expect it to go round without a clear beginning or ending |

### A beat and a voice, tested

These two sounds are harder than rain, because you notice at once if a beat stumbles or a word is cut. Each was rendered as a 5-second loop with two seeds, and the drum once with stock H3 for comparison.

**A drum.** The prompt asked for one steady tempo.

- *Stock H3* played hits 0.22 seconds apart, then left a hole of 0.60 seconds at the join. You hear it stumble every lap. ([Three laps, with sound](video/drum-stock-3-laps.mp4))
- *Circular time, first seed:* the model fitted **exactly five bars** into the lap. Every bar lasts 0.99 seconds, including the one that crosses the join, to within a hundredth of a second. ([Three laps, with sound](video/drum-circular-3-laps.mp4))
- *Circular time, second seed:* no stumble at the join, but the drumming was uneven all the way round. If the beat matters, try a few seeds.

This is also why you can't count on an exact tempo. At 120 beats a minute, a 5-second loop (4.96 seconds, to be exact) holds 9.9 beats, so something has to give.

**A voice.** The prompt asked a fox to say "The kettle is on, so come in and get warm." Speech recognition heard every word, in order, on every lap, with both seeds. What differed was where the sentence fell:

| Seed | What the file plays, from start to end |
|---|---|
| First | *The kettle is on, so come in and get warm.* |
| Second | *...and get warm. The kettle is on, so come in...* |

The second one is still a perfect loop, and the sentence runs straight across the join. But since no moment is the first, the model had no reason to start the sentence at the start of the file. If yours opens mid-sentence, set *plays* to 2 and cut one lap out of the middle, starting wherever you like. **Any point in a loop can be its start.**

### Two practical tips

- **For gapless sound, use *plays*.** MP4 stores sound in blocks of 32 milliseconds, so the sound track rarely ends at exactly the same moment as the picture, and some players leave a tiny gap when they restart a file. Setting *plays* to 3 on the Circular Time Decoder puts three laps in one file with no restart between them. For a game or a sound editor, connect the *audio* output to a Save Audio node, which saves the exact lap without loss.
- **Prompt for sound that is already going.** "Steady rain", "the constant hum of a fan" and "an even beat that never pauses" suit a loop. "A door slams" gives you a slam every lap.

> **Under the hood.** Sound has 40 steps a second against 24 frames, and both sit on one time axis: a sound step is 1 unit and a frame is 5/3.
>
> *Length.* A 17-frame block is 28⅓ sound steps, so most loops don't hold a whole number. The nearest whole number is spread evenly around the circle, and the decoded sound is resampled to the picture's exact length. That shifts the pitch by about 5 cents (a twentieth of a semitone) at most, and 2.9 cents in a 5-second loop, which is too little to hear. Loops whose length is a multiple of 51 frames need no correction. The resampling uses an FFT, which assumes that its input repeats, and here it does.
>
> *Decoding.* The sound decoder is given 0.8 seconds of the loop's other end on each side, so it treats the join like any other moment, and the extra is cut off. In the code: `ring_audio_steps` and `decode_ring_audio`.

## Reference clips and sounds

This only matters for the Ref2V workflow.

A reference *picture* has no timing, so it stays outside the circle, like the prompt. A reference *clip* or *sound* does have timing. H3 matches second 2 of the clip to second 2 of the video, which is how it copies a movement or follows a beat. If only the video turned at each step (as in part 3), that match would break.

So timed references get **a circle of their own that turns together with the video**. That is the *in step* setting. Choose *free* if you only want to borrow a look or a voice and don't care about its timing.

> **Under the hood.** The first lap of a reference goes on its own ring, with the angle between reference moment `i` and video moment `i` kept at H3's own value. Anything longer than one lap, such as most of a 30-second voice sample, stays where H3 put it.

## Does it work?

### The exact test

If a clip truly has no first frame, then sliding the starting noise along by some amount should give the very same clip, slid along by that amount. That either holds or it doesn't, so it makes a good test. [`tests/prove_ring.py`](../tests/prove_ring.py) runs it on ComfyUI's own H3 code, using a small model with random weights.

| | Difference from a perfect slide |
|---|---|
| Circular time | 0.00000016, which is rounding error |
| Stock H3 | 0.0018, over 10,000 times more |

[`tests/prove_decode.py`](../tests/prove_decode.py) does the same with the real decoders. The picture matches exactly, and the sound to 3 parts in a million.

### Real renders

The same prompt and seed, with stock H3 and with circular time. The number is the step from the last frame back to the first, compared with an ordinary step between two frames. 1× means the join moves like the rest of the clip.

![The jump at the join for three scenes. Boat 6.0 with stock H3 and 1.5 with circular time, fox 4.9 and 1.1, carousel 2.8 and 1.0.](images/join.png)

| Scene | Stock H3 | Circular time |
|---|---|---|
| A paper boat on a stream | 6.0× | 1.5× |
| A knitted fox walking | 4.9× | 1.1× |
| A tin carousel turning | 2.8× | 1.0× |

These are three scenes at 480x864 with one seed each: enough to see the effect, not a benchmark. Render times were about the same, at roughly a minute each on an RTX 5090. At the workflows' full size of 768x1344, the boat with circular time measured 1.1× and took just under 3 minutes. You can measure the picture and sound of your own loops with [`tests/measure_join.py`](../tests/measure_join.py).

## What it can't do

- **Tell a story.** With no early or late, a scene can't build up to something. Steady, continuous motion works best.
- **Fix a prompt that has an ending.** If you ask for a ball to roll out of the picture, the model has to bring it back somehow.
- **Promise good motion.** The numbers above say that the join doesn't show. They don't say that the movement looks natural.

## The other method: layer shift

The node has a second method, *layer shift*. It leaves the clock hands alone. Instead, each group of the model's layers cuts the circle open at a different place, so where one group sees a gap, the others see ordinary neighbours.

It works less well here. In a small trial of five clips on an 8-step community build, all three that started from a picture had a visible jump at one of the cuts, at 3.7 to 7.1 times an ordinary step. The two made from text alone were fine. It is included for anyone who wants to experiment.

## Prior work

The pieces here have been used before, and these papers are worth reading:

- **[SpheRoPE](https://arxiv.org/abs/2606.32033)** (Hirschorn et al., 2026) makes seamless 360-degree panoramas with pretrained models by rounding the fast *width* frequencies to whole turns. It gives the slow frequencies 3D coordinates instead; here they round to zero.
- **[Loopy](https://arxiv.org/abs/2608.23090)** (Dong et al., 2026) loops video by shifting the time positions by a different amount in each layer, based on how much each layer cares about time. *Layer shift* is a plain version of that idea, with the layers simply split into even groups.
- **[Mobius](https://arxiv.org/abs/2502.20307)** (Bi et al., 2025) loops video by shifting the latents at every step. Turning the circle against the prompt is a relative of that.
