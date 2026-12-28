# Circular Time: seamless video loops from one render of MiniMax H3

*A technical report on the method behind these nodes. December 2026.*

## Abstract

Video models make clips with a beginning and an end, so a clip played on repeat jumps every time it restarts. This report describes *circular time*, a change to how the MiniMax H3 model reads time. The angles that tell the model where each frame belongs are adjusted so that they repeat after exactly one loop. The last frame and the first are then neighbours in every layer and at every step, and the model joins them as it joins any other two. The method needs no training, no extra steps and no second pass, and it covers picture and sound together. A test on the model's own code shows that the result has no first frame at all, to within rounding error. Real clips are compared with stock H3 and with the common trick of using one picture as both first and last frame.

> [!IMPORTANT]
> **Work in progress.** The renders for this study are still running. Everything marked ⏳ is waiting for one. Every number shown has been measured, but averages can still move until all the seeds are in.

> [!TIP]
> **Two ways to read this.** Each section opens with a blue box, *In plain words*, that needs no background. Read only the boxes and you get the whole story. The text between them has the mathematics, the measurements and the limits.

**Contents:** [1 Introduction](#1-introduction) · [2 How the model tells time](#2-how-the-model-tells-time) · [3 Method](#3-method) · [4 How it was tested](#4-how-it-was-tested) · [5 Results](#5-results) · [6 Sound](#6-sound) · [7 Limits](#7-limits) · [8 Related work](#8-related-work) · [9 Reproducing this](#9-reproducing-this) · [References](#references) · [Appendix](#appendix)

## 1 Introduction

> [!NOTE]
> **In plain words.** A loop is a clip you can play on repeat without noticing where it restarts. AI video models don't make them, because every clip they make has a beginning and an end. This report shows how to take both away.

Short loops are everywhere: backgrounds, product pages, shop screens, games, social posts. Making one with a video model usually means repairing an ordinary clip afterwards. There are three common repairs, and each leaves a mark:

- **Crossfade.** Blend the last frames into the first. The jump is gone, but for a moment two pictures lie on top of each other.
- **Same first and last frame.** Give the model one picture for both ends. The *picture* now matches at the join, but nothing makes the *movement* match.
- **Play it backwards.** Run forward, then in reverse. This works for a swaying branch, but not for walking, pouring, smoke or speech.

All three start from a clip that has two ends. The approach here removes the ends *before* the model starts. MiniMax H3 (H3 from here on) learns where each frame belongs in time from a set of angles. If those angles are adjusted so that they repeat after exactly one loop, the last frame and the first frame become neighbours, and the model joins them the way it joins any other two.

This needs no training, no extra sampling steps and no second pass. It applies to picture and sound together.

**What this report adds**

1. A closed time axis for H3, covering picture, sound, opening pictures and timed references ([3.1](#31-closing-the-circle), [3.4](#34-sound), [3.5](#35-pictures-clips-and-sounds-as-input)).
2. A fix for a leak that remains after closing it: the prompt can still see where the clip starts ([3.2](#32-turning-the-circle)).
3. A decode that treats the join like any other moment ([3.3](#33-decoding-around-the-join)).
4. Measurements against stock H3 and the same-picture trick, with each part of the method switched off in turn ([5](#5-results)).

## 2 How the model tells time

> [!NOTE]
> **In plain words.** The model gives every frame a timestamp. Picture it as 16 clock hands turning at different speeds. The fastest goes round about 32 times in a 5-second clip, and the slowest hardly moves. Two frames are close in time if their hands point in nearly the same directions. In a normal clip, the hands end up somewhere other than where they started. That is why the end doesn't meet the start.

H3 is a diffusion transformer. It starts from noise for the whole clip and removes that noise over a number of *steps*, with every part of the clip attending to every other part. Attention alone has no sense of order, so H3 adds one with rotary position encoding (RoPE) [1]. Each token has a time position $t$, and a height and width. For time there are 16 frequencies:

$$f_i = 10000^{-i/16}, \qquad i = 0, \dots, 15$$

Attention between two tokens at times $t_1$ and $t_2$ depends on time only through the angles $f_i(t_1 - t_2)$. These are the clock hands: hand $i$ stands at angle $f_i t$.

One video frame is $5/3$ units of $t$, and one step of sound is 1 unit, so both share one axis. A loop of $N$ frames lasts $P = \tfrac{5}{3}N$ units. For the 5-second loop used here, $N = 119$ and $P = 198.3$.

The clip would close by itself if every $f_i P$ were a whole number of turns. None of them is. The top row of Figure 1 shows how far off each hand is.

![Two rows of 16 clock faces. Top, stock H3: after one lap the hands point in many directions. Bottom, circular time: every hand points straight up, and the eight slowest have stopped.](images/clock-hands.png)

**Figure 1.** H3's 16 time frequencies after one 119-frame lap. The numbers are turns per lap.

## 3 Method

### 3.1 Closing the circle

> [!NOTE]
> **In plain words.** Change each hand's speed slightly, so that it makes a whole number of turns per loop. A hand that made 3.2 turns now makes exactly 3. After one lap, every hand is back where it started, so the end of the clip *is* the start.

Each frequency moves to the nearest one that completes whole turns in one lap:

$$\hat f_i = \frac{2\pi}{P} k_i, \qquad k_i = \mathrm{round}\left(\frac{f_i P}{2\pi}\right)$$

Then $\hat f_i(t + P) = \hat f_i t + 2\pi k_i$, which is the same angle. Time positions now live on a circle of circumference $P$. Because every layer reads the same angles, the circle holds in every layer and at every step.

**What it costs.** No frequency moves by more than $\pi / P$, so the angle between two moments $\Delta$ apart is off by at most $\pi\Delta/P$. Averaged over the 16 hands, the angle between two frames one second apart changes by 0.21 radians (12°) in a 5-second loop, and by 0.10 in an 11-second one. Longer loops are bent less.

**The hands that stop.** In a 119-frame loop, the eight slowest hands make less than half a turn, so $k_i = 0$ and they stand still. Those hands are how the model tells "early in the clip" from "late in the clip". On a circle there is no early or late. Section [5.4](#54-taking-the-method-apart) tests what happens if they are left running.

![Line chart of how near each frame looks to frame 0. Stock H3 falls and stays low. Circular time climbs back to 1 at the end of the lap.](images/nearness.png)

**Figure 2.** How near each frame is to frame 0, judged only by its timestamp. In stock H3 the frames drift away for good. On the circle they come back.

### 3.2 Turning the circle

> [!NOTE]
> **In plain words.** Your prompt also has a place on the model's timeline, just before the first frame. So even on a circle, the prompt could tell which frame comes "first". To hide that, the circle is turned to a new position at every step, so a different part of the clip sits next to the prompt each time.

Text tokens sit on the same time axis, at positions just before the video. They can't join the circle, because they aren't part of the clip. The angles between text and video therefore still single out one place on it.

At sampling step $s$, the positions of all tokens on the circle are shifted by a whole number of blocks $\tau_s$ (a block is 17 frames, H3's own unit). This leaves the distances between frames untouched and changes only what the prompt sees. The order comes from sorting the multiples of the golden ratio, which spreads consecutive steps around the lap and visits every block once before repeating. With 7 blocks it runs 0, 4, 2, 6, 3, 1, 5.

![Left: stock H3 as a straight row of seven blocks beside the prompt. Right: three rings of the same seven blocks, turned to a different position at each step.](images/turning.png)

**Figure 3.** In stock H3, block 1 always sits beside the prompt. On the circle, the neighbour changes at every step.

### 3.3 Decoding around the join

> [!NOTE]
> **In plain words.** The model works on a compressed version of the video, which a decoder turns into real frames, block by block, blending each block into the next. A normal decoder has nothing to blend with at the very start and end, so it can put a seam back in. The loop decoder shows it what comes before the start and after the end.

H3's video decoder turns 5 latent frames into 17 real ones, and blends 5 frames across each block boundary using the first 2 latent frames of the next block. For the loop, the last block is placed in front and the first 2 latent frames behind. Everything is decoded with the ordinary decoder, and only the lap in the middle is kept. The join becomes one more block boundary.

This is also why loops are $17n$ frames long. An H3 clip has $17n + 5$ frames, and the last 5 exist only to let the final block blend out. In a loop, the first block does that job.

![Two rows of numbered blocks. The stock decode has nothing to blend with at either end. The loop decode has a copy of the last block in front and the start of the first block behind.](images/decoding.png)

**Figure 4.** The stock decoder and the loop decoder.

### 3.4 Sound

> [!NOTE]
> **In plain words.** H3 makes picture and sound together, on the same clock. Closing the circle for one closes it for both, and they stay in sync.

Sound has 40 steps a second, so a 17-frame block is 28⅓ sound steps and most loops don't hold a whole number of them. The nearest whole number is spread evenly around the circle, and the decoded sound is resampled to the exact length of the picture. The resampling is done with a Fourier transform, which assumes that its input repeats. Here it does. The change in pitch is about 5 cents (a twentieth of a semitone) at most, 2.9 cents for a 5-second loop, and zero when the length is a multiple of 51 frames.

The sound decoder gets 0.8 seconds of the loop's other end on each side, which is cut off afterwards.

### 3.5 Pictures, clips and sounds as input

> [!NOTE]
> **In plain words.** An opening picture is part of the clip, so it goes round with it. A reference picture only lends its look, so it stays outside, like the prompt. A reference clip or sound has its own timing, so it gets a circle of its own that turns together with the video.

H3 lines up a timed reference with the video by position: moment $t$ of the reference matches moment $t$ of the clip. Turning only the video would break that link at every step. The first lap of each timed reference therefore goes on a second circle that turns by the same $\tau_s$, with the angle between matching moments kept at H3's own value. Anything beyond one lap stays where H3 put it.

## 4 How it was tested

> [!NOTE]
> **In plain words.** The same scenes were made with and without circular time, from the same prompt and the same starting noise. Then a script compared the join with every other moment in the clip. If the join is no different from the rest, you can't see it.

**Scenes.** Ten scenes were chosen to be different kinds of hard: walking and cycling past scenery, machinery, water, fire, a full camera orbit, hands at work, a drummer. An eleventh, a ball rolling off a table, was chosen because it *should* fail ([7](#7-limits)).

**No picking.** Prompts were tuned with one throwaway seed and then frozen. The study uses seeds 1, 2 and 3 for every scene, and no clip is replaced or left out.

**Settings.** The stock H3 model with no finetune and no LoRAs, 30 sampling steps, 119-frame loops (stock clips have 124 frames). The comparison clips are 864x480 or 480x864, and the examples in [5.7](#57-examples) are 1344x768 or 768x1344. Section [9](#9-reproducing-this) has the full list.

**Measures.** Each compares the join with the clip's own ordinary steps from one frame to the next, so a calm scene and a busy one can be judged alike.

| Measure | The question it answers | How |
|---|---|---|
| **Jump** | Does the *picture* skip? | Mean pixel difference between the last frame and the first, divided by the median difference between neighbouring frames |
| **Hitch** | Does the *movement* stumble? | The same, for the change in optical flow (the direction and speed of everything in the picture) from one step to the next |
| **Sound** | Does the *sound* skip? | The same, for loudness in 24 bands from one tenth of a second to the next |
| **Rank** | Could you find the join by looking for the biggest step? | The share of ordinary steps that are smaller than the join. 100% means that the join is the biggest of all |

A value of **1× is ideal**: the join is an ordinary step. Lower is not better.

## 5 Results

### 5.1 The exact test

> [!NOTE]
> **In plain words.** If a clip truly has no first frame, then sliding the starting noise along should give the very same clip, slid along by the same amount. That either holds or it doesn't. With circular time it does.

[`tests/prove_ring.py`](../tests/prove_ring.py) runs this on ComfyUI's own H3 code, with a small model and random weights. The noise is rolled by whole blocks, the circle is turned to match, and the two results are compared.

| | Difference from a perfect slide |
|---|---|
| Circular time | 0.00000016, which is rounding error |
| Stock H3 | 0.0018, over 10,000 times more |

[`tests/prove_decode.py`](../tests/prove_decode.py) does the same with the real decoders. The picture matches exactly, and the sound to 3 parts in a million.

This proves that the *mechanism* has no seam. It says nothing about how good a real clip looks, which is what the rest of this section is for.

### 5.2 The join, in ten scenes

> [!NOTE]
> **In plain words.** Look at the jump. In stock H3 the join is a much bigger step than any other, and you see it as a cut. With circular time it should be a step like the rest.

![One column of pixels from the walking fox, laid side by side over three laps. Stock H3 shows a hard vertical cut at each join. With circular time the picture runs straight through.](images/slices.png)

**Figure 5.** One column of the picture, drawn side by side over three laps, so that left to right is time. The arrows mark the joins.

> [!IMPORTANT]
> ⏳ **Rendering.** 3 of the 30 pairs are measured. The chart and the missing rows follow.

| Scene | Jump: stock | Jump: circular | Rank: stock | Rank: circular | Hitch: stock | Hitch: circular | Sound: stock | Sound: circular |
|---|---|---|---|---|---|---|---|---|
| Knitted fox (1 of 3 seeds) | 4.9× | 1.1× | 100% | 93% | 18.9× | 1.3× | 1.4× | 0.8× |
| Clockwork (1 of 3 seeds) | 2.0× | 1.1× | 100% | 79% | 3.8× | 0.9× | 1.9× | 0.7× |
| Waves (1 of 3 seeds) | 8.8× | 1.7× | 100% | 94% | 42.1× | 1.5× | 3.5× | 1.1× |
| Train window | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Cyclist | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Jellyfish | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Lighthouse orbit | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Campfire | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Potter's hands | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Tin drummer | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |

### 5.3 Against the same-picture trick

> [!NOTE]
> **In plain words.** The usual way to loop a clip is to give the model one picture as both the first and the last frame. That makes the *picture* match at the join. The question here is whether the *movement* carries on too, or slows down and starts again.

> [!IMPORTANT]
> ⏳ **Rendering.** Ten scenes, each made three ways from the same opening picture: stock H3, the same picture at both ends, and circular time.

| | Jump | Hitch | Speed of the movement at the join |
|---|---|---|---|
| Stock H3 | ⏳ | ⏳ | ⏳ |
| Same first and last picture | ⏳ | ⏳ | ⏳ |
| Circular time | ⏳ | ⏳ | ⏳ |

### 5.4 Taking the method apart

> [!NOTE]
> **In plain words.** The method has several parts. Switching them off one at a time shows which ones earn their place.

> [!IMPORTANT]
> ⏳ **Rendering.** Ten scenes with one seed, for each of the versions below.

| Version | What is switched off | Jump | Hitch |
|---|---|---|---|
| Full method | Nothing | ⏳ | ⏳ |
| Slow hands left running | The 8 slowest hands keep their stock speed ([3.1](#31-closing-the-circle)) | ⏳ | ⏳ |
| No turning | The circle stays still against the prompt ([3.2](#32-turning-the-circle)) | ⏳ | ⏳ |
| Ordinary decode | The stock decoder ([3.3](#33-decoding-around-the-join)) | ⏳ | ⏳ |
| Layer shift | The clock hands keep their stock speed, and each group of layers cuts the circle elsewhere | ⏳ | ⏳ |

### 5.5 How many steps?

> [!NOTE]
> **In plain words.** More steps give the model more time to polish. The loop itself closed at every number tried here.

The jump at the join, for the same scene and seed with circular time at different step counts:

| Scene | 10 steps | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|
| Knitted fox (1344x768) | – | – | ⏳ | 1.0× | 1.0× |
| Cyclist | 1.1× | 1.1× | ⏳ | 1.1× | 1.1× |
| Train window | 0.9× | 1.0× | ⏳ | 1.0× | 1.0× |
| Jellyfish | 1.2× | 1.2× | ⏳ | – | – |

The join is about an ordinary step at every count tried. The movement needs more than 10: there, the jellyfish stumbled at the join (hitch 2.6×), and at 20 it didn't (0.9×). Beyond that, what changes is the detail. At full size, the fox at 40 and at 60 steps is nearly the same picture, so the extra time buys little. The study uses 30. (⏳ is still rendering, and – was not run.)

### 5.6 How long can a loop be?

> [!IMPORTANT]
> ⏳ **Rendering.** Three scenes at five lengths, from 85 frames (3.5 seconds) to 357 (14.9 seconds).

| Scene | 85 frames | 119 | 170 | 238 | 357 |
|---|---|---|---|---|---|
| Knitted fox | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Waves | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| Campfire | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |

### 5.7 Examples

Stock H3 is on the left and circular time on the right, from the same prompt and the same seed (seed 1 in every case), at 1344x768 or 768x1344. The two look different because changing time changes the whole picture. Watch for the restart.

> [!IMPORTANT]
> ⏳ **Rendering.** The full-size examples come last. Each grey card will become an animation.

| | Stock H3 | Circular time |
|---|---|---|
| Knitted fox | ![Knitted fox, stock H3: not rendered yet](images/rendering-l.png) | ![Knitted fox, circular time: not rendered yet](images/rendering-l.png) |
| Clockwork | ![Clockwork, stock H3: not rendered yet](images/rendering-l.png) | ![Clockwork, circular time: not rendered yet](images/rendering-l.png) |
| Waves | ![Waves, stock H3: not rendered yet](images/rendering-l.png) | ![Waves, circular time: not rendered yet](images/rendering-l.png) |
| Train window | ![Train window, stock H3: not rendered yet](images/rendering-l.png) | ![Train window, circular time: not rendered yet](images/rendering-l.png) |
| Cyclist | ![Cyclist, stock H3: not rendered yet](images/rendering-l.png) | ![Cyclist, circular time: not rendered yet](images/rendering-l.png) |
| Jellyfish | ![Jellyfish, stock H3: not rendered yet](images/rendering-p.png) | ![Jellyfish, circular time: not rendered yet](images/rendering-p.png) |
| Lighthouse orbit | ![Lighthouse orbit, stock H3: not rendered yet](images/rendering-p.png) | ![Lighthouse orbit, circular time: not rendered yet](images/rendering-p.png) |
| Campfire | ![Campfire, stock H3: not rendered yet](images/rendering-p.png) | ![Campfire, circular time: not rendered yet](images/rendering-p.png) |
| Potter's hands | ![Potter's hands, stock H3: not rendered yet](images/rendering-p.png) | ![Potter's hands, circular time: not rendered yet](images/rendering-p.png) |
| Tin drummer | ![Tin drummer, stock H3: not rendered yet](images/rendering-p.png) | ![Tin drummer, circular time: not rendered yet](images/rendering-p.png) |

## 6 Sound

> [!NOTE]
> **In plain words.** The sound loops too, and stays in sync with the picture. Rain and engines loop perfectly. A beat can, but may take a few tries. Speech keeps every word, but the sentence may start anywhere in the loop.

These tests came before the main study. They used 480x864 clips and 20 steps.

**No gap at the start of each lap.** This is the difference you are most likely to hear. All four stock clips measured here started quieter than they went on, and two started almost silent. On repeat, that becomes a dropout every lap. A loop has no beginning to be quiet at.

![Loudness of a carousel over two laps. Stock H3 drops to near silence for a fifth of a second at the join. With circular time the level carries straight on.](images/sound.png)

**Figure 6.** Loudness of a tin carousel over two laps.

| Scene | Stock H3 | Circular time |
|---|---|---|
| Paper boat: rain and running water | 3.5× | 1.0× |
| Knitted fox: footsteps and birdsong | 2.3× | 1.0× |
| Tin carousel: ticking and music box | 9.8× | 1.0× |

**A beat.** The prompt asked for a drum at one steady tempo.

- *Stock H3* played hits 0.22 seconds apart, then left a hole of 0.60 seconds at the join. It stumbles every lap. ([Three laps, with sound](video/drum-stock-3-laps.mp4))
- *Circular time, first seed:* the model fitted **exactly five bars** into the lap. Every bar lasts 0.99 seconds, including the one that crosses the join, to within a hundredth of a second. ([Three laps, with sound](video/drum-circular-3-laps.mp4))
- *Circular time, second seed:* no stumble at the join, but the drumming was uneven all the way round.

A beat loops only if a whole number of bars fits the lap, so an exact tempo can't be promised. At 120 beats a minute, a 119-frame loop holds 9.9 beats, and something has to give.

**A voice.** A fox was asked to say "The kettle is on, so come in and get warm." Speech recognition heard every word, in order, on every lap, with both seeds. What differed was where the sentence fell:

| Seed | What the file plays, from start to end |
|---|---|
| First | *The kettle is on, so come in and get warm.* |
| Second | *...and get warm. The kettle is on, so come in...* |

The second is still a perfect loop, with the sentence running straight across the join. But since no moment is the first, the model had no reason to start the sentence at the start of the file. **Any point in a loop can be its start:** set *plays* to 2 and cut out one lap from wherever you like.

**Melodies** were not tested.

**For gapless playback,** repeat the loop inside one file with *plays*. Video files store sound in small blocks, so the sound track rarely ends at exactly the same moment as the picture, and some players leave a tiny gap when they restart a file.

## 7 Limits

> [!NOTE]
> **In plain words.** A loop can't tell a story. Ask for something that is already going on and keeps going.

- **No build-up.** With no early or late, a scene can't work towards something.
- **Endings have to be undone.** If something leaves the picture, it has to come back somehow. The rolling ball was rendered to show what that looks like. (⏳ *Example to follow.*)
- **The model picks the rhythm.** Whatever repeats has to fit a whole number of times into the lap.
- **A hidden join is not the same as good motion.** The measures here show that the join doesn't stand out. They can't tell whether a walk looks natural.
- **One model.** Everything here is the stock H3 model. Finetunes should behave the same, since the method only changes how time is read, but they were not part of the study.

**The other method in the node.** *Layer shift* leaves the clock hands alone. Instead, each group of the model's layers cuts the circle open at a different place, so that where one group sees a gap, the others see ordinary neighbours. In an early trial of five clips on an 8-step community build, all three that started from a picture had a visible jump at one of the cuts, at 3.7 to 7.1 times an ordinary step. Section [5.4](#54-taking-the-method-apart) tests it on the stock model.

## 8 Related work

- **SpheRoPE** [2] makes seamless 360-degree panoramas with pretrained models by rounding the fast *width* frequencies to whole turns. It gives the slow frequencies 3D coordinates instead; here they round to zero.
- **Loopy** [3] loops video by shifting the time positions by a different amount in each layer, chosen by how much each layer cares about time. *Layer shift* is a plain version of that idea, with the layers split into even groups.
- **Mobius** [4] loops video by shifting the latents at every step. Turning the circle against the prompt is a relative of that.

What this report adds is putting these ideas together on H3's time axis, for picture and sound at once, along with the decode and the handling of timed references.

## 9 Reproducing this

| | |
|---|---|
| Model | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), no LoRAs |
| Software | ComfyUI 0.45.0 |
| Sampling | 30 steps, *res_multistep*, *beta* schedule, sigma shift 12 (video) and 3 (audio). Clips with an opening picture use *er_sde* |
| Length | 124, which gives stock clips of 124 frames and loops of 119, at 24 frames per second |
| Sizes | 864x480 and 480x864 for the measurements, 1344x768 and 768x1344 for the examples |
| Seeds | 1, 2 and 3 |
| Graphics card | One RTX 5090 |

The [T2V workflow](../example_workflows/h3_circular_loop_t2v.json) is the same graph with circular time in place. Measure your own loops with [`tests/measure_join.py`](../tests/measure_join.py). It works on smaller copies of the frames than the study does, so its numbers differ slightly.

## References

1. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
2. Hirschorn et al. *SpheRoPE.* 2026. [arXiv:2606.32033](https://arxiv.org/abs/2606.32033)
3. Dong et al. *Loopy.* 2026. [arXiv:2608.23090](https://arxiv.org/abs/2608.23090)
4. Bi et al. *Mobius.* 2025. [arXiv:2502.20307](https://arxiv.org/abs/2502.20307)

## Appendix

The prompts, as frozen before the study.

<details>
<summary>Knitted fox</summary>

```text
Side-on tracking shot at eye level, one continuous take. A small knitted fox made of thick orange and cream wool walks steadily to the right through an autumn wood built from felt, legs swinging in an even four-beat walk, tail swaying with each step. The camera travels beside it at exactly its speed while felt birches, ferns and toadstools slide past behind, soft morning light between the trunks, shallow depth of field. The walk is already under way at 0.00 seconds and keeps the same pace throughout.

Audio: soft, even footsteps in dry leaves and light birdsong. No music, no voices.
```

</details>

<details>
<summary>Clockwork</summary>

```text
Extreme macro shot, locked camera. The inside of an antique pocket watch: polished brass gears of different sizes turn against each other at steady speeds, teeth meshing cleanly, a blued-steel balance wheel swinging back and forth in an even rhythm, ruby bearings glinting in warm side light. Everything is already moving at 0.00 seconds and keeps exactly the same pace throughout.

Audio: a crisp, even mechanical ticking at one steady tempo. No music, no voices.
```

</details>

<details>
<summary>Waves</summary>

```text
Aerial drone shot looking straight down, locked camera. Turquoise sea meets a pale sand beach; line after line of white foam rolls in from the left, spreads into lace over the wet sand and slides back, one wave following another at an even pace. Bright midday sun, crisp natural detail, real footage. The waves are already rolling at 0.00 seconds and keep the same rhythm throughout.

Audio: the steady wash and hiss of surf. No music, no voices.
```

</details>

<details>
<summary>Train window</summary>

```text
View out of a moving train window, locked camera inside the carriage. Raindrops tremble on the glass; beyond it green hills, hedges, stone walls and scattered farmhouses stream past from right to left at one constant speed, near hedges fast and far hills slow, under a soft grey evening sky. A small lamp glows on the table by the window. The train is already moving at 0.00 seconds and never changes speed.

Audio: the steady rhythmic clatter of wheels on rails and a low, constant rumble. No music, no voices.
```

</details>

<details>
<summary>Cyclist</summary>

```text
Side-on tracking shot, one continuous take. A person in a yellow raincoat rides an old bicycle to the right along a wet city street at night, pedalling at one steady rhythm, wheels turning, coat hem fluttering. The camera travels beside them at exactly their speed while neon shop fronts, parked cars and lit windows slide past behind and shimmer on the wet road. Cinematic, realistic. The ride is already under way at 0.00 seconds and keeps the same pace throughout.

Audio: tyres hissing on wet asphalt, the soft whirr of the chain, steady light rain. No music, no voices.
```

</details>

<details>
<summary>Jellyfish</summary>

```text
Slow, dreamlike shot, locked camera. A large translucent jellyfish hangs in deep blue water, its glowing bell opening and closing in a slow, even pulse, long ribbon-like arms trailing and curling beneath it, tiny specks drifting past in shafts of light from above. The pulse is already going at 0.00 seconds and keeps the same rhythm throughout; the jellyfish stays in the middle of the picture.

Audio: a deep, constant underwater hum with soft bubbles. No music, no voices.
```

</details>

<details>
<summary>Lighthouse orbit</summary>

```text
One continuous orbit shot. The camera circles at a constant speed all the way round a tiny model lighthouse on a rocky island, standing on a wooden workbench, always looking at the lighthouse and always the same distance away; the workshop behind slides past, window, shelves, lamp, and comes round again. Miniature water glitters around the rocks and the little lamp glows. The orbit is already under way at 0.00 seconds and never slows or stops.

Audio: a quiet workshop, a soft constant hum and a slow, even creak. No music, no voices.
```

</details>

<details>
<summary>Campfire</summary>

```text
Close shot, locked camera. A campfire burns at night in a ring of stones, orange flames licking up around dark logs, embers pulsing, sparks rising one after another into the black air, warm light flickering on the stones and pine trunks behind. Realistic footage, rich detail. The fire is already burning at 0.00 seconds and burns evenly throughout, neither growing nor dying down.

Audio: steady crackle and soft roar of a wood fire. No music, no voices.
```

</details>

<details>
<summary>Potter's hands</summary>

```text
Close shot from the potter's own point of view, looking down, locked camera. One pair of hands, the left on the left side and the right on the right side, gently cups a small wet clay bowl spinning on a potter's wheel. The fingers stay still while the bowl turns smoothly at one constant speed, light sliding over its wet spiral grooves. Soft window light, a plain dark workshop floor below. Realistic, natural skin and clay. The wheel is already spinning at 0.00 seconds and keeps the same speed; the bowl keeps the same shape throughout.

Audio: the low, even hum of the wheel and soft wet sliding of clay. No music, no voices.
```

</details>

<details>
<summary>Tin drummer</summary>

```text
Close shot, locked camera. A wind-up tin robot plays a small snare drum in a toy workshop, its two sticks rising and falling in a strict, even beat, left, right, left, right, its key turning slowly on its back. It is already drumming at 0.00 seconds and keeps the same tempo throughout.

Audio: a dry snare drum hit on every beat at one steady tempo, evenly spaced, with no fills and no pauses. No music, no voices.
```

</details>

<details>
<summary>Rolling ball</summary>

```text
Locked camera, side view of a plain wooden table in front of a pale wall. A red rubber ball rolls in from the left edge of the picture, crosses the empty table, drops off the right end and is gone. The table stays empty afterwards.

Audio: the ball rolling on wood, then a bounce on the floor, then silence. No music, no voices.
```

</details>
