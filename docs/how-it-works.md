# How the loop works

Most looping videos are ordinary clips that have been closed afterwards: with a crossfade, by playing them backwards, or by generating a bridge from the end back to the start. This does something else. It changes what "time" means to the model, so that the clip never has an end to hide.

It takes one render, with the same number of steps as an ordinary clip. Nothing is trained and no weights are changed.

## How the model knows what time it is

MiniMax H3 doesn't draw frame 1, then frame 2. It starts from noise for the whole clip and cleans up every frame together, with each frame looking at all the others.

The only thing that tells it which frames are neighbours is a timestamp, and that timestamp works like a set of clock hands. There are 16 of them, each turning at its own speed. The fastest goes round about 32 times in a 5-second clip. The slowest barely moves. When the model compares two frames, it sees how far each hand has turned between them. (This is rotary position encoding, or RoPE, along the time axis.)

In an ordinary clip, the hands end up somewhere different from where they started. So the last frame looks a long way from the first, and nothing pushes the two to match.

## Bending time into a ring

The fix is to change each hand's speed, very slightly, so that it makes a whole number of turns per loop:

```python
turn = 2 * pi / loop_length
frequency = round(frequency / turn) * turn
```

![The 16 clock hands after one lap. Stock H3's hands point in different directions; with circular time they all point straight up, and the 8 slowest have stopped.](images/clock-hands.png)

Now every hand is back at the top after one lap. The model cannot tell "one lap later" from "now", so the last frame is as close to the first as any frame is to its neighbour. This holds in every layer of the model, at every step.

![How near each frame looks to frame 0. For stock H3 it falls and stays low. With circular time it climbs back to 1 at the end of the lap.](images/nearness.png)

The 8 slowest hands would make less than half a turn in 5 seconds, so they round to zero and stop. Those are the hands that say "early in the clip" or "late in the clip", which is just what a loop should not have.

### What it costs

Each hand is off by at most half a turn over the whole loop. In a 5-second loop, two frames one second apart look about 0.2 radians (12 degrees) different from what the model was trained on, on average. Longer loops need less rounding.

The real price is the loss of "early" and "late". This suits steady, continuous motion. It does not suit a story that builds to an ending.

## The prompt can still see a start

The text sits on the same time axis, just before frame 0. It can't join the ring, because it isn't part of the clip. So from the prompt's point of view, frame 0 is still "the first one after me", and that could mark it as the beginning.

So the ring turns. At each sampling step, the whole clip is rotated against the prompt by a different amount. The frames keep their exact places relative to each other, but the one next to the prompt keeps changing. The order is chosen so that steps in a row are far apart and every position gets its turn.

## Decoding round the corner

H3's video decoder works in blocks of 17 frames and blends each block into the next. A plain decode has nothing before the first block and nothing after the last, so the join would get no blend, even if everything up to that point were perfect.

The loop decoder puts a copy of the last block in front and the start of the first block behind, decodes the lot, and keeps the middle. The join then gets the same blend as every other block boundary. The sound is handled the same way.

This is also why loops come in multiples of 17 frames, and why the loop is 5 frames shorter than the length you ask for.

## References with a timeline

A reference picture has no timing, so it stays beside the ring, like the text. A reference clip is different: H3 ties moment 3 of the clip to moment 3 of the video, which is how it copies a movement. If only the video turned, that tie would break at every step. So a reference clip or sound gets a ring of its own, and the two turn together. Set `references` to *free* to switch that off and borrow only a look or a voice.

## Does it hold up?

### In theory: exactly

If a clip really has no first frame, then starting from the same noise shifted along the ring must give the same clip, shifted by the same amount. That is a test with a yes or no answer, and [`tests/prove_ring.py`](../tests/prove_ring.py) runs it on ComfyUI's own H3 code, with a small random-weight model.

| | Difference from a perfect shift |
|---|---|
| Circular time | 0.00000016, which is rounding error |
| Stock H3 | 0.0018, over 10,000 times more |

[`tests/prove_decode.py`](../tests/prove_decode.py) does the same with the real video and audio decoders. The picture matches exactly, and the sound to 3 parts in a million.

### In practice

The same prompt and seed, rendered with stock H3 and with circular time. The number is the step from the last frame back to the first, compared with an ordinary step between two frames. 1 would be a perfect match with the rest of the clip.

![The jump at the join for three scenes. Boat 6.0 with stock H3 and 1.5 with circular time, fox 4.9 and 1.1, carousel 2.8 and 1.0.](images/join.png)

| Scene | Stock H3 | Circular time |
|---|---|---|
| A paper boat on a stream | 6.0× | 1.5× |
| A knitted fox walking | 4.9× | 1.1× |
| A tin carousel turning | 2.8× | 1.0× |

These are three scenes at 480x864, one seed each: enough to see the effect, not a benchmark. Render times were about the same, at roughly a minute each on an RTX 5090. At the workflows' full size of 768x1344, the boat with circular time measured 1.1× and took just under 3 minutes. You can measure your own loops with [`tests/measure_join.py`](../tests/measure_join.py).

The numbers say nothing about whether the motion looks good. That still depends on the prompt.

## The other method: layer shift

The node has a second method, `layer shift`. It leaves the clock hands alone. Instead, each group of layers cuts the ring open at a different place, so where one group sees a gap, the others see ordinary neighbours.

It works less well here. In a small trial of five clips on an 8-step community build, all three that started from a picture had a visible jump at one of the cuts, with steps 3.7 to 7.1 times an ordinary one. The two made from text alone were fine. It is included for anyone who wants to experiment.

## Prior work

The pieces here have been used before, and these papers are worth reading:

- **[SpheRoPE](https://arxiv.org/abs/2606.32033)** (Hirschorn et al., 2026) makes seamless 360-degree panoramas with pretrained models by rounding the fast *width* frequencies to whole turns. It gives the slow frequencies 3D coordinates instead; here they round to zero.
- **[Loopy](https://arxiv.org/abs/2608.23090)** (Dong et al., 2026) loops video by shifting the time positions by a different amount in each layer, based on how much each layer cares about time. `layer shift` is a plain version of that idea, with the layers simply split into even groups.
- **[Mobius](https://arxiv.org/abs/2502.20307)** (Bi et al., 2025) loops video by shifting the latents at every step. Turning the ring against the prompt is a relative of that.
