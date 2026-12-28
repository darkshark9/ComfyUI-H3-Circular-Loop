"""MiniMax H3 one-pass loops for ComfyUI: a clip generated on a ring of time, so it has no first or last frame.

  darkshark's H3 Circular Time Encoder  (MiniMaxH3LoopTime)
      model + AV latent -> the model with its time axis closed into a ring, and the latent cut
      to a whole number of the VAE's 17-frame chunks (17n frames, not 17n+5).
  darkshark's H3 Circular Time Decoder  (MiniMaxH3LoopDecode)
      the sampled latent -> frames and sound, decoded around the ring.

The long version, with pictures and measurements, is docs/how-it-works.md:
https://github.com/darkshark9/ComfyUI-H3-Circular-Loop

THE RING
--------
H3 is a transformer that sees time ONLY through its rotary positions: attention between two tokens
depends on the angles f * (t1 - t2), for 16 frequencies f = 10000^(-i/16). Round every f to a whole
number of turns per loop,

    f' = round(f * P / 2pi) * 2pi / P        (P = the loop's length on H3's time axis)

and an angle after one lap is the angle at the start. The last frame is then exactly as close to
the first as any frame is to its neighbour, in every layer and at every step. It costs nothing:
same tokens, same steps.

One thing can still tell where the clip "starts": the prompt. Text (and reference) rows sit just
before frame 0 on the same axis, so from them frame 0 is the first frame after the prompt, ring or
no ring. They cannot join the ring, so the ring is turned against them instead: every step turns
all of it, still included, by a different whole number of chunks (`ring_turn`). Frames keep their
exact relation to each other, and the start as the prompt sees it falls somewhere else each step,
on no frame twice until every chunk had it.

References with a timeline of their own cannot be left behind by that turn. H3 ties moment i of a
reference clip or track to moment i of the shot (that is how it copies a motion, edits a clip or
reuses a beat), and turning the shot alone would tie it to a different moment every step. So the
first lap of a clip or audio reference goes on a ring of its own, beside the loop's, and turns with
it (`references`: "in step"): i stays tied to i by H3's own angle, and past the end of the lap the
reference comes round too. What is longer than the loop - most of a 30 s voice sample - stays where
H3 put it. "free" leaves all of it there, for a reference that should lend a look or a voice and no
timing. A still has one moment and stays put, like the text.

What the rounding does to the model: a frequency moves by at most pi/P, so the phase between two
tokens moves by at most pi * distance / P. On a 119-frame loop that averages 0.21 rad between
frames a second apart. Longer loops move it less (0.10 at 255 frames). The slowest 8 of the 16
make under a third of a turn in 5 s, round to zero and stop saying "early" or "late", which is
the point. Text and still-reference rows keep their own positions.

`layer shift` is the other way to do it: every layer keeps H3's own frequencies and an ordinary
start and end, but the cut falls on a different chunk in different layers (the first layers keep it
at frame 0), so no seam is common to all. It is kept as an experiment; circular looped better.

PRIOR WORK
----------
SpheRoPE (arXiv 2606.32033) closes 360-degree panoramas in pretrained DiTs by rounding the fast
width frequencies to whole turns; it gives the slow ones 3D coordinates, where this lets them round
to zero. Loopy (arXiv 2608.23090) closes video loops by shifting the temporal rope per layer, by
each layer's measured influence; `layer shift` is a plain version of that, in even groups. Mobius
(arXiv 2502.20307) shifts the latents of a loop at every step; `ring_turn` turns the positions.

THE GRIDS
---------
Video: tokens come in chunks of 5 covering (1,4,4,4,4) frames, which the VAE encodes and decodes
independently. A ring must close on a chunk boundary: n chunks, 5n tokens, 17n frames. The usual
17n+5 length is n chunks plus the 2 tokens that let the last chunk blend out; on a ring those 2
tokens are the first chunk's own.
Audio: 40 steps/s against 5/3 steps per frame, so 17n frames are 28.33n steps, whole only when n
is a multiple of 3. Otherwise the nearest whole number of steps is spread evenly over the ring
(under 0.3% off for any loop of 51+ frames) and the decoded sound is resampled to the exact length.

DECODE
------
The causal VAE decodes each chunk with the next chunk's first 2 tokens and blends 5 frames across
every boundary. Decoding [last chunk | ring | first 2 tokens] and keeping the ring's own frames
gives the wrap that same blend, from the same tokens: it is one more chunk boundary, not a seam.
Sound is decoded with AUDIO_PAD steps of wrap on both sides, and resampled by FFT, which treats
its input as periodic - here that is exactly true.

tests/prove_ring.py and tests/prove_decode.py check both claims on ComfyUI's own H3 code and VAEs.
"""

import logging
import math

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.patcher_extension
from comfy.ldm.minimax.model import (
    FRAME_PER_TOKEN, FRAME_RESCALE, MiniMaxH3Model, PackedLayout, rope_rotation_table)

log = logging.getLogger("h3_loop_time")
log.info("h3_loop_time: node loading (MiniMaxH3LoopTime, MiniMaxH3LoopDecode)")

FPS = 24
CHUNK_TOKENS = len(FRAME_PER_TOKEN)          # 5
CHUNK_FRAMES = sum(FRAME_PER_TOKEN)          # 17
CHUNK_SPAN = FRAME_RESCALE * CHUNK_FRAMES    # 28.33 units of H3's time axis
OVERLAP_TOKENS = 2                           # the causal decoder's look-ahead into the next chunk
MIN_CHUNKS = 3                               # 51 frames; a shorter ring rounds the frequencies too far
AUDIO_PAD = 32                               # latent steps of wrap either side of the audio decode
SAMPLES_PER_STEP = 800                       # 32 kHz, 40 steps/s

ON_THE_RING = ("audio", "video", "cond", "cond_audio")  # rows on the clip's own timeline
TIMED_REFS = ("ref_img", "ref_audio")  # reference rows; a still's all share one moment, a clip's do not
METHODS = ["circular", "layer shift"]
REFERENCES = ["in step", "free"]
WRAPPER_KEY = "ccs_h3_loop_time"


def ring_span(chunks):
    return CHUNK_SPAN * chunks


def ring_audio_steps(chunks):
    return round(ring_span(chunks))


def snap_frequencies(freqs, span):
    """Each frequency moved to the nearest one that makes whole turns over `span`."""
    turn = 2.0 * math.pi / span
    return torch.round(freqs / turn) * turn


def ring_turn(step, chunks):
    """How many chunks the ring is turned against the prompt at this step. Golden-ratio order: steps
    that follow each other are far apart, and each run of `chunks` steps visits every chunk once."""
    places = [i * 0.6180339887498949 % 1.0 for i in range(chunks)]
    return sorted(places).index(places[step % chunks])


def _av_streams(latent, who):
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2:
        raise ValueError(f"{who} expects a MiniMax H3 AV latent (video and audio together)")
    video, audio = samples.tensors
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(f"{who} expects a MiniMax H3 video latent, got shape {tuple(video.shape)}")
    return video, audio


def loop_latent(latent):
    """The AV latent cut to whole chunks: (latent, chunks)."""
    if latent.get("noise_mask") is not None:
        raise ValueError("darkshark's H3 Circular Time Encoder does not take a masked latent: a loop has no head or tail to hold")
    video, audio = _av_streams(latent, "darkshark's H3 Circular Time Encoder")
    chunks = video.shape[2] // CHUNK_TOKENS
    if chunks < MIN_CHUNKS:
        raise ValueError(f"a one-pass loop needs at least {MIN_CHUNKS * CHUNK_FRAMES} frames, "
                         f"this latent makes {chunks * CHUNK_FRAMES}")
    steps = ring_audio_steps(chunks)
    if audio.shape[-1] < steps:
        raise ValueError(f"the audio latent has {audio.shape[-1]} steps, the loop needs {steps}")
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor(
        (video[:, :, :chunks * CHUNK_TOKENS].clone(), audio[..., :steps].clone()))
    return out, chunks


class LoopTime:
    """The time axis of one patched model. `wrap` runs around each forward and names the packed
    layout; `rope_freqs` stands in for the model's own while it runs."""

    def __init__(self, diffusion_model, method, references="in step"):
        self.dm = diffusion_model
        self.method = method
        self.references = references
        self.layers = len(diffusion_model.blocks)
        self.layout = None
        self.dtype = None
        self.tables = None
        self.used = False
        self.turn = 0
        self.offset = 0  # added to every turn; the proof uses it, a run leaves it at 0

    # one forward

    def wrap(self, executor, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        payload = dict(minimax_payload or {})
        t, h, w = x[0].shape[2], (x[0].shape[3] + 1) // 2 * 2, (x[0].shape[4] + 1) // 2 * 2
        want = (context.shape[1], t, h, w, x[1].shape[-1])
        layout = payload.get("layout")
        if layout is None or layout.signature != want:  # the model would build its own; it must be this one
            layout = PackedLayout(*want, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
            payload["layout"] = layout
        self.layout, self.dtype, self.used = layout, context.dtype, False
        sigmas, step = transformer_options.get("sample_sigmas"), 0
        if sigmas is not None:
            step = int((sigmas - (timestep.flatten()[0] / 1000.0).to(sigmas)).abs().argmin())
        self.turn = self.offset + ring_turn(step, max(t // CHUNK_TOKENS, 2))
        try:
            out = executor(x, timestep, context, transformer_options, minimax_payload=payload, **kwargs)
        finally:
            self.layout = self.tables = None
        if not self.used:
            raise RuntimeError("darkshark's H3 Circular Time Encoder: this ComfyUI's H3 model no longer reads rope_freqs, so the "
                               "clip would not loop. The node needs updating for this version.")
        return out

    def ring_rows(self, layout, device):
        """(row index, position on the ring, that ring's origin, ring span) of every row that goes round."""
        latent_t, audio_t = layout.signature[1], layout.signature[4]
        if latent_t % CHUNK_TOKENS:
            raise ValueError("darkshark's H3 Circular Time Encoder: the sampled latent is not the loop's own. Wire this node's "
                             "latent output into the sampler, not the conditioning node's.")
        span = ring_span(latent_t // CHUNK_TOKENS)
        time = layout.position_ids[:, 0]
        origin = next(float(time[a]) for a, _, kind in layout.segments if kind == "video")
        rows, places, origins = [], [], []
        for a, b, kind in layout.segments:
            index = torch.arange(a, b)
            if kind in ON_THE_RING:
                start = origin
                place = time[a:b] - start
            elif kind in TIMED_REFS and self.references == "in step" and float(time[a:b].max()) > float(time[a]):
                start = float(time[a])
                place = time[a:b] - start
            else:
                continue
            if kind in ("audio", "ref_audio"):
                place = place * (span / audio_t)  # a whole number of steps, spread evenly over the ring
            if kind in TIMED_REFS:
                first_lap = place < span - 1e-6
                index, place = index[first_lap], place[first_lap]
            elif float(place.max()) >= span - 1e-6:
                raise ValueError("darkshark's H3 Circular Time Encoder: a guide frame sits past the end of the loop. A loop has no "
                                 "last frame: leave last_frame empty.")
            rows.append(index)
            places.append(place)
            origins.append(torch.full_like(place, start))
        return torch.cat(rows).to(device), torch.cat(places).to(device), torch.cat(origins).to(device), span

    def rope_freqs(self, position_ids, device):
        """The model's own [S, 96] angles with the time third of the ring's rows replaced."""
        own = type(self.dm).rope_freqs(self.dm, position_ids, device)
        if self.layout is None or position_ids is not self.layout.position_ids:
            return own
        rows, place, origin, span = self.ring_rows(self.layout, device)
        freqs = comfy.model_management.cast_to(self.dm.rope.inv_freq, device=device).double()
        n, half = freqs.shape[0], own.shape[-1] // 2

        def with_time(angles):
            table = own.clone()
            angles = angles.remainder(2.0 * math.pi).to(table.dtype)  # one lap on, the same bits
            table[rows, :n] = angles
            table[rows, half:half + n] = angles
            return table

        self.used = True
        if self.method == "circular":
            place = place + self.turn * CHUNK_SPAN
            return with_time(origin[:, None] * freqs + place[:, None] * snap_frequencies(freqs, span))

        chunks = self.layout.signature[1] // CHUNK_TOKENS
        self.tables = []
        for g in range(chunks):
            moved = place - g * CHUNK_SPAN
            moved = torch.where(moved < -1e-6, moved + span, moved)
            self.tables.append(rope_rotation_table(with_time((origin + moved)[:, None] * freqs), self.dtype))
        return own

    # layer shift only

    def layer_group(self, layer, chunks):
        return layer * chunks // self.layers

    def block_patch(self, layer, inner):
        """Hand block `layer` its own table, through whatever patch already holds the slot."""
        def patch(args, extra):
            if self.tables is not None:
                args = dict(args, rope_freqs=self.tables[self.layer_group(layer, len(self.tables))])
            return inner(args, extra) if inner is not None else extra["original_block"](args)
        return patch


def loop_model(model, method, references="in step"):
    if method not in METHODS:
        raise ValueError(f"unknown loop method {method!r}; one of {', '.join(METHODS)}")
    if references not in REFERENCES:
        raise ValueError(f"unknown reference timing {references!r}; one of {', '.join(REFERENCES)}")
    dm = model.get_model_object("diffusion_model")
    if not isinstance(dm, MiniMaxH3Model) or not hasattr(dm, "rope_freqs"):
        raise ValueError("darkshark's H3 Circular Time Encoder needs a MiniMax H3 video model")
    m = model.clone()
    ring = LoopTime(dm, method, references)
    m.add_object_patch("diffusion_model.rope_freqs", ring.rope_freqs)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, ring.wrap)
    if method == "layer shift":
        held = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for layer in range(ring.layers):
            m.set_model_patch_replace(ring.block_patch(layer, held.get(("double_block", layer))),
                                      "dit", "double_block", layer)
    return m


def decode_ring_frames(vae, video):
    """[1, 24, 5n, h, w] -> [17n, H, W, 3], every chunk boundary blended alike, the wrap included."""
    chunks = video.shape[2] // CHUNK_TOKENS
    # a decoder that attends across chunks (the Sol H3 VAE) needs more wrap than the stock one's look-ahead
    wide = bool(getattr(vae.first_stage_model, "noncausal", False))
    lead = 2 if wide else 1
    after = lead * CHUNK_TOKENS if wide else OVERLAP_TOKENS
    images = vae.decode(torch.cat([video[:, :, -lead * CHUNK_TOKENS:], video, video[:, :, :after]], dim=2))
    images = images.reshape(-1, *images.shape[-3:])
    first, count = lead * CHUNK_FRAMES, chunks * CHUNK_FRAMES
    if images.shape[0] < first + count:
        raise RuntimeError(f"the H3 VAE returned {images.shape[0]} frames, the loop needs {first + count}")
    return images[first:first + count]


def resample_ring(wave, length):
    """Band-limited resample of one period of a periodic signal to `length` samples."""
    have = wave.shape[-1]
    if have == length:
        return wave
    return torch.fft.irfft(torch.fft.rfft(wave.double()), n=length).mul_(length / have).to(wave.dtype)


def decode_ring_audio(audio_vae, audio, frames):
    """[1, 32, 2, A] -> one period of stereo sound, exactly as long as the picture."""
    steps = audio.shape[-1]
    pad = min(AUDIO_PAD, steps)
    wave = audio_vae.decode(torch.cat([audio[..., -pad:], audio, audio[..., :pad]], dim=-1)).movedim(-1, 1)
    wave = wave[..., pad * SAMPLES_PER_STEP:(pad + steps) * SAMPLES_PER_STEP]
    rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 32000))
    wave = resample_ring(wave, round(frames / FPS * rate))
    # ComfyUI's own VAE Decode Audio levelling
    std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    return {"waveform": wave / std, "sample_rate": rate}


class MiniMaxH3LoopTime:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The H3 model, after its LoRAs and its sigma shift."}),
            "latent": ("LATENT", {"tooltip": "The AV latent of MiniMax H3 Image to Video or Reference to Video. "
                                             "Its 17n+5 frames become a loop of 17n. Leave last_frame empty."}),
            "method": (METHODS, {"default": "circular", "tooltip":
                       "circular: time itself is a ring, in every layer. layer shift: each layer keeps an ordinary "
                       "timeline, cut at a different chunk."}),
        }, "optional": {
            "references": (REFERENCES, {"default": "in step", "tooltip":
                           "Clip and audio references only. in step: each moment of the reference stays tied to the same "
                           "moment of the loop, so its motion or beat can be followed. free: it lends look or voice, "
                           "not timing."}),
        }}

    RETURN_TYPES = ("MODEL", "LATENT", "INT")
    RETURN_NAMES = ("model", "latent", "frames")
    FUNCTION = "apply"
    CATEGORY = "video/minimax"
    DESCRIPTION = ("Close MiniMax H3's time axis into a ring, so one render loops with no start or end. Wire both "
                   "outputs into the sampler and decode with darkshark's H3 Circular Time Decoder.")

    def apply(self, model, latent, method, references="in step"):
        looped, chunks = loop_latent(latent)
        frames = chunks * CHUNK_FRAMES
        log.info("h3_loop_time: %d frames (%.2f s) on a ring, method %s", frames, frames / FPS, method)
        return (loop_model(model, method, references), looped, frames)


class MiniMaxH3LoopDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The sampled latent of a darkshark's H3 Circular Time Encoder run."}),
            "vae": ("VAE", {"tooltip": "The H3 video VAE."}),
            "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
            "plays": ("INT", {"default": 1, "min": 1, "max": 16,
                              "tooltip": "How many times the loop repeats in the delivered clip."}),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("frames", "audio")
    FUNCTION = "decode"
    CATEGORY = "video/minimax"
    DESCRIPTION = "Decode a one-pass H3 loop around its wrap, picture and sound."

    def decode(self, samples, vae, audio_vae, plays):
        video, audio = _av_streams(samples, "darkshark's H3 Circular Time Decoder")
        if video.shape[2] % CHUNK_TOKENS:
            raise ValueError("darkshark's H3 Circular Time Decoder expects the latent of a darkshark's H3 Circular Time Encoder run "
                             f"(a multiple of {CHUNK_TOKENS} video tokens), got {video.shape[2]}")
        images = decode_ring_frames(vae, video)
        sound = decode_ring_audio(audio_vae, audio, images.shape[0])
        if plays > 1:
            images = images.repeat(plays, 1, 1, 1)
            sound["waveform"] = sound["waveform"].repeat(1, 1, plays)
        return (images, sound)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3LoopTime": MiniMaxH3LoopTime,
    "MiniMaxH3LoopDecode": MiniMaxH3LoopDecode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3LoopTime": "darkshark's H3 Circular Time Encoder",
    "MiniMaxH3LoopDecode": "darkshark's H3 Circular Time Decoder",
}
