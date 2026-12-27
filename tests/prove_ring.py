r"""Prove the one-pass loop's ring on ComfyUI's own H3 code. CPU only: no server, no GPU, no DiT
weights, nothing queued.

    python tests/prove_ring.py path/to/ComfyUI        (with the Python that runs ComfyUI)

The claim under test: with MiniMaxH3LoopTime the clip has no first or last frame. A clip with no
special frame has one exact signature - start from noise rolled k chunks round the ring, turn the
ring k chunks further against the prompt, and the finished clip is the same clip rolled k chunks.
(The turn is part of it: text and references sit still beside the ring, so they do see a frame 0;
the node moves it every step.) So a small random-weight H3 (comfy's MiniMaxH3
class, its layout, its rope, its audio carry) is sampled twice through comfy's own guider and
sampler, and the two results are compared. The stock model has to FAIL the same comparison, or it
would prove nothing. A random model says nothing about how good the motion looks.
"""
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.path.normpath(os.path.join(HERE, "..", "comfyui_h3_loop_time.py"))
if len(sys.argv) != 2:
    sys.exit("usage: python tests/prove_ring.py path/to/ComfyUI")
COMFY = os.path.abspath(sys.argv[1])
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, COMFY)
os.chdir(COMFY)

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import importlib.util  # noqa: E402

import torch  # noqa: E402

assert not torch.cuda.is_available()
torch.set_grad_enabled(False)
import comfy.model_patcher  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.supported_models  # noqa: E402
from comfy.ldm.minimax.model import FRAME_RESCALE  # noqa: E402

spec = importlib.util.spec_from_file_location("h3_loop_time", NODE)
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)

FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILED.append(name)


def rel(a, b):
    return float((a - b).norm() / b.norm())


# a small H3, random weights ---------------------------------------------------------------------

STEPS = 3
UNET = {"image_model": "minimax_h3", "hidden_size": 256, "num_layers": 4, "token_refiner_num_layers": 1,
        "num_attention_heads": 2, "attention_head_dim": 128, "ffn_hidden_size": 384, "text_dim": 64,
        "time_embed_hidden_size": 64, "time_embed_dim": 48}


def small_h3():
    torch.manual_seed(7)
    config = comfy.supported_models.MiniMaxH3(dict(UNET))
    config.set_inference_dtype(torch.float32, None)
    base = config.get_model({}, device="cpu")
    # attention here has to look at POSITION, or no test of the time axis could fail: every row gets a
    # common component (the patch biases) and keys are read out like queries, so a pair's score is
    # mostly the rope's own cos(f * distance)
    for name, p in base.diffusion_model.named_parameters():
        if "norm" in name and p.ndim == 1:
            p.data = torch.ones_like(p)
        elif p.ndim == 1:
            p.data = torch.randn_like(p) * (3.0 if "patch_proj" in name else 0.0)
        else:
            p.data = torch.randn_like(p) / math.sqrt(p.shape[-1]) * (3.0 if "adaln" in name else 1.0)
        if "qkv_proj" in name:
            third = p.shape[0] // 3
            p.data[third:2 * third] = p.data[:third]
    base.diffusion_model.rope.inv_freq.copy_(10000.0 ** (-torch.arange(16, dtype=torch.float32) / 16))
    return comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def timed_refs(turned_by=0):
    """A still, a clip with its soundtrack as long as the loop, and a track of 1.5 loops."""
    g = torch.Generator().manual_seed(4)
    clip, sound = torch.randn(1, 24, 5 * CHUNKS, 4, 6, generator=g), torch.randn(1, 32, 2, STEPS_A, generator=g)
    long = torch.randn(1, 32, 2, STEPS_A * 3 // 2, generator=g)
    by = STEPS_A * turned_by // CHUNKS
    long = torch.cat([torch.roll(long[..., :STEPS_A], by, 3), long[..., STEPS_A:]], 3)  # past one lap it stays put
    return [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.randn(1, 24, 1, 4, 4, generator=g)},
            {"kind": "video_audio", "latent_t": 5 * CHUNKS, "latent_h": 4, "latent_w": 6, "ref_audio_t": STEPS_A,
             "latent": torch.roll(clip, 5 * turned_by, 2), "audio_latent": torch.roll(sound, by, 3)},
            {"kind": "audio", "ref_audio_t": long.shape[-1], "audio_latent": long}]


def conditioning(keyframe_at=None, ref=False, text_len=37, refs=None):
    g = torch.Generator().manual_seed(3)
    extra = {}
    if keyframe_at is not None:
        extra["minimax_keyframes"] = [{"resolved_frame_index": keyframe_at,
                                       "latent": torch.randn(1, 24, 1, 6, 8, generator=g)}]
    if ref:
        extra["minimax_refs"] = [{"kind": "image", "latent_h": 4, "latent_w": 4,
                                  "latent": torch.randn(1, 24, 1, 4, 4, generator=g)}]
    if refs is not None:
        extra["minimax_refs"] = refs
    return [[torch.randn(1, text_len, 64, generator=g), extra]]


def sample(model, latent, noise, cond, steps=STEPS, sampler="euler"):
    guider = comfy.samplers.CFGGuider(model)
    guider.inner_set_conds({"positive": cond})
    guider.set_cfg(1.0)
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
    return guider.sample(noise, latent["samples"], comfy.samplers.sampler_object(sampler), sigmas, seed=0, disable_pbar=True).tensors


def rolled(streams, chunks_by, chunks):
    v, a = streams
    steps = a.shape[-1] * chunks_by / chunks
    assert steps == int(steps), "pick a roll that is a whole number of audio steps"
    return [torch.roll(v, 5 * chunks_by, 2), torch.roll(a, int(steps), 3)]


CHUNKS, BY, STEPS_A = 6, 3, 170  # 102 frames; 3 chunks = 85 audio steps exactly
core_latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros(1, 24, 5 * CHUNKS + 2, 6, 8),
                                                            torch.zeros(1, 32, 2, round((17 * CHUNKS + 5) / 24 * 40))))}
stock = small_h3()
g = torch.Generator().manual_seed(11)
nest = comfy.nested_tensor.NestedTensor


def ring_of(model):
    return model.object_patches["diffusion_model.rope_freqs"].__self__


print("== the ring, through comfy's sampler ==")
model, latent, frames = lt.MiniMaxH3LoopTime().apply(stock, core_latent, "circular")
v0, a0 = latent["samples"].tensors
check("17n+5 latent becomes 17n", (v0.shape[2], a0.shape[-1], frames) == (30, 170, 102),
      f"{v0.shape[2]} tokens, {a0.shape[-1]} audio steps, {frames} frames")
noise = [torch.randn(v0.shape, generator=g), torch.randn(a0.shape, generator=g)]
turned = rolled(noise, BY, CHUNKS)
for label, c0, c1, sampler in (("text only", conditioning(), conditioning(), "euler"),
                               ("still at frame 0", conditioning(0), conditioning(17 * BY), "res_multistep"),
                               ("still + reference", conditioning(0, True), conditioning(17 * BY, True), "euler"),
                               ("still, clip and audio references in step", conditioning(refs=timed_refs()),
                                conditioning(refs=timed_refs(BY)), "euler")):
    one = sample(model, latent, nest(noise), c0, sampler=sampler)
    ring_of(model).offset = -BY  # content moved k chunks on, so the prompt's frame 0 has to move with it
    two = sample(model, latent, nest(turned), c1, sampler=sampler)
    ring_of(model).offset = 0
    want = rolled(one, BY, CHUNKS)
    ev, ea = rel(two[0], want[0]), rel(two[1], want[1])
    check(f"{label}, {sampler}: the clip rolls with its noise", ev < 1e-4 and ea < 1e-4, f"video {ev:.1e}, audio {ea:.1e}")
    s1, s2 = (sample(stock, latent, nest(n), c, sampler=sampler) for n, c in ((noise, c0), (turned, c1)))
    sv = rel(s2[0], rolled(s1, BY, CHUNKS)[0])
    check(f"{label}, {sampler}: stock H3 does not", sv > 1e-3 and sv > 100 * ev, f"video {sv:.1e}, {sv / ev:.0f}x the ring's")

free, _, _ = lt.MiniMaxH3LoopTime().apply(stock, core_latent, "circular", "free")
for label, m, turned_refs in (("free: the clip rolls with its noise alone", free, 0),):
    one = sample(m, latent, nest(noise), conditioning(refs=timed_refs()))
    ring_of(m).offset = -BY
    two = sample(m, latent, nest(turned), conditioning(refs=timed_refs(turned_refs)))
    ring_of(m).offset = 0
    ev, ea = rel(two[0], rolled(one, BY, CHUNKS)[0]), rel(two[1], rolled(one, BY, CHUNKS)[1])
    check(label, ev < 1e-4 and ea < 1e-4, f"video {ev:.1e}, audio {ea:.1e}")
    kept = sample(model, latent, nest(noise), conditioning(refs=timed_refs()))
    check("in step and free are different renders", rel(one[0], kept[0]) > 1e-4, f"{rel(one[0], kept[0]):.1e}")
stills = [sample(m, latent, nest(noise), conditioning(0, True)) for m in (model, free)]
check("with stills alone the two are the same render", torch.equal(stills[0][0], stills[1][0]))

shifted, _, _ = lt.MiniMaxH3LoopTime().apply(stock, core_latent, "layer shift")
out = sample(shifted, latent, nest(noise), conditioning(0))
check("layer shift samples through its block patches", bool(torch.isfinite(out[0]).all()) and not torch.equal(
    out[0], sample(stock, latent, nest(noise), conditioning(0))[0]))

turns = {n: [lt.ring_turn(i, n) for i in range(n)] for n in range(3, 85)}
check("every chunk is the prompt's frame 0 once per lap of steps", all(sorted(t) == list(range(n)) for n, t in turns.items()),
      f"7 chunks: {turns[7]}")
gaps = {n: min(min((a - b) % n, (b - a) % n) for a, b in zip(t, t[1:])) / n for n, t in turns.items()}
check("consecutive steps turn it at least a fifth of a lap", min(gaps.values()) >= 0.2, f"least {min(gaps.values()):.2f}")
seen = []
ring = ring_of(model)
real = ring.rope_freqs
stub = lt.LoopTime(stock.model.diffusion_model, "circular")
for i, sigma in enumerate(torch.linspace(1, 0, 9)[:8]):
    try:
        stub.wrap(lambda *a, **k: seen.append(stub.turn), [v0, a0], sigma[None] * 1000, torch.zeros(1, 37, 256),
                  {"sample_sigmas": torch.linspace(1, 0, 9)})
    except RuntimeError:  # the stand-in model never asks for angles
        pass
check("the turn follows the sampler's step", seen == [lt.ring_turn(i, CHUNKS) for i in range(8)], str(seen))

print("== the patch leaves the rest alone ==")
model, latent, _ = lt.MiniMaxH3LoopTime().apply(stock, core_latent, "circular")
noise_n = nest(noise)
before = sample(stock, latent, noise_n, conditioning(0))
sample(model, latent, noise_n, conditioning(0))
after = sample(stock, latent, noise_n, conditioning(0))
check("the unpatched model is untouched by a loop run", torch.equal(before[0], after[0]) and torch.equal(before[1], after[1]))

dm = stock.model.diffusion_model
from comfy.ldm.minimax.model import PackedLayout  # noqa: E402

lay = PackedLayout(37, 30, 6, 8, 170, keyframes=conditioning(0)[0][1]["minimax_keyframes"],
                   refs=conditioning(None, True)[0][1]["minimax_refs"])
ring = lt.LoopTime(dm, "circular")
ring.layout, ring.dtype = lay, torch.float32
mine, own = ring.rope_freqs(lay.position_ids, "cpu"), dm.rope_freqs(lay.position_ids, "cpu")
off = torch.cat([torch.arange(a, b) for a, b, k in lay.segments if k in ("text", "ref_img")])
on = torch.cat([torch.arange(a, b) for a, b, k in lay.segments if k not in ("text", "ref_img")])
space = torch.cat([torch.arange(16, 48), torch.arange(64, 96)])
check("text and reference rows keep H3's own angles", torch.equal(mine[off], own[off]))
check("height and width angles are H3's own everywhere", torch.equal(mine[:, space], own[:, space]))
check("both rope halves agree", torch.equal(mine[:, :48], mine[:, 48:]))
span = lt.ring_span(CHUNKS)
f = dm.rope.inv_freq.double()
snapped = lt.snap_frequencies(f, span)
turns = snapped * span / (2 * math.pi)
check("every frequency makes whole turns", float((turns - turns.round()).abs().max()) < 1e-9, str([int(round(t)) for t in turns.tolist()]))
check("no frequency moves more than half a turn a lap", float((snapped - f).abs().max()) <= math.pi / span + 1e-12)

lens = {n: (lt.ring_audio_steps(n), lt.ring_span(n)) for n in range(3, 85)}
check("audio steps fit the ring within 0.3% at every length", max(abs(a - s) / s for a, s in lens.values()) < 0.003)

print("== references with a timeline ==")
lay = PackedLayout(37, 30, 6, 8, 170, refs=timed_refs())
own = dm.rope_freqs(lay.position_ids.double(), "cpu")[:, :16].double()
seg = {}
for a, b, kind in lay.segments:
    seg.setdefault(kind, []).append((a, b))
clip, sound, track = seg["ref_img"][1], seg["ref_audio"][0], seg["ref_audio"][1]
video, audio = seg["video"][0], seg["audio"][0]


def apart(table, a, b):  # the angle between two rows, on the circle
    d = (table[a] - table[b]).remainder(2 * math.pi)
    return torch.minimum(d, 2 * math.pi - d)


worst, seen_turns = 0.0, set()
for turn in range(CHUNKS):
    ring = lt.LoopTime(dm, "circular")
    ring.layout, ring.dtype, ring.turn = lay, torch.float32, turn
    mine = ring.rope_freqs(lay.position_ids, "cpu")[:, :16].double()
    for (t0, _), (r0, _), n, rows_t, rows_r in ((video, clip, 30, 12, 6), (audio, sound, 170, 1, 1), (audio, track, 170, 1, 1)):
        t, r = t0 + torch.arange(n) * rows_t, r0 + torch.arange(n) * rows_r
        lead = lay.position_ids[t0, 0] - lay.position_ids[r0, 0]
        want = (lead.double() * dm.rope.inv_freq.double()).remainder(2 * math.pi)
        got = (mine[t] - mine[r]).remainder(2 * math.pi)
        d = (got - want).abs()
        worst = max(worst, float(torch.minimum(d, 2 * math.pi - d).max()))
    seen_turns.add(tuple(round(float(x), 3) for x in mine[clip[0] + 6]))
check("at every turn, moment i of a clip or track keeps H3's own angle to moment i of the loop", worst < 1e-4, f"worst {worst:.1e} rad")
check("and the references do turn", len(seen_turns) == CHUNKS)
late = torch.arange(track[0] + 170, track[0] + 255)
still = torch.arange(*seg["ref_img"][0])
ring.turn = 2
mine = ring.rope_freqs(lay.position_ids, "cpu")
stockt = dm.rope_freqs(lay.position_ids, "cpu")
check("a track's sound past one lap, and the still, stay where H3 put them",
      torch.equal(mine[late], stockt[late]) and torch.equal(mine[still], stockt[still]))
ring = lt.LoopTime(dm, "circular", "free")
ring.layout, ring.dtype, ring.turn = lay, torch.float32, 2
mine = ring.rope_freqs(lay.position_ids, "cpu")
refs_rows = torch.cat([torch.arange(a, b) for a, b, k in lay.segments if k.startswith("ref")])
check("free leaves every reference row alone", torch.equal(mine[refs_rows], stockt[refs_rows]))
lay = PackedLayout(37, 30, 6, 8, 170, keyframes=conditioning(0)[0][1]["minimax_keyframes"],
                   refs=conditioning(None, True)[0][1]["minimax_refs"])

print("== layer shift ==")
sh = lt.LoopTime(dm, "layer shift")
sh.layout, sh.dtype = lay, torch.float32
sh.rope_freqs(lay.position_ids, "cpu")
va = next(a for a, b, k in lay.segments if k == "video")
rows = 6 * 8 // 4
cuts = []
for table in sh.tables:  # the frequency-1/1000 channel is monotone over a loop, so its one drop is the cut
    ang = torch.atan2(table[0, va::rows, 0, 12, 1, 0], table[0, va::rows, 0, 12, 0, 0])
    drop = (ang.diff() < 0).nonzero().flatten().tolist()
    cuts.append((drop[0] + 1) if drop else 0)
check("each group cuts at its own chunk", cuts == [0, 5, 10, 15, 20, 25], str(cuts))
sh.layers = 50
groups = [sh.layer_group(i, CHUNKS) for i in range(50)]
check("50 layers fill the groups evenly, the first keep the cut at frame 0",
      groups == sorted(groups) and groups[0] == 0 and {groups.count(k) for k in range(CHUNKS)} <= {8, 9})

print("== refusals ==")


def refuses(name, fn, words):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        check(name, words in str(exc), str(exc)[:90])
    else:
        check(name, False, "no error")


short = {"samples": nest((torch.zeros(1, 24, 12, 6, 8), torch.zeros(1, 32, 2, 65)))}
refuses("a clip under 51 frames", lambda: lt.loop_latent(short), "at least 51")
refuses("the conditioning node's own latent in the sampler",
        lambda: sample(model, core_latent, nest([torch.randn_like(t) for t in core_latent["samples"].tensors]),
                       conditioning(0)), "not the loop's own")
refuses("a last frame", lambda: sample(model, latent, noise_n, conditioning(17 * CHUNKS + 4)), "past the end of the loop")
refuses("a masked latent", lambda: lt.loop_latent(dict(core_latent, noise_mask=1)), "masked latent")


class Moved(type(dm)):
    pass


print("== rope_freqs ignored by a future ComfyUI ==")
probe = lt.LoopTime(dm, "circular")
refuses("a model that stops reading rope_freqs", lambda: probe.wrap(
    lambda x, *a, **k: x, [latent["samples"].tensors[0], latent["samples"].tensors[1]], torch.tensor([500.0]),
    torch.zeros(1, 37, 256)), "no longer reads rope_freqs")

print("\n" + (f"{len(FAILED)} FAILED: " + "; ".join(FAILED) if FAILED else "ALL PASS"))
sys.exit(bool(FAILED))
