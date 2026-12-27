r"""Prove the one-pass loop's decode on the real H3 VAE weights. CPU only, nothing queued.

    python tests/prove_decode.py video|audio path/to/ComfyUI        (with the Python that runs ComfyUI)

It needs minimax_h3_video_vae_fp16.safetensors and minimax_h3_audio_vae_fp32.safetensors in models/vae.

If the wrap is one more chunk boundary, decoding a ring of latents rolled k chunks gives the same
clip rolled k chunks, wrap blend included. The plain decode is measured beside it and must fail.
Random latents at one small tile: this is about where frames come from, not what they show.
"""
import importlib.util
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.path.normpath(os.path.join(HERE, "..", "comfyui_h3_loop_time.py"))
if len(sys.argv) != 3 or sys.argv[1] not in ("video", "audio"):
    sys.exit("usage: python tests/prove_decode.py video|audio path/to/ComfyUI")
WHAT, COMFY = sys.argv[1], os.path.abspath(sys.argv[2])
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, COMFY)
os.chdir(COMFY)
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

assert not torch.cuda.is_available()
torch.set_grad_enabled(False)
torch.set_num_threads(8)
import comfy.sd  # noqa: E402

spec = importlib.util.spec_from_file_location("h3_loop_time", NODE)
lt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lt)
FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def load(name, keep=lambda k: True):
    t = time.time()
    with safe_open(os.path.join(COMFY, "models", "vae", name), "pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys() if keep(k)}
        vae = comfy.sd.VAE(sd=sd, metadata=f.metadata(), device=torch.device("cpu"), dtype=torch.float32)
    print(f"{name}: {len(sd)} tensors in {time.time() - t:.0f} s", flush=True)
    return vae


g = torch.Generator().manual_seed(5)
if WHAT == "video":
    vae = load("minimax_h3_video_vae_fp16.safetensors", lambda k: not k.startswith(("encoder.", "quant_conv")))
    z = torch.randn(1, 24, 15, 2, 2, generator=g)
    t = time.time()
    one = lt.decode_ring_frames(vae, z)
    check("3 chunks decode to 51 frames", tuple(one.shape) == (51, 32, 32, 3), f"{tuple(one.shape)}, {time.time() - t:.0f} s")
    two = lt.decode_ring_frames(vae, torch.roll(z, 5, 2))
    err = float((two - torch.roll(one, 17, 0)).abs().max())
    check("rolled latents decode to the rolled clip, wrap included", err < 1e-4, f"worst pixel {err * 255:.4f}/255")
    # the plain way: 5n+2 tokens decoded straight, the ring's frames cut out of it
    plain = vae.decode(torch.cat([z, z[:, :, :2]], 2)).reshape(-1, 32, 32, 3)[:51]
    diff = (plain - one).abs().amax(dim=(1, 2, 3))
    check("a plain decode differs exactly in the wrap's 5 blended frames",
          float(diff[5:].max()) < 1e-4 and float(diff[1:5].min()) > 1e-2,
          " ".join(f"{d * 255:.0f}" for d in diff[:7].tolist()) + " /255 on frames 0-6")
else:
    vae = load("minimax_h3_audio_vae_fp32.safetensors")
    for chunks, by in ((6, 3), (7, None)):
        steps, frames = lt.ring_audio_steps(chunks), 17 * chunks
        z = torch.randn(1, 32, 2, steps, generator=g) * 0.7
        t = time.time()
        one = lt.decode_ring_audio(vae, z, frames)
        w, sr = one["waveform"], one["sample_rate"]
        check(f"{chunks} chunks: sound is exactly the picture's length", w.shape == (1, 2, round(frames / 24 * sr)),
              f"{w.shape[-1]} samples, {time.time() - t:.0f} s")
        if by:
            roll = steps * by // chunks
            two = lt.decode_ring_audio(vae, torch.roll(z, roll, 3), frames)["waveform"]
            want = torch.roll(w, roll * 800, 2)
            err = float((two - want).abs().max() / w.abs().max())
            check("rolled latents decode to the rolled sound", err < 1e-3, f"worst sample {err:.1e} of peak")
            pads = {}
            for pad in (4, 8, 16, 32):
                lt.AUDIO_PAD = pad
                pads[pad] = float((lt.decode_ring_audio(vae, z, frames)["waveform"] - w).abs().max() / w.abs().max())
            lt.AUDIO_PAD = 32
            check("the wrap pad covers the decoder's reach", pads[16] < 1e-3, " ".join(f"{k}:{v:.1e}" for k, v in pads.items()))
            plain = vae.decode(z).movedim(-1, 1)[..., : steps * 800]
            print("     jump at the wrap: ring %.4f, plain %.4f; typical sample-to-sample %.4f" % (
                float((w[..., 0] - w[..., -1]).abs().max()), float((plain[..., 0] - plain[..., -1]).abs().max()),
                float((w[..., 1:] - w[..., :-1]).abs().quantile(0.99) if w.numel() < 1.6e7 else 0)))
    tone = torch.sin(torch.arange(158400) * (2 * torch.pi * 440 / 158400))[None, None]
    fit = lt.resample_ring(tone, 158667)
    ideal = torch.sin(torch.arange(158667) * (2 * torch.pi * 440 / 158667))[None, None]
    check("the length fit keeps a periodic tone exact", float((fit - ideal).abs().max()) < 1e-3)
print("\n" + (f"{len(FAILED)} FAILED" if FAILED else "ALL PASS"))
sys.exit(bool(FAILED))
