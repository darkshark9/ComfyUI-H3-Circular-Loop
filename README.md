# Circular loops for MiniMax H3

Two ComfyUI nodes that make a video's timeline into a looped circle instead of a linear timeline. One encoder, one decoder. They set the rotary position encoder (RoPE) clocks to make a full round trip loop across the duration of your clip, and then turn that circle to a new position at each step, so that no particular frame ever gets set as a "first" or "last" frame. This essentially makes the model only care about the neighboring frame's motion, resulting in a perfect loop where the seam is just as smooth as moving from one frame to the next.

## Loops made with it

All of these were made with the *circular* method. Each one is a single lap of 10 to 12 seconds, playing on repeat.

<p align="center">
<img src="docs/loops/hummingbird.avif" width="32%" alt="Hummingbird at the window, a looping video" title="Hummingbird at the window">
<img src="docs/loops/swimming-dog.avif" width="32%" alt="Swimming Labrador, a looping video" title="Swimming Labrador">
<img src="docs/loops/hotel-hallway-bike.avif" width="32%" alt="Bike down a hotel hallway, a looping video" title="Bike down a hotel hallway">
<img src="docs/loops/caramel.avif" width="32%" alt="Caramel pouring in loops, a looping video" title="Caramel pouring in loops">
<img src="docs/loops/harbor-wall-spin.avif" width="32%" alt="Spin on the harbor wall, a looping video" title="Spin on the harbor wall">
<img src="docs/loops/jellyfish.avif" width="32%" alt="Moon jellyfish, a looping video" title="Moon jellyfish">
<img src="docs/loops/stone-window-waves.avif" width="32%" alt="Waves through a stone window, a looping video" title="Waves through a stone window">
<img src="docs/loops/duck-bathtub.avif" width="32%" alt="Duck doing bathtub laps, a looping video" title="Duck doing bathtub laps">
<img src="docs/loops/pool-edge-walk.avif" width="32%" alt="Walk along the pool edge, a looping video" title="Walk along the pool edge">
<img src="docs/loops/cinnamon-bun.avif" width="32%" alt="Glaze pouring on a cinnamon bun, a looping video" title="Glaze pouring on a cinnamon bun">
<img src="docs/loops/billowing-poncho.avif" width="32%" alt="Billowing poncho, a looping video" title="Billowing poncho">
<img src="docs/loops/breaststroke.avif" width="32%" alt="Breaststroke in an indoor pool, a looping video" title="Breaststroke in an indoor pool">
<img src="docs/loops/ravioli-stamping.avif" width="32%" alt="Ravioli stamping above the clouds, a looping video" title="Ravioli stamping above the clouds">
<img src="docs/loops/kitten-sandal.avif" width="32%" alt="Kitten swatting a gold sandal, a looping video" title="Kitten swatting a gold sandal">
<img src="docs/loops/prancing-greyhound.avif" width="32%" alt="Prancing Italian greyhound, a looping video" title="Prancing Italian greyhound">
</p>

Some were made with the original H3 and some with community versions of it (Singularity and PRISM DMAD), in 8 to 20 steps. All but one were then upscaled. They are shown smaller here, and without their sound.

## How it works

H3 gives every frame a timestamp, made of 16 "clock hands" that turn at different speeds. In a normal clip, the hands end up somewhere other than where they started, so to the model the end and the start are different times.

These nodes adjust each hand's speed slightly, so that all of them make a whole number of turns per loop. The end then has the same time as the start, and the model treats the last and first frames as ordinary neighbours.

**The sound loops as well.** H3 makes it on the same clock as the picture, so it goes round with it and stays in sync. Hear a drum loop [without](docs/video/drum-stock-3-laps.mp4) and [with](docs/video/drum-circular-3-laps.mp4) circular time, three laps each.

**[Read the whitepaper](docs/whitepaper.md)**: how it works, in plain words and in full, with measurements.

## Install

1. In `ComfyUI/custom_nodes`, run:
   ```
   git clone https://github.com/darkshark9/ComfyUI-H3-Circular-Loop
   ```
2. For the example workflows, also install [rgthree-comfy](https://github.com/rgthree/rgthree-comfy). They use its Power Lora Loader. The loop nodes themselves need nothing else.
3. Restart ComfyUI.

Made and tested on ComfyUI 0.45.0. Older versions have not been tried.

## Workflows

Drag one from [`example_workflows`](example_workflows) onto ComfyUI, or find them under Templates. Each has instructions beside it.

| Workflow | Starts from | Model |
|---|---|---|
| **T2V** (text to video): [`h3_circular_loop_t2v.json`](example_workflows/h3_circular_loop_t2v.json) | A prompt | fl2va |
| **I2V** (image to video): [`h3_circular_loop_i2v.json`](example_workflows/h3_circular_loop_i2v.json) | A picture that becomes one frame of the loop | fl2va |
| **Ref2V** (reference to video): [`h3_circular_loop_ref2v.json`](example_workflows/h3_circular_loop_ref2v.json) | Pictures, a clip or a sound that guide the loop without being frames of it | ref2va |

They save ProRes 4:2:2 .mov files, ready for editing. The notes beside each workflow say how to get a small .mp4 instead.

To add it to your own H3 workflow:

1. Put **darkshark's H3 Circular Time Encoder** after the LoRAs and the sigma shift. Its *model* goes to the guider and its *latent* goes to the sampler.
2. Replace both VAE decoders with **darkshark's H3 Circular Time Decoder**.
3. Leave *last_frame* unconnected.

## Models

All from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), which has its own licence.

| Folder in `ComfyUI/models` | File | Size |
|---|---|---|
| `diffusion_models` | [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) (T2V, I2V) | 21.0 GB |
| `diffusion_models` | [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) (Ref2V) | 21.0 GB |
| `text_encoders` | [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | 15.7 GB |
| `vae` | [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) | 5.2 GB |
| `vae` | [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | 0.6 GB |

## Getting good loops

- **Prompt:** describe motion that is already going on and keeps one steady pace. Starts, arrivals, countdowns, cuts and push-ins fight the loop. A locked camera, a gentle sway, a full orbit or a steady tracking shot all work.
- **Length:** the loop is 5 frames shorter than the *length* you set. Use 124 for 5 seconds, 175 for 7, 243 for 10 or 362 for 15. The shortest loop is 51 frames.
- **Sound:** steady sounds loop best. A beat may need a few seeds, and speech can start mid-sentence. [What to expect from different sounds](docs/whitepaper.md#6-sound).
- **Repeats:** *plays* on the Decoder repeats the loop inside one file, with no gap in the sound between laps.
- **Opening pictures:** use *er_sde* as the sampler. *res_multistep* gave a bright flash at the join on one community build (Singularity); in a single test the standard model did not flash with either.
- **References:** *in step* follows a reference clip's movement moment by moment, and *free* borrows only its look or voice. With a clip and a picture together, the clip tends to win.
- **Method:** leave it on *circular*. *layer shift* is [an experiment that works less well](docs/whitepaper.md#7-limits).

## If something goes wrong

| What you see | What to do |
|---|---|
| *darkshark's H3 Circular Time Encoder* and *darkshark's H3 Circular Time Decoder* are red | This repo is not in `custom_nodes`, or ComfyUI has not been restarted since |
| *Power Lora Loader* is red | Install rgthree-comfy, or delete the node and connect the model loader straight to *ModelSamplingMiniMaxH3* |
| The preview has sound but no picture, or a browser or phone won't play the file | The workflows save ProRes .mov files for editing. For a small file that plays anywhere, set *bit_depth* and *chroma_subsampling* to auto and *codec* to none on **Create Video**, and *format* to mp4 on **Save Video** |
| "This ComfyUI's H3 model no longer reads rope_freqs" | A ComfyUI update changed the H3 model. Please open an issue |
| "The sampled latent is not the loop's own" | Connect *latent* from the Encoder to the sampler, not the one from the prompt node |
| "A loop has no last frame" | Disconnect *last_frame* |
| A visible jump at the join | Check that the video goes through the Decoder, that *method* is *circular*, and that the prompt has no start or end in it |

## Tests

Run them with the Python that runs ComfyUI. They use the CPU only, and the first needs no model files.

```
python tests/prove_ring.py path/to/ComfyUI
python tests/prove_decode.py video path/to/ComfyUI
python tests/prove_decode.py audio path/to/ComfyUI
python tests/measure_join.py your_loop.mp4
```

## Credits

Built on ideas from [SpheRoPE](https://arxiv.org/abs/2606.32033), [Loopy](https://arxiv.org/abs/2608.23090) and [Mobius](https://arxiv.org/abs/2502.20307). [What came from where](docs/whitepaper.md#8-related-work).

[MIT licence](LICENSE) for the code in this repo.
