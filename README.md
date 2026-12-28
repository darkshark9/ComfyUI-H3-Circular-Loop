# Circular loops for MiniMax H3

Two ComfyUI nodes that make a video's timeline into a looped circle instead of a linear timeline. One encoder, one decoder. They set the rotary position encoder (RoPE) clocks to make a full round trip loop across the duration of your clip, and then turn that circle to a new position at each step, so that no particular frame ever gets set as a "first" or "last" frame. This essentially makes the model only care about the neighboring frame's motion, resulting in a perfect loop where the seam is just as smooth as moving from one frame to the next.

## Side by side

The usual way to loop a clip today is to give the model one picture as both the first and the last frame. That is on the left, and circular time is on the right. Both start from the same picture, prompt and seed.

The numbers show how big the join is compared with an ordinary moment in that clip, for the picture, the movement and the sound. **1× means the join is no different from the rest.**

<!-- comparisons: start -->
| Same first and last frame | Circular time |
|---|---|
| <img src="docs/images/fox-same-frame.avif" width="430" alt="Knitted fox, same first and last frame"><br>**Knitted fox**<br>Picture 2.0× · Movement 5.3× · Sound 1.4× | <img src="docs/images/fox-circular.avif" width="430" alt="Knitted fox, circular time"><br>**Knitted fox**<br>Picture 1.3× · Movement 3.2× · Sound 1.2× |
| <img src="docs/images/cyclist-same-frame.avif" width="430" alt="Cyclist, same first and last frame"><br>**Cyclist**<br>Picture 1.2× · Movement 2.0× · Sound 4.2× | <img src="docs/images/cyclist-circular.avif" width="430" alt="Cyclist, circular time"><br>**Cyclist**<br>Picture 0.9× · Movement 1.3× · Sound 0.6× |
| <img src="docs/images/orbit-same-frame.avif" width="300" alt="Lighthouse orbit, same first and last frame"><br>**Lighthouse orbit**<br>Picture 1.0× · Movement 3.6× · Sound 7.5× | <img src="docs/images/orbit-circular.avif" width="300" alt="Lighthouse orbit, circular time"><br>**Lighthouse orbit**<br>Picture 1.3× · Movement 1.4× · Sound 0.9× |
| <img src="docs/images/train-same-frame.avif" width="430" alt="Train window, same first and last frame"><br>**Train window**<br>Picture 0.9× · Movement 0.7× · Sound 0.9× | <img src="docs/images/train-circular.avif" width="430" alt="Train window, circular time"><br>**Train window**<br>Picture 1.2× · Movement 1.4× · Sound 1.1× |
| <img src="docs/images/waves-same-frame.avif" width="430" alt="Waves, same first and last frame"><br>**Waves**<br>Picture 3.0× · Movement 6.1× · Sound 5.1× | <img src="docs/images/waves-circular.avif" width="430" alt="Waves, circular time"><br>**Waves**<br>Picture 2.8× · Movement 3.5× · Sound 0.9× |
| <img src="docs/images/clockwork-same-frame.avif" width="430" alt="Clockwork, same first and last frame"><br>**Clockwork**<br>Picture 1.6× · Movement 2.7× · Sound 1.6× | <img src="docs/images/clockwork-circular.avif" width="430" alt="Clockwork, circular time"><br>**Clockwork**<br>Picture 2.1× · Movement 2.1× · Sound 1.0× |
<!-- comparisons: end -->

<!-- progress: start -->
⏳ 6 of 10 scenes are in. The rest are added as they finish rendering.
<!-- progress: end -->

Made with Singularity v1.3 and the DMAD speed LoRA at 12 steps. The [whitepaper](docs/whitepaper.md#5-results) has the full settings, and measurements against plain H3 as well.

## How it works

H3 gives every frame a timestamp, made of 16 "clock hands" that turn at different speeds. In a normal clip, the hands end up somewhere other than where they started, so to the model the end and the start are different times.

These nodes adjust each hand's speed slightly, so that all of them make a whole number of turns per loop. The end then has the same time as the start, and the model treats the last and first frames as ordinary neighbours.

**The sound loops as well.** H3 makes it on the same clock as the picture, so it goes round with it and stays in sync. Hear a drum loop [without](docs/video/drum-stock-3-laps.mp4) and [with](docs/video/drum-circular-3-laps.mp4) circular time, three laps each.

**[Read the whitepaper](docs/whitepaper.md)**: how it works, in plain words and in full, with measurements. It is a work in progress, and the places of renders still running are marked.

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
