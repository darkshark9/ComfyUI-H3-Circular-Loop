# Circular loops for MiniMax H3

Two ComfyUI nodes that make a video which is **already a loop**. Time runs in a ring, so the last frame leads straight into the first, picture and sound. It takes one render: no crossfade, no second pass, no training and no extra steps.

| | Stock H3 | Circular time |
|---|---|---|
| Fox | ![A knitted fox walking, stock H3: it jumps at the join](docs/images/fox-stock.webp) | ![The same fox with circular time: it keeps walking](docs/images/fox-circular.webp) |
| Carousel | ![A tin carousel, stock H3: it jumps at the join](docs/images/carousel-stock.webp) | ![The same carousel with circular time: it keeps turning](docs/images/carousel-circular.webp) |

Same prompt, same seed. Watch for the jump about every 5 seconds on the left. (The scenes look different because changing time changes the whole picture, even with the same seed.)

**[How it works, with pictures and measurements](docs/how-it-works.md)**

The short version: H3 tells time with 16 "clock hands" that turn at different speeds. These nodes adjust each speed slightly so that every hand makes a whole number of turns per loop. The end then lands exactly where the start was, and the model treats the last and first frames as ordinary neighbours.

## Install

1. In `ComfyUI/custom_nodes`, run:
   ```
   git clone https://github.com/darkshark9/ComfyUI-H3-Circular-Loop
   ```
2. Restart ComfyUI. There is nothing else to install.

Made and tested on ComfyUI 0.45.0. Older versions have not been tried.

## Workflows

Drag one from [`example_workflows`](example_workflows) onto ComfyUI, or find them under Templates. Each has instructions beside it.

| Workflow | Starts from | Model |
|---|---|---|
| [`circular_loop_from_text.json`](example_workflows/circular_loop_from_text.json) | A prompt | fl2va |
| [`circular_loop_from_picture.json`](example_workflows/circular_loop_from_picture.json) | A picture that becomes one frame of the loop | fl2va |
| [`circular_loop_with_references.json`](example_workflows/circular_loop_with_references.json) | Pictures, a clip or a sound that guide the loop without being frames of it | ref2va |

To add it to your own H3 workflow:

1. Put **MiniMax H3 Loop Time** after the LoRAs and the sigma shift. Its *model* goes to the guider and its *latent* goes to the sampler.
2. Replace both VAE decoders with **MiniMax H3 Loop Decode**.
3. Leave *last_frame* unconnected.

## Models

All from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), which has its own licence.

| Folder in `ComfyUI/models` | File | Size |
|---|---|---|
| `diffusion_models` | [minimax_h3_fl2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) (text, picture) | 21.0 GB |
| `diffusion_models` | [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) (references) | 21.0 GB |
| `text_encoders` | [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | 15.7 GB |
| `vae` | [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) | 5.2 GB |
| `vae` | [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | 0.6 GB |

## Getting good loops

- **Prompt:** describe motion that is already going on and keeps one steady pace. Starts, arrivals, countdowns, cuts and push-ins fight the loop. A locked camera, a gentle sway, a full orbit or a steady tracking shot all work.
- **Length:** the loop is 5 frames shorter than the *length* you set. Use 124 for 5 seconds, 175 for 7, 243 for 10 or 362 for 15. The shortest loop is 51 frames.
- **Repeats:** *plays* on Loop Decode repeats the loop inside one file.
- **Opening pictures:** use *er_sde* as the sampler. *res_multistep* gave a bright flash at the join on one community build (Singularity); in a single test the standard model did not flash with either.
- **References:** *in step* follows a reference clip's movement moment by moment, and *free* borrows only its look or voice. With a clip and a picture together, the clip tends to win.
- **Method:** leave it on *circular*. *layer shift* is [an experiment that works less well](docs/how-it-works.md#the-other-method-layer-shift).

## If something goes wrong

| What you see | What to do |
|---|---|
| Two red nodes, *MiniMax H3 Loop Time* and *MiniMax H3 Loop Decode* | The nodes are not in `custom_nodes`, or ComfyUI has not been restarted since |
| "This ComfyUI's H3 model no longer reads rope_freqs" | A ComfyUI update changed the H3 model. Please open an issue |
| "The sampled latent is not the loop's own" | Connect *latent* from Loop Time to the sampler, not the one from the prompt node |
| "A loop has no last frame" | Disconnect *last_frame* |
| A visible jump at the join | Check that the video goes through Loop Decode, that *method* is *circular*, and that the prompt has no start or end in it |

## Tests

Run them with the Python that runs ComfyUI. They use the CPU only, and the first needs no model files.

```
python tests/prove_ring.py path/to/ComfyUI
python tests/prove_decode.py video path/to/ComfyUI
python tests/prove_decode.py audio path/to/ComfyUI
python tests/measure_join.py your_loop.mp4
```

## Credits

Built on ideas from [SpheRoPE](https://arxiv.org/abs/2606.32033), [Loopy](https://arxiv.org/abs/2608.23090) and [Mobius](https://arxiv.org/abs/2502.20307). [What came from where](docs/how-it-works.md#prior-work).

[MIT licence](LICENSE) for the code in this repo.
