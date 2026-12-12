# Llama 3.2 on the Quest 3 through ONNX Runtime GenAI

This tool compresses Llama 3.2 Instruct to a 4-bit ONNX model and runs it on the Quest 3 CPU. Two runtimes are provided. The native runner `llm_bench.cpp` links ONNX Runtime GenAI 0.19.0 for Android arm64 and runs from `adb shell`. The page under `web/` loads a 4-bit ONNX export through transformers.js 4.3.2 on WebGPU in the Quest Browser, which is the runtime ARES uses.

## Compression

The ONNX Runtime GenAI model builder converts the Hugging Face checkpoint to an ONNX graph whose linear layers are `MatMulNBits` operators with 4-bit weights in blocks of 32 and one scale per block. The option `int4_accuracy_level=4` quantizes activations to 8 bits inside the matrix products, which selects the Arm dot-product kernels available on the Cortex-A78C. The option `shared_embeddings=true` stores the tied input embedding and output projection once in 4-bit form. The source checkpoint is `unsloth/Llama-3.2-1B-Instruct`, a copy of Meta's weights that does not require an access request; the Llama 3.2 Community License still applies to it.

| Model | Source weights (bf16) | ONNX int4 (`model.onnx` plus `model.onnx.data`) |
| --- | --- | --- |
| Llama 3.2 1B Instruct | 2.47 GB | 0.82 GB |

## Measurements on the Quest 3, 2026-11-08

Device: Quest 3, serial 2G0YC5ZGBW01VT, Horizon OS build UP1A.231005.007.A1, Android 14. Greedy decoding, Llama 3 chat format, a 46-token prompt and up to 128 new tokens unless stated. `taskset 38` pins the process to cores 3 to 5, the cores Horizon OS gives a foreground application. Times come from the runner's JSON line, and peak memory is the process `VmHWM`.

Headset asleep (display off, no compositor load):

| Threads | Cores | Load s | Time to first token s | Prefill tokens/s | Decode tokens/s | Peak MB |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 0 to 5 | 3.25 | 0.41 | 112 | 38.6 | 1142 |
| 3 | 3 to 5 | 3.33 | 0.48 | 96 | 39.1 | 1143 |
| 2 | 3 to 5 | 2.98 | 0.69 | 66 | 33.6 | 1142 |
| 6 | 3 to 5 | 2.96 | 0.94 | 49 | 12.4 | 1142 |

Headset awake with the proximity sensor overridden, showing the home shell and a Guardian dialog. In this state `com.oculus.vrshell` used 65% of one core and the sensor and tracking services about 55% together, and cores 0 and 1 ran at 1.92 GHz with cores 2 to 5 at 2.21 GHz:

| Threads | Cores | Prompt tokens | Time to first token s | Prefill tokens/s | Decode tokens/s | Peak MB |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 0 to 5 | 46 | 0.58 | 79 | 19.3 | 1133 |
| 3 | 0 to 5 | 46 | 0.67 | 69 | 20.7 | 1134 |
| 3 | 3 to 5 | 46 | 0.80 | 58 | 15.9 | 1134 |
| 3 | 3 to 5 | 454 | 7.40 | 61 | 13.6 | 1393 |

Three threads on cores 3 to 5 match four unpinned threads while the headset is asleep, and six threads on three cores lose two thirds of the decode rate. Decode is limited by memory bandwidth, so the compositor and tracking load of an awake headset halves it. A rendering application will see a rate near the awake figures. Its exact value requires a measurement inside an OpenXR application.

## Use

```sh
tools/headset/llm/run.sh setup        # venv, Android AARs, cross-compiled runner (Unity NDK r27c)
tools/headset/llm/run.sh export 1B    # about 5 minutes after the 2.5 GB download
tools/headset/llm/run.sh push 1B      # Quest connected over USB
tools/headset/llm/run.sh bench 1B 3 128 "prompt text"
```

`ARES_LLM_WORK` sets the working folder for the venv, the Hugging Face cache and the models; it defaults to `D:/Users/dtruj/Dev/ares-headset-llm`. The script uses Unity's adb, since a second adb version on the same machine drops pushes.

The WebGPU page runs with:

```sh
node tools/headset/llm/web/serve.mjs <models_dir> 8787 report.jsonl
adb reverse tcp:8787 tcp:8787
adb shell am start -a android.intent.action.VIEW -d "'http://127.0.0.1:8787/?auto=1'" com.oculus.browser
```

`<models_dir>` holds `onnx-community/Llama-3.2-1B-Instruct-ONNX` with its `onnx/model_q4f16.onnx` files. The page posts its adapter description, load time, time to first token and decode rate to `/report`, and the server appends each report to the JSONL file. The Quest Browser loads the page only while the headset is worn.
