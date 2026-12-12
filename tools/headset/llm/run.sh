#!/usr/bin/env bash
# Export a Llama 3.2 model to int4 ONNX, build the arm64 runner, push both to a
# connected Quest 3 and run the benchmark on the cores an app receives (3 to 5).
#
#   tools/headset/llm/run.sh setup              venv, Android AARs, runner binary
#   tools/headset/llm/run.sh export 1B|3B       int4 export from the ungated unsloth mirror
#   tools/headset/llm/run.sh push 1B|3B         copy runner, libraries and model to the headset
#   tools/headset/llm/run.sh bench 1B|3B [threads] [tokens] ["prompt"]
#
# WORK holds the venv, the Hugging Face cache and the models (several GB). It
# defaults to a folder outside the repository.
set -euo pipefail
export MSYS_NO_PATHCONV=1

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${ARES_LLM_WORK:-D:/Users/dtruj/Dev/ares-headset-llm}"
UNITY="${UNITY_EDITOR:-C:/Program Files/Unity/Hub/Editor/6000.6.0f1/Editor}"
ADB="${ADB:-$UNITY/Data/PlaybackEngines/AndroidPlayer/SDK/platform-tools/adb.exe}"
NDK="$UNITY/Data/PlaybackEngines/AndroidPlayer/NDK"
CXX="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android34-clang++.cmd"
GENAI_VER=0.19.0
ORT_VER=1.31.1
DEV=/data/local/tmp/ares-llm

model_dir() { echo "llama32-$(echo "$1" | tr 'A-Z' 'a-z')-int4-cpu"; }

case "${1:-}" in
  setup)
    mkdir -p "$WORK/android/dl" "$WORK/android/bin"
    cd "$WORK"
    [ -d .venv ] || uv venv --python 3.12 .venv
    uv pip install --python .venv/Scripts/python.exe onnxruntime-genai onnxruntime onnx onnx-ir transformers torch \
      --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
    cd android/dl
    gh release download "v$GENAI_VER" --repo microsoft/onnxruntime-genai -p "onnxruntime-genai-android-$GENAI_VER.aar" --clobber
    curl -sSLO "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VER/onnxruntime-android-$ORT_VER.aar"
    unzip -q -o "onnxruntime-genai-android-$GENAI_VER.aar" -d ../genai
    unzip -q -o "onnxruntime-android-$ORT_VER.aar" -d ../ort
    cd ..
    "$CXX" -O2 -std=c++20 -Igenai/headers "$HERE/llm_bench.cpp" -Lgenai/jni/arm64-v8a -lonnxruntime-genai \
      -static-libstdc++ -o bin/llm_bench
    echo "runner: $WORK/android/bin/llm_bench"
    ;;
  export)
    size="${2:?1B or 3B}"
    cd "$WORK"
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m onnxruntime_genai.models.builder \
      -m "unsloth/Llama-3.2-$size-Instruct" -o "models/$(model_dir "$size")" -p int4 -e cpu -c cache \
      --extra_options int4_accuracy_level=4 shared_embeddings=true
    ;;
  push)
    size="${2:?1B or 3B}"
    "$ADB" shell mkdir -p "$DEV"
    for f in android/bin/llm_bench android/genai/jni/arm64-v8a/libonnxruntime-genai.so \
             android/genai/jni/arm64-v8a/libmat.so android/ort/jni/arm64-v8a/libonnxruntime.so; do
      "$ADB" push "$WORK/$f" "$DEV/"
    done
    "$ADB" shell chmod 755 "$DEV/llm_bench"
    "$ADB" push "$WORK/models/$(model_dir "$size")" "$DEV/"
    ;;
  bench)
    size="${2:?1B or 3B}"; threads="${3:-3}"; tokens="${4:-128}"
    prompt="${5:-Explain in three sentences how a VR headset can scan a room into a 3D model.}"
    # taskset 38 = cores 3, 4 and 5, the cores Horizon OS gives a foreground app.
    "$ADB" shell "cd $DEV && LD_LIBRARY_PATH=. taskset 38 ./llm_bench $(model_dir "$size") '$prompt' $tokens $threads"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
