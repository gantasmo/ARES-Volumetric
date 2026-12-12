#!/usr/bin/env bash
# Runs ARES native reconstruction (tools/reconstruct) on a Quest 3 under Node.js.
#
#   tools/headset/ares-node.sh setup                 stage Node (linux-arm64-musl) and its musl libraries on the headset
#   tools/headset/ares-node.sh push                  copy tools/reconstruct, @ares/core, @ares/encoder and meshoptimizer
#   tools/headset/ares-node.sh dataset <dir> <name>  copy a saved dataset (capture.json plus input-*.rgb/mask) as data/<name>
#   tools/headset/ares-node.sh run <run.mjs args>    run the reconstruction on the headset; paths are relative to the device root
#   tools/headset/ares-node.sh pull <out> <local>    copy a result directory back to the PC
#
# Node runs from /data/local/tmp through Alpine's musl loader, since Android's
# bionic libc cannot load a glibc or musl binary directly.
set -euo pipefail
export MSYS_NO_PATHCONV=1

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${ARES_NODE_WORK:-D:/Users/dtruj/Dev/ares-headset-node}"
UNITY="${UNITY_EDITOR:-C:/Program Files/Unity/Hub/Editor/6000.6.0f1/Editor}"
ADB="${ADB:-$UNITY/Data/PlaybackEngines/AndroidPlayer/SDK/platform-tools/adb.exe}"
NODE_VER="${NODE_VER:-$(node --version)}"
ALPINE="${ALPINE:-3.24}"
DEV=/data/local/tmp/ares-node
NODE_CMD="cd $DEV/ares && ../lib/ld-musl-aarch64.so.1 --library-path ../lib ../node"

case "${1:-}" in
  setup)
    mkdir -p "$WORK/dl" "$WORK/stage/lib" "$WORK/node" "$WORK/rootfs"
    cd "$WORK/dl"
    curl -sSfLO "https://unofficial-builds.nodejs.org/download/release/$NODE_VER/node-$NODE_VER-linux-arm64-musl.tar.xz"
    tar -xJf "node-$NODE_VER-linux-arm64-musl.tar.xz" -C ../node --strip-components=1
    B="https://dl-cdn.alpinelinux.org/alpine/v$ALPINE/main/aarch64"
    curl -sSfL "$B/APKINDEX.tar.gz" | tar -xzO APKINDEX > APKINDEX
    for p in musl libstdc++ libgcc; do
      v=$(awk -v p="$p" '/^P:/{n=substr($0,3)} /^V:/{if(n==p)print substr($0,3)}' APKINDEX | head -1)
      curl -sSfLO "$B/$p-$v.apk"; mkdir -p "../pkgs/$p"; tar -xzf "$p-$v.apk" -C "../pkgs/$p" 2>/dev/null || true
    done
    cp ../pkgs/musl/lib/ld-musl-aarch64.so.1 ../stage/lib/
    cp ../pkgs/musl/lib/ld-musl-aarch64.so.1 ../stage/lib/libc.musl-aarch64.so.1
    cp "$(ls ../pkgs/libstdc++/usr/lib/libstdc++.so.6.* | head -1)" ../stage/lib/libstdc++.so.6
    cp ../pkgs/libgcc/usr/lib/libgcc_s.so.1 ../stage/lib/
    cp ../node/bin/node ../stage/node
    "$ADB" shell mkdir -p "$DEV"
    "$ADB" push "$WORK/stage/." "$DEV/"
    "$ADB" shell "cd $DEV && chmod 755 node lib/* && ./lib/ld-musl-aarch64.so.1 --library-path ./lib ./node --version"
    ;;
  push)
    S="$WORK/stage-ares"; rm -rf "$S"
    mkdir -p "$S/node_modules/@ares/core" "$S/node_modules/@ares/encoder" "$S/tools/reconstruct"
    cp -r "$REPO/packages/core/package.json" "$REPO/packages/core/dist" "$S/node_modules/@ares/core/"
    cp -r "$REPO/packages/encoder/package.json" "$REPO/packages/encoder/dist" "$S/node_modules/@ares/encoder/"
    cp -r "$REPO/node_modules/meshoptimizer" "$S/node_modules/"
    cp "$REPO"/tools/reconstruct/*.mjs "$S/tools/reconstruct/"
    "$ADB" shell "rm -rf $DEV/ares/tools $DEV/ares/node_modules && mkdir -p $DEV/ares"
    "$ADB" push "$S/." "$DEV/ares/"
    ;;
  dataset)
    src="${2:?dataset directory}"; name="${3:?name}"
    "$ADB" shell "rm -rf $DEV/ares/data/$name && mkdir -p $DEV/ares/data/$name"
    for f in "$src"/capture.json "$src"/input-*; do "$ADB" push "$f" "$DEV/ares/data/$name/" >/dev/null; done
    echo "data/$name/capture.json"
    ;;
  run)
    shift
    "$ADB" shell "$NODE_CMD tools/reconstruct/run.mjs $*"
    ;;
  pull)
    "$ADB" pull "$DEV/ares/${2:?device out dir}" "${3:?local dir}"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
