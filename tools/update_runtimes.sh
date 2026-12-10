#!/bin/sh
# update_runtimes.sh — change the runtime versions in
# third_party/runtimes.properties and refetch the headers vendored from them.
#
#   update_runtimes.sh --check            pinned vs latest upstream, per runtime
#   update_runtimes.sh <key>=<version>... set those pins; for onnxruntime,
#                                         litert and wgpu_native, refetch the
#                                         headers (naming the pinned version
#                                         refetches without a change)
#
#   e.g. update_runtimes.sh onnxruntime=1.33.0 onnxruntime_qnn=2.10.0
#
# onnxruntime_qnn without qairt also sets qairt, to the QAIRT the plugin's
# release names.  Every fetch finishes before anything is written, so a bad
# version leaves the tree and the pins as they were.
#
# The backends dlopen their runtimes, so XpuPeak needs only these headers to
# build; they are checked in rather than submoduled because each upstream is
# a whole runtime (ONNX Runtime ~814 MB at --depth 1, LiteRT over 1 GB) to
# deliver a few files.
#
# Uses curl, unzip, git ls-remote and the base system: nothing to install.
set -eu

here=$(cd "$(dirname "$0")/.." && pwd)
pins=$here/third_party/runtimes.properties
keys="onnxruntime onnxruntime_qnn qairt litert wgpu_native winml"

pin() { sed -n "s/^$1=//p" "$pins"; }

# A short connect timeout, because a GitHub address that does not answer
# otherwise stalls each fetch for a minute before curl tries the next one.
fetch() { curl -sSfL --connect-timeout 10 --retry 3 --max-time 600 "$@"; }

# ---- latest upstream ---------------------------------------------------------

git_latest() {  # <repo url>: its newest vX.Y.Z[.W] tag, without the v
    git ls-remote --tags --refs "$1" 'v*' 2>/dev/null |
        sed 's:.*refs/tags/v::' | grep -E '^[0-9]+(\.[0-9]+)+$' | sort -V | tail -1
}
maven_latest() {  # <group path> <artifact>
    fetch "https://repo1.maven.org/maven2/$1/$2/maven-metadata.xml" 2>/dev/null |
        sed -n 's:.*<release>\(.*\)</release>.*:\1:p'
}
nuget_latest() {  # <lowercase package id>: newest version with no prerelease tag
    fetch "https://api.nuget.org/v3-flatcontainer/$1/index.json" 2>/dev/null |
        tr ',' '\n' | tr -d '[]{}" ' | sed 's/^versions://' |
        grep -E '^[0-9]+(\.[0-9]+)+$' | sort -V | tail -1
}
latest() {
    case "$1" in
        onnxruntime)     git_latest https://github.com/microsoft/onnxruntime ;;
        onnxruntime_qnn) maven_latest com/qualcomm/qti onnxruntime-android-qnn ;;
        qairt)           maven_latest com/qualcomm/qti qnn-runtime ;;
        litert)          git_latest https://github.com/google-ai-edge/LiteRT ;;
        wgpu_native)     git_latest https://github.com/gfx-rs/wgpu-native ;;
        winml)           nuget_latest microsoft.windows.ai.machinelearning ;;
    esac
}

# The QAIRT a QNN plugin release names: "QAIRT SDK Compatibility: 2.53.0".
plugin_qairt() {
    fetch "https://api.github.com/repos/onnxruntime/onnxruntime-qnn/releases/tags/v$1" 2>/dev/null |
        sed -n 's/.*QAIRT SDK Compatibility:\*\* *\([0-9][0-9.]*[0-9]\).*/\1/p' | head -1
}

if [ "${1:-}" = "--check" ]; then
    printf '%-16s %-12s %s\n' runtime pinned upstream
    for k in $keys; do
        printf '%-16s %-12s %s\n' "$k" "$(pin "$k")" "$(latest "$k")"
    done
    q=$(plugin_qairt "$(pin onnxruntime_qnn)")
    if [ -n "$q" ] && [ "$q" != "$(pin qairt)" ]; then
        echo "note: onnxruntime_qnn $(pin onnxruntime_qnn) names QAIRT $q, pinned qairt is $(pin qairt)"
    fi
    exit 0
fi

if [ $# -eq 0 ]; then
    echo "usage: update_runtimes.sh --check | <key>=<version>...   (keys: $keys)" >&2
    exit 2
fi

staging=$(mktemp -d "${TMPDIR:-/tmp}/xpupeak-runtimes.XXXXXX")
trap 'rm -rf "$staging"' EXIT INT TERM

# ---- header fetchers: each fills $staging/<key>/ and writes nothing else -----

fetch_onnxruntime() {  # <version>
    raw=https://raw.githubusercontent.com/microsoft/onnxruntime/v$1/include/onnxruntime/core/session
    mkdir -p "$staging/onnxruntime"
    for f in onnxruntime_c_api.h onnxruntime_error_code.h onnxruntime_ep_c_api.h; do
        echo "fetching ONNX Runtime $1 $f"
        fetch "$raw/$f" -o "$staging/onnxruntime/$f"
    done
}

# The headers src/litert includes; everything they include comes along, so an
# update cannot silently drop a header the code needs or add the C++
# wrapper's Abseil-dependent ones.
litert_roots="litert/c/litert_common.h
litert/c/litert_environment.h
litert/c/litert_environment_options.h
litert/c/litert_options.h
litert/c/litert_model.h
litert/c/litert_compiled_model.h
litert/c/litert_tensor_buffer.h
litert/c/litert_tensor_buffer_requirements.h
litert/c/litert_profiler.h
litert/c/litert_metrics.h
litert/c/litert_opaque_options.h
litert/c/litert_op_code.h
litert/c/internal/litert_logging.h
litert/c/internal/litert_runtime_c_api.h
litert/c/options/litert_gpu_options.h
litert/c/options/litert_cpu_options.h
litert/c/options/litert_qualcomm_options.h
litert/c/options/litert_mediatek_options.h
litert/c/options/litert_google_tensor_options.h
litert/c/options/litert_intel_openvino_options.h
litert/c/options/litert_samsung_options.h
litert/c/options/litert_runtime_options.h"

fetch_litert() {  # <version>: the include closure from the release's litert_cc_sdk.zip
    echo "fetching LiteRT $1 litert_cc_sdk.zip"
    fetch "https://github.com/google-ai-edge/LiteRT/releases/download/v$1/litert_cc_sdk.zip" \
        -o "$staging/litert_sdk.zip"
    (cd "$staging" && unzip -q litert_sdk.zip)
    src=$staging/litert_cc_sdk
    printf '%s\n' $litert_roots > "$staging/todo"
    : > "$staging/closure"
    while [ -s "$staging/todo" ]; do
        f=$(head -1 "$staging/todo")
        sed -i.bak '1d' "$staging/todo"
        grep -qx "$f" "$staging/closure" && continue
        [ -f "$src/$f" ] || continue
        echo "$f" >> "$staging/closure"
        sed -n 's/^#include[[:space:]]*"\([^"]*\)".*/\1/p' "$src/$f" >> "$staging/todo"
    done
    while read -r f; do
        mkdir -p "$staging/litert/$(dirname "$f")"
        cp "$src/$f" "$staging/litert/$f"
    done < "$staging/closure"
}

fetch_wgpu_native() {  # <version>: webgpu.h at the webgpu-headers commit that release was built against
    commit=$(fetch "https://api.github.com/repos/gfx-rs/wgpu-native/contents/ffi/webgpu-headers?ref=v$1" |
        sed -n 's/^ *"sha": *"\([0-9a-f]\{40\}\)".*/\1/p' | head -1)
    if [ -z "$commit" ]; then
        echo "update_runtimes.sh: cannot read wgpu-native v$1's webgpu-headers commit" >&2
        exit 1
    fi
    echo "fetching webgpu.h at $commit (wgpu-native $1)"
    mkdir -p "$staging/wgpu_native"
    fetch "https://raw.githubusercontent.com/webgpu-native/webgpu-headers/$commit/webgpu.h" \
        -o "$staging/wgpu_native/webgpu.h"
    grep -q '^#ifndef WEBGPU_H_' "$staging/wgpu_native/webgpu.h"
}

# ---- parse, fetch, then write ----------------------------------------------

cp "$pins" "$staging/pins"
set_pin() { sed "s/^$1=.*/$1=$2/" "$staging/pins" > "$staging/pins.new" && mv "$staging/pins.new" "$staging/pins"; }

changed=""
for arg in "$@"; do
    k=${arg%%=*}
    v=${arg#*=}
    v=${v#v}
    case " $keys " in
        *" $k "*) ;;
        *) echo "update_runtimes.sh: unknown key '$k' (keys: $keys)" >&2; exit 2 ;;
    esac
    if [ "$k" = "$arg" ] || [ -z "$v" ]; then
        echo "update_runtimes.sh: '$arg' is not <key>=<version>" >&2
        exit 2
    fi
    set_pin "$k" "$v"
    changed="$changed $k"
done

case " $changed " in
    *" onnxruntime_qnn "*)
        case " $changed " in
            *" qairt "*) ;;
            *)
                v=$(sed -n 's/^onnxruntime_qnn=//p' "$staging/pins")
                q=$(plugin_qairt "$v")
                if [ -z "$q" ]; then
                    echo "update_runtimes.sh: onnxruntime-qnn v$v names no QAIRT; pass qairt=<version>" >&2
                    exit 1
                fi
                echo "onnxruntime_qnn $v names QAIRT $q"
                set_pin qairt "$q"
                changed="$changed qairt" ;;
        esac ;;
esac

for k in $changed; do
    v=$(sed -n "s/^$k=//p" "$staging/pins")
    case "$k" in
        onnxruntime|litert|wgpu_native) "fetch_$k" "$v" ;;
    esac
done

dest=$here/third_party
if [ -d "$staging/onnxruntime" ]; then
    cp "$staging"/onnxruntime/*.h "$dest/onnxruntime/"
fi
if [ -d "$staging/litert" ]; then
    # build_config.h is ours (the configure-time template), not the release's.
    find "$dest/litert/litert/c" -name '*.h' -delete
    (cd "$staging/litert" && find . -name '*.h') | while read -r f; do
        mkdir -p "$dest/litert/$(dirname "$f")"
        cp "$staging/litert/$f" "$dest/litert/$f"
    done
fi
if [ -d "$staging/wgpu_native" ]; then
    cp "$staging/wgpu_native/webgpu.h" "$dest/webgpu/webgpu.h"
fi
cp "$staging/pins" "$pins"

echo
for k in $keys; do
    case " $changed " in *" $k "*) echo "$k=$(pin "$k")" ;; esac
done
echo "Next: rebuild, then"
for k in $changed; do
    case "$k" in
        onnxruntime) echo "  - check kMinApiVersion in src/onnx/onnx_runtime.cpp still names the oldest runtime worth supporting" ;;
        litert)      echo "  - check every symbol src/litert/litert_runtime.cpp resolves is still exported by libLiteRt" ;;
        wgpu_native) echo "  - webgpu.h is pre-1.0: run the WebGPU backend on the new runtime" ;;
        qairt|onnxruntime_qnn) echo "  - stage with tools/fetch_android_libs.sh and run the NPU on a Snapdragon" ;;
        winml)       echo "  - run tools\\fetch_winml.ps1 and --onnx-winml on Windows" ;;
    esac
done | sort -u
