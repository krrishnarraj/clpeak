#!/usr/bin/env bash
# Builds the xpupeak_ffi iOS framework (device + simulator) and stages the
# artifacts the Flutter Runner's "Embed XpuPeak native frameworks" build
# phase consumes:
#
#   app/ios/xpupeak_native/xpupeak_ffi.xcframework       (both platforms)
#   app/ios/xpupeak_native/embed-device/*.framework     (optional Vulkan loader +
#                                                       MoltenVK, device only)
#   app/ios/xpupeak_native/embed-device/vulkan/         (ICD resources)
#   app/ios/xpupeak_native/embed-device/*.dylib         (LiteRT runtime + Metal
#   app/ios/xpupeak_native/embed-simulator/*.dylib       accelerator, and
#                                                       wgpu-native, per slice)
#
# Vulkan is env-gated exactly like the retired native iOS app: it is enabled
# when the LunarG iOS SDK is discoverable via $VULKAN_SDK or
# ~/VulkanSDK/1.4.350.0/iOS; otherwise the framework ships Metal + CPU only.
#
# ONNX Runtime is fetched (the static xcframework in Microsoft's NuGet
# package) and linked into the framework; --no-onnx leaves it out.
#
# LiteRT is fetched (Google's iOS dylibs for the release the vendored headers
# came from) and embedded beside the framework, to be dlopen'd like on every
# other platform; --no-litert leaves the backend out, and XPUPEAK_IOS_LITERT_DIR
# points at a local directory holding ios_arm64/ and ios_sim_arm64/ instead.
#
# WebGPU's runtime is fetched (wgpu-native's iOS release builds) and embedded
# the same way; --no-webgpu leaves the backend out.
#
# Usage: tools/build_ios_native.sh [--no-vulkan] [--no-onnx] [--no-litert] [--no-webgpu]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Every runtime version is the one third_party/runtimes.properties pins.
pin() { sed -n "s/^$1=//p" "$ROOT/third_party/runtimes.properties"; }
OUT="$ROOT/app/ios/xpupeak_native"
BUILD="$ROOT/build-ios"

# The build trees under build-ios/ keep their CMake cache between runs, so
# every switch is passed explicitly, ON or OFF: a --no-* from one run must
# not linger into the next.
EXTRA_ARGS=()
VULKAN=ON
NO_ONNX=0
NO_LITERT=0
NO_WEBGPU=0
for arg in "$@"; do
    case "$arg" in
        --no-vulkan) VULKAN=OFF ;;
        --no-onnx)   NO_ONNX=1 ;;
        --no-litert) NO_LITERT=1 ;;
        --no-webgpu) NO_WEBGPU=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done
EXTRA_ARGS+=(-DXPUPEAK_IOS_ENABLE_VULKAN=$VULKAN)

# ---- ONNX Runtime (static, from the official NuGet package) -----------------
# iOS is the one platform where the runtime cannot be dlopen'd: Microsoft ships
# it as a static framework and iOS will not load a library that was not built
# into the app.  So it is fetched here and linked in: the iOS xcframework zip
# inside the Microsoft.ML.OnnxRuntime package on nuget.org.  Cached under
# build-ios/.  --no-onnx leaves the backend out.
ORT_XCFRAMEWORK=""
if [[ $NO_ONNX -eq 0 ]]; then
    ORT_VERSION="$(pin onnxruntime)"
    ORT_DIR="$BUILD/onnxruntime/$ORT_VERSION"
    ORT_XCFRAMEWORK="$ORT_DIR/onnxruntime.xcframework"
    if [[ ! -d "$ORT_XCFRAMEWORK" ]]; then
        echo "==> Fetching ONNX Runtime $ORT_VERSION (NuGet package)"
        rm -rf "$ORT_DIR"
        mkdir -p "$ORT_DIR/unpack"
        curl -fsSL --connect-timeout 10 --retry 3 -o "$ORT_DIR/ort.nupkg" \
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
        unzip -p "$ORT_DIR/ort.nupkg" runtimes/ios/native/onnxruntime.xcframework.zip \
            > "$ORT_DIR/xcframework.zip"
        unzip -q "$ORT_DIR/xcframework.zip" -d "$ORT_DIR/unpack"
        # Moved into place last: its presence is what marks the cache good.
        mv "$ORT_DIR/unpack/onnxruntime.xcframework" "$ORT_XCFRAMEWORK"
        rm -rf "$ORT_DIR/unpack" "$ORT_DIR/ort.nupkg" "$ORT_DIR/xcframework.zip"
    fi
fi
EXTRA_ARGS+=(-DXPUPEAK_IOS_ONNXRUNTIME_XCFRAMEWORK="$ORT_XCFRAMEWORK")

# ---- LiteRT (dynamic, Google's iOS binaries) --------------------------------
# Unlike ONNX Runtime, LiteRT ships iOS as plain dylibs built to live in an
# app's Frameworks directory (install name @rpath/libLiteRt.dylib, rpath
# @executable_path/Frameworks), and iOS will dlopen a library that is inside
# the signed bundle -- so the backend keeps the load-on-demand design it has
# everywhere else, and only the packaging is new.  The binaries are not on
# CocoaPods (the LiteRTC pod is the old Interpreter API); Google publishes
# them per version in its litert bucket, the runtime and the Metal
# accelerator for the device and the simulator, 8-13 MB each.  The GitHub
# release's CLiteRT.xcframework (since 2.3.0, for its Swift package) is not
# the same runtime: it is built without the profiler (LiteRtStartProfiler
# and its kin), which names the kernel behind every GPU row.  The ABI is
# checked at load, and a mismatch is a backend that reports itself absent.
# Cached under build-ios/.
LITERT_VERSION="$(pin litert)"
LITERT_DIR="$BUILD/litert/$LITERT_VERSION"
LITERT_BUCKET="https://storage.googleapis.com/litert/binaries/$LITERT_VERSION"
LITERT_FILES=(libLiteRt.dylib libLiteRtMetalAccelerator.dylib)
LITERT_SRC=""

if [[ $NO_LITERT -eq 0 ]]; then
    if [[ -n "${XPUPEAK_IOS_LITERT_DIR:-}" ]]; then
        LITERT_SRC="$XPUPEAK_IOS_LITERT_DIR"
    else
        LITERT_SRC="$LITERT_DIR"
        for slice in ios_arm64 ios_sim_arm64; do
            for f in "${LITERT_FILES[@]}"; do
                if [[ ! -f "$LITERT_DIR/$slice/$f" ]]; then
                    echo "==> Fetching LiteRT $LITERT_VERSION $slice/$f"
                    mkdir -p "$LITERT_DIR/$slice"
                    curl -fsSL --connect-timeout 10 --retry 3 -o "$LITERT_DIR/$slice/$f.part" "$LITERT_BUCKET/$slice/$f"
                    mv "$LITERT_DIR/$slice/$f.part" "$LITERT_DIR/$slice/$f"
                fi
            done
        done
    fi
    for slice in ios_arm64 ios_sim_arm64; do
        for f in "${LITERT_FILES[@]}"; do
            if [[ ! -f "$LITERT_SRC/$slice/$f" ]]; then
                echo "==> LiteRT not available at $LITERT_SRC/$slice/$f — skipping backend"
                LITERT_SRC=""
                break 2
            fi
        done
    done
fi
if [[ -n "$LITERT_SRC" ]]; then
    EXTRA_ARGS+=(-DXPUPEAK_IOS_ENABLE_LITERT=ON)
else
    EXTRA_ARGS+=(-DXPUPEAK_IOS_ENABLE_LITERT=OFF)
fi

# ---- WebGPU (dynamic, wgpu-native's iOS release builds) ---------------------
# The backend dlopens a webgpu.h implementation, as on every platform, and
# iOS loads one only from inside the signed bundle -- so the app carries one:
# wgpu-native over Metal, its release builds of libwgpu_native.dylib for the
# device and the simulator (7 MB each), from its GitHub release.  The release's
# dylibs carry their builder's absolute install name; the copy cached gets
# @rpath's, as LiteRT's have, and an ad-hoc signature for the edit (the
# embed phase signs it again with the app's identity).  Cached under
# build-ios/.
WGPU_VERSION="$(pin wgpu_native)"
WGPU_DIR="$BUILD/wgpu-native/$WGPU_VERSION"
WGPU_RELEASE="https://github.com/gfx-rs/wgpu-native/releases/download/v$WGPU_VERSION"
wgpu_target_of() {
    case "$1" in
        ios_arm64)     echo ios-aarch64 ;;
        ios_sim_arm64) echo ios-aarch64-simulator ;;
    esac
}

if [[ $NO_WEBGPU -eq 0 ]]; then
    for slice in ios_arm64 ios_sim_arm64; do
        lib="$WGPU_DIR/$slice/libwgpu_native.dylib"
        [[ -f "$lib" ]] && continue
        t="$(wgpu_target_of "$slice")"
        echo "==> Fetching wgpu-native $WGPU_VERSION ($t)"
        mkdir -p "$WGPU_DIR/$slice"
        curl -fsSL --connect-timeout 10 --retry 3 -o "$WGPU_DIR/$slice/wgpu.zip" "$WGPU_RELEASE/wgpu-$t-release.zip"
        unzip -p "$WGPU_DIR/$slice/wgpu.zip" lib/libwgpu_native.dylib > "$lib.part"
        install_name_tool -id @rpath/libwgpu_native.dylib "$lib.part" 2>/dev/null
        codesign --force --sign - "$lib.part"
        rm "$WGPU_DIR/$slice/wgpu.zip"
        # Moved into place last: its presence is what marks the cache good.
        mv "$lib.part" "$lib"
    done
    EXTRA_ARGS+=(-DXPUPEAK_IOS_ENABLE_WEBGPU=ON)
else
    EXTRA_ARGS+=(-DXPUPEAK_IOS_ENABLE_WEBGPU=OFF)
fi

configure_and_build() {
    local dir="$1" sysroot="$2"
    cmake -B "$dir" -G Xcode \
        -DCMAKE_SYSTEM_NAME=iOS \
        -DCMAKE_OSX_SYSROOT="$sysroot" \
        -DCMAKE_OSX_ARCHITECTURES=arm64 \
        "${EXTRA_ARGS[@]:-}" \
        "$ROOT/src/ffi/ios"
    cmake --build "$dir" --config Release --target xpupeak_ffi -- \
        CODE_SIGNING_ALLOWED=NO
}

echo "==> Building xpupeak_ffi for iphoneos"
configure_and_build "$BUILD/device" iphoneos

echo "==> Building xpupeak_ffi for iphonesimulator (arm64)"
configure_and_build "$BUILD/simulator" iphonesimulator

echo "==> Creating xcframework"
rm -rf "$OUT/xpupeak_ffi.xcframework" "$OUT/embed-device" "$OUT/embed-simulator"
mkdir -p "$OUT"
# xpupeak_ffi's LIBRARY_OUTPUT_DIRECTORY places frameworks at
# <build>/<config>/ regardless of platform.
xcodebuild -create-xcframework \
    -framework "$BUILD/device/Release/xpupeak_ffi.framework" \
    -framework "$BUILD/simulator/Release/xpupeak_ffi.framework" \
    -output "$OUT/xpupeak_ffi.xcframework"

# ---- Optional Vulkan runtime pieces (device only) ---------------------------
VULKAN_SDK_ROOT="$(sed -n 's/^XPUPEAK_IOS_VULKAN_SDK:PATH=//p' \
    "$BUILD/device/CMakeCache.txt" 2>/dev/null || true)"
if [[ -n "$VULKAN_SDK_ROOT" && -d "$VULKAN_SDK_ROOT/lib/vulkan.framework" ]]; then
    echo "==> Staging Vulkan loader + MoltenVK from $VULKAN_SDK_ROOT"
    mkdir -p "$OUT/embed-device"
    cp -R "$VULKAN_SDK_ROOT/lib/vulkan.framework" "$OUT/embed-device/"
    # Pick the device slice out of MoltenVK.xcframework (dynamic framework).
    MVK_SLICE="$(find "$VULKAN_SDK_ROOT/lib/MoltenVK.xcframework" \
        -maxdepth 2 -name "MoltenVK.framework" -path "*ios-arm64*" \
        ! -path "*simulator*" | head -1 || true)"
    if [[ -n "$MVK_SLICE" ]]; then
        cp -R "$MVK_SLICE" "$OUT/embed-device/"
    fi
    if [[ -d "$VULKAN_SDK_ROOT/share/vulkan" ]]; then
        cp -R "$VULKAN_SDK_ROOT/share/vulkan" "$OUT/embed-device/vulkan"
    fi
else
    echo "==> Vulkan SDK not found — Metal + CPU only"
fi

# ---- LiteRT runtime + Metal accelerator (both slices) ----------------------
# Google's device slice is unsigned and the simulator's ad-hoc signed; the
# embed phase signs whatever it copies with the app's identity, as it does
# the frameworks.  The two must share a directory: the runtime finds the
# accelerator as <its own directory>/libLiteRtMetalAccelerator.dylib, which
# is why they stay bare dylibs rather than framework bundles.  App Store
# review may want the bundles (bare dylibs have drawn ITMS-90171); untested.
if [[ -n "$LITERT_SRC" ]]; then
    echo "==> Staging LiteRT $LITERT_VERSION from $LITERT_SRC"
    mkdir -p "$OUT/embed-device" "$OUT/embed-simulator"
    for f in "${LITERT_FILES[@]}"; do
        cp "$LITERT_SRC/ios_arm64/$f" "$OUT/embed-device/$f"
        cp "$LITERT_SRC/ios_sim_arm64/$f" "$OUT/embed-simulator/$f"
    done
fi

# ---- wgpu-native (both slices) ---------------------------------------------
if [[ $NO_WEBGPU -eq 0 ]]; then
    echo "==> Staging wgpu-native $WGPU_VERSION"
    mkdir -p "$OUT/embed-device" "$OUT/embed-simulator"
    cp "$WGPU_DIR/ios_arm64/libwgpu_native.dylib" "$OUT/embed-device/"
    cp "$WGPU_DIR/ios_sim_arm64/libwgpu_native.dylib" "$OUT/embed-simulator/"
fi

echo "==> Done. Artifacts staged under $OUT"
