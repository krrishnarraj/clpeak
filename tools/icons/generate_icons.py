#!/usr/bin/env python3
"""Regenerate every platform app icon from the XpuPeak mark.

The source (``xpupeak_master_1024.png``) is the mark alone on a transparent
1024px square: a chip outline with a peak rising through it, a teal gradient,
with the artwork inset about 6% from each edge.  Nothing else is baked into
it -- no tile, no shadow, no background.  This script composes it per
platform, because each platform supplies (or forbids) its own container:

  iOS      full-bleed opaque square (+ dark and tinted iOS 18 variants)
  macOS    Big Sur squircle inset in the canvas, with a soft shadow
  Android  adaptive foreground/monochrome inside the 66/108dp safe circle,
           plus legacy mipmap PNGs, a 512px Play Store icon and the
           notification's status-bar icon
  Windows  multi-resolution .ico, the mark on transparency
  Linux    single 256px PNG on transparency, loaded as the GTK window icon at
           runtime (the docs site and the snap carry copies of it)

Usage:  python3 tools/icons/generate_icons.py      (needs Pillow)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
APP = ROOT / "app"
SOURCE = HERE / "xpupeak_master_1024.png"

# Backdrops the platform containers sit the mark on.  The mark's gradient runs
# from cyan to deep blue, so it reads on white; the dark iOS appearance flips
# to a near-black blue.
LIGHT = (255, 255, 255)
DARK = (17, 24, 33)  # iOS 18 dark-appearance backdrop
WHITE = (255, 255, 255)

# Apple's Big Sur icon grid: an 824x824 squircle with a 185.4pt corner radius,
# centred in a 1024x1024 canvas.
MAC_TILE = 824 / 1024
MAC_RADIUS = 185.4 / 1024

# Mark width (the master's whole square) as a fraction of the tile it sits on.
# The master already carries ~6% margin per side, so 0.86 leaves the artwork
# ~77% of the tile: clear of iOS's superellipse mask and Android's legacy
# corner rounding.
ART_ON_TILE = 0.86

# Android adaptive icons must keep content inside a 66dp circle on a 108dp
# canvas.  The artwork's half-diagonal is 0.554 of the master, so 0.55 of the
# canvas keeps its corners inside the circle with a hair to spare.
ART_ON_ADAPTIVE = 0.55

SUPERSAMPLE = 4

ART = None  # populated in main()


def scaled_art(width: int) -> Image.Image:
    """The mark resampled to a ``width`` square (Pillow premultiplies RGBA)."""
    return ART.resize((max(1, width), max(1, width)), Image.LANCZOS)


def silhouette(art: Image.Image, colour) -> Image.Image:
    """The mark's alpha painted one colour -- for the icons Android tints."""
    flat = Image.new("RGBA", art.size, colour + (255,))
    flat.putalpha(art.getchannel("A"))
    return flat


def greyscale(art: Image.Image) -> Image.Image:
    """The mark in luminance, alpha kept -- what iOS maps onto the tint."""
    lum = art.convert("RGB").convert("L")
    out = Image.merge("RGBA", (lum, lum, lum, art.getchannel("A")))
    return out


def tile_mask(size: int, side: float, radius: float) -> Image.Image:
    """Anti-aliased mask for a rounded square of ``side`` px, centred."""
    ss = SUPERSAMPLE
    big = Image.new("L", (size * ss, size * ss), 0)
    draw = ImageDraw.Draw(big)
    inset = (size - side) / 2 * ss
    draw.rounded_rectangle(
        (inset, inset, size * ss - inset - 1, size * ss - inset - 1),
        radius=radius * ss,
        fill=255,
    )
    return big.resize((size, size), Image.LANCZOS)


def render(
    size: int,
    *,
    background=LIGHT,
    tile: float = 1.0,
    radius: float = 0.0,
    art_frac: float = ART_ON_TILE,
    shadow: bool = False,
    opaque: bool = False,
    mode: str = "colour",
) -> Image.Image:
    """Compose one icon.

    ``tile`` and ``radius`` are fractions of ``size``; ``art_frac`` is a
    fraction of the tile. ``background=None`` leaves the tile transparent,
    which is what the Android foreground, the Windows/Linux icons and the iOS
    tinted variant want.  ``mode`` is "colour", "mono" (white silhouette) or
    "grey" (luminance).
    """
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    side = size * tile
    shape = tile_mask(size, side, size * radius) if tile < 1.0 or radius else None

    if shadow and shape is not None:
        blur = max(1.0, size * 0.018)
        drop = shape.filter(ImageFilter.GaussianBlur(blur))
        drop = drop.point(lambda a: round(a * 0.28))
        offset = Image.new("L", (size, size), 0)
        offset.paste(drop, (0, round(size * 0.014)))
        canvas.paste(Image.new("RGBA", (size, size), (0, 0, 0, 255)), (0, 0), offset)

    if background is not None:
        fill = Image.new("RGBA", (size, size), background + (255,))
        canvas.paste(fill, (0, 0), shape) if shape else canvas.alpha_composite(fill)

    art = scaled_art(round(side * art_frac))
    if mode == "mono":
        art = silhouette(art, WHITE)
    elif mode == "grey":
        art = greyscale(art)
    canvas.alpha_composite(art, ((size - art.width) // 2, (size - art.height) // 2))

    if opaque:
        flat = Image.new("RGB", (size, size), background or LIGHT)
        flat.paste(canvas.convert("RGB"), (0, 0), canvas.split()[3])
        return flat
    return canvas


def write(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
    print(f"  {path.relative_to(APP)}  {image.width}x{image.height}")


# --------------------------------------------------------------------------- iOS


def build_ios() -> None:
    """Single 1024 universal icon plus dark and tinted appearances.

    Xcode renders every derived size from these, and the App Store rejects an
    icon with an alpha channel, so all three are flattened.
    """
    out = APP / "ios/Runner/Assets.xcassets/AppIcon.appiconset"
    for stale in out.glob("*.png"):
        stale.unlink()

    write(render(1024, opaque=True), out / "Icon-App-1024x1024@1x.png")
    write(
        render(1024, background=DARK, opaque=True),
        out / "Icon-App-1024x1024@1x-dark.png",
    )
    # Tinted: luminance art on a transparent field; iOS supplies the backdrop
    # and maps luminance onto the user's chosen tint.
    write(
        render(1024, background=None, mode="grey"),
        out / "Icon-App-1024x1024@1x-tinted.png",
    )

    contents = {
        "images": [
            {
                "filename": "Icon-App-1024x1024@1x.png",
                "idiom": "universal",
                "platform": "ios",
                "size": "1024x1024",
            },
            {
                "appearances": [{"appearance": "luminosity", "value": "dark"}],
                "filename": "Icon-App-1024x1024@1x-dark.png",
                "idiom": "universal",
                "platform": "ios",
                "size": "1024x1024",
            },
            {
                "appearances": [{"appearance": "luminosity", "value": "tinted"}],
                "filename": "Icon-App-1024x1024@1x-tinted.png",
                "idiom": "universal",
                "platform": "ios",
                "size": "1024x1024",
            },
        ],
        "info": {"author": "xcode", "version": 1},
    }
    (out / "Contents.json").write_text(json.dumps(contents, indent=2) + "\n")
    print(f"  {(out / 'Contents.json').relative_to(APP)}")


# ------------------------------------------------------------------------- macOS


def build_macos() -> None:
    out = APP / "macos/Runner/Assets.xcassets/AppIcon.appiconset"
    for size in (16, 32, 64, 128, 256, 512, 1024):
        write(
            render(
                size,
                tile=MAC_TILE,
                radius=MAC_RADIUS,
                shadow=size >= 64,
            ),
            out / f"app_icon_{size}.png",
        )


# ----------------------------------------------------------------------- Android

ANDROID_DENSITIES = {
    "mdpi": 1.0,
    "hdpi": 1.5,
    "xhdpi": 2.0,
    "xxhdpi": 3.0,
    "xxxhdpi": 4.0,
}

ADAPTIVE_XML = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background" />
    <foreground android:drawable="@mipmap/ic_launcher_foreground" />
    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />
</adaptive-icon>
"""

BACKGROUND_XML = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="ic_launcher_background">#FFFFFF</color>
</resources>
"""


def build_android() -> None:
    res = APP / "android/app/src/main/res"

    for density, scale in ANDROID_DENSITIES.items():
        mipmap = res / f"mipmap-{density}"

        # Adaptive layers: 108dp canvas, content inside the 66dp safe circle.
        adaptive = round(108 * scale)
        write(
            render(adaptive, background=None, art_frac=ART_ON_ADAPTIVE),
            mipmap / "ic_launcher_foreground.png",
        )
        # Themed icons are tinted by the launcher; only the alpha matters.
        write(
            render(adaptive, background=None, art_frac=ART_ON_ADAPTIVE, mode="mono"),
            mipmap / "ic_launcher_monochrome.png",
        )

        # Legacy launcher icon for API < 26, which gets no mask of its own.
        legacy = round(48 * scale)
        write(
            render(legacy, tile=0.92, radius=0.92 * 0.20),
            mipmap / "ic_launcher.png",
        )

        # Status-bar icon of the run's notification (lib/src/services/
        # run_notice.dart): Android draws only its alpha, in the bar's own
        # colour.  24dp, the mark across its 22dp live area.
        status = round(24 * scale)
        write(
            render(status, background=None, art_frac=22 / 24, mode="mono"),
            res / f"drawable-{density}" / "ic_stat_xpupeak.png",
        )

    (res / "mipmap-anydpi-v26").mkdir(parents=True, exist_ok=True)
    (res / "mipmap-anydpi-v26/ic_launcher.xml").write_text(ADAPTIVE_XML)
    (res / "values/ic_launcher_background.xml").write_text(BACKGROUND_XML)
    print("  android/app/src/main/res/mipmap-anydpi-v26/ic_launcher.xml")
    print("  android/app/src/main/res/values/ic_launcher_background.xml")

    # Play Store listing icon: full-bleed 512x512, Play applies its own mask.
    write(render(512), APP / "android/app/src/main/ic_launcher-web.png")


# ----------------------------------------------------------------------- Windows


def build_windows() -> None:
    sizes = (16, 24, 32, 48, 64, 96, 128, 256)
    frames = [render(s, background=None, art_frac=1.0) for s in sizes]
    out = APP / "windows/runner/resources/app_icon.ico"
    frames[-1].save(out, format="ICO", sizes=[(s, s) for s in sizes],
                    append_images=frames[:-1])
    print(f"  {out.relative_to(APP)}  {', '.join(str(s) for s in sizes)}")


# ------------------------------------------------------------------------- Linux


def build_linux() -> None:
    # GTK has no resource-embedding step like Windows' .rc, so the runner loads
    # this PNG from the bundle at startup (linux/runner/my_application.cc).  One
    # 256px master is enough -- GTK downscales for the titlebar and taskbar.
    out = APP / "linux/runner/resources/xpupeak_icon.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    write(render(256, background=None, art_frac=1.0), out)
    # Copies of this icon: the docs site's and the snap's.
    for copy in (ROOT / "docs/assets/img/icon.png", ROOT / "snap/gui/xpupeak-gui.png"):
        shutil.copyfile(out, copy)
        print(f"  {copy.relative_to(ROOT)}  copy")


def build_app_mark() -> None:
    """The mark the app draws itself (CAppMark): cropped to the artwork, no margin."""
    art = ART.crop(ART.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox())
    height = round(384 * art.height / art.width)
    write(art.resize((384, height), Image.LANCZOS), APP / "assets/icon/xpupeak_mark.png")


def main() -> None:
    global ART
    ART = Image.open(SOURCE).convert("RGBA")
    print("mark from", SOURCE.name, f"{ART.width}x{ART.height}")

    for name, build in (
        ("iOS", build_ios),
        ("macOS", build_macos),
        ("Android", build_android),
        ("Windows", build_windows),
        ("Linux", build_linux),
        ("In-app mark", build_app_mark),
    ):
        print(name)
        build()


if __name__ == "__main__":
    main()
