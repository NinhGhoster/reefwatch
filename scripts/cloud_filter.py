#!/usr/bin/env python3
"""Optical Cloud & Shadow Detection, Masking, and Ground Filter for ReefWatch.

Provides pixel-level cloud masking, cloud shadow detection, reef/land segmentation,
and cloud-free ground change isolation for Sentinel-2, Planet, and MODIS optical imagery.

Key capabilities:
1. Detects high-reflectance, low-saturation cloud bodies.
2. Detects cloud shadow projections on sea surface and reefs.
3. Segments coral reef / land regions of interest from deep ocean.
4. Isolates true ground construction from passing cloud artifacts.

Usage:
    from cloud_filter import detect_cloud_mask, detect_cloud_shadow_mask, segment_reef_land_mask, assess_cloud_interference
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Standard thresholds
DEFAULT_CLOUD_MAX_PCT = 30.0
CLOUD_MIN_INTENSITY = 130
CLOUD_MEAN_INTENSITY = 140
CLOUD_MAX_COLOR_DELTA = 60  # Low chroma/saturation = white/gray cloud


def load_rgb(image_input: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    """Normalize input into an (H, W, 3) uint8 numpy array."""
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return np.stack([image_input] * 3, axis=-1).astype(np.uint8)
        return image_input.astype(np.uint8)
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img)


def detect_cloud_mask(rgb: np.ndarray) -> np.ndarray:
    """Generate a boolean mask where True indicates a cloud pixel.

    Detects bright, neutral-toned cloud bodies while avoiding false positives
    on coral sand and shallow turquoise lagoons.
    """
    rgb = load_rgb(rgb)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    mean_val = (r + g + b) / 3.0
    max_val = np.maximum(np.maximum(r, g), b)
    min_val = np.minimum(np.minimum(r, g), b)
    color_spread = max_val - min_val

    # Cloud signature: bright in all bands + neutral/low chroma + high average intensity
    is_cloud = (
        (r >= CLOUD_MIN_INTENSITY)
        & (g >= CLOUD_MIN_INTENSITY)
        & (b >= CLOUD_MIN_INTENSITY)
        & (color_spread <= CLOUD_MAX_COLOR_DELTA)
        & (mean_val >= CLOUD_MEAN_INTENSITY)
    )
    return is_cloud


def detect_cloud_shadow_mask(rgb: np.ndarray) -> np.ndarray:
    """Generate a boolean mask where True indicates a cloud shadow on the sea/reef."""
    rgb = load_rgb(rgb)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    mean_val = (r + g + b) / 3.0
    # Shadows are extremely dark compared to ambient tropical waters
    is_shadow = (r < 35) & (g < 40) & (b < 60) & (mean_val < 42)
    return is_shadow


def segment_reef_land_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment coral reef, shallow lagoons, sand cays, and artificial islands from deep ocean.

    Deep ocean is characterized by dominant blue band (B > R + 25) with low overall luminance.
    Reefs, shoals, and built-up land have higher green/red reflectance or elevated brightness.
    """
    rgb = load_rgb(rgb)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mean_val = (r + g + b) / 3.0

    # Deep ocean signature
    is_deep_ocean = (b > (r + 20)) & (g < 85) & (r < 65) & (mean_val < 75)
    # Reef / Land is everything that is NOT deep ocean
    return ~is_deep_ocean


def calculate_cloud_cover(image_input: str | Path | np.ndarray) -> float:
    """Calculate the cloud cover percentage of an optical image (0.0 to 100.0%)."""
    import os
    from PIL import Image
    
    # Direct boolean/binary mask support
    if isinstance(image_input, np.ndarray) and (
        image_input.dtype == bool or (image_input.ndim == 2 and image_input.size > 0 and np.max(image_input) <= 1)
    ):
        if image_input.size == 0:
            return 0.0
        return round(float(np.sum(image_input > 0) / image_input.size * 100.0), 2)

    # Check if a high-accuracy s2cloudless mask exists for this file
    if isinstance(image_input, (str, Path)):
        path_str = str(image_input)
        if "_sentinel2_" in path_str:
            s2cloudless_path = path_str.replace("_sentinel2_", "_s2cloudless_")
            if os.path.exists(s2cloudless_path):
                # Use the s2cloudless mask directly
                mask_img = np.array(Image.open(s2cloudless_path))
                # It's a 0-255 image where >127 is cloud
                cloud_pct = float(np.sum(mask_img > 127) / mask_img.size * 100.0)
                return round(cloud_pct, 2)
                
    rgb = load_rgb(image_input)
    mask = detect_cloud_mask(rgb)
    if mask.size == 0:
        return 0.0
    cloud_pct = float(np.sum(mask) / mask.size * 100.0)
    return round(cloud_pct, 2)


def assess_cloud_interference(
    img1: str | Path | np.ndarray | Image.Image,
    img2: str | Path | np.ndarray | Image.Image,
    max_allowed_cloud_pct: float = DEFAULT_CLOUD_MAX_PCT,
) -> dict[str, any]:
    """Assess whether a bitemporal comparison is compromised by cloud cover."""
    rgb1 = load_rgb(img1)
    rgb2 = load_rgb(img2)

    h = min(rgb1.shape[0], rgb2.shape[0])
    w = min(rgb1.shape[1], rgb2.shape[1])
    rgb1 = rgb1[:h, :w]
    rgb2 = rgb2[:h, :w]

    mask1 = detect_cloud_mask(rgb1)
    mask2 = detect_cloud_mask(rgb2)

    cloud_pct1 = round(float(np.sum(mask1) / mask1.size * 100.0), 2)
    cloud_pct2 = round(float(np.sum(mask2) / mask2.size * 100.0), 2)

    is_obscured = (cloud_pct1 > max_allowed_cloud_pct) or (cloud_pct2 > max_allowed_cloud_pct)

    combined_cloud_mask = mask1 | mask2
    clear_pixels = np.sum(~combined_cloud_mask)
    usable_clear_pct = round(float(clear_pixels / combined_cloud_mask.size * 100.0), 2)

    if cloud_pct1 > 50.0 or cloud_pct2 > 50.0 or usable_clear_pct < 25.0:
        recommendation = "cloud_obscured_skip"
        status_label = "☁️ Heavy Cloud Obscuration (Skip / Inconclusive)"
    elif is_obscured:
        recommendation = "moderate_clouds_caution"
        status_label = "⛅ Moderate Clouds (Use Caution)"
    else:
        recommendation = "clear"
        status_label = "☀️ Clear / Low Cloud Interference"

    return {
        "cloud_pct_image1": cloud_pct1,
        "cloud_pct_image2": cloud_pct2,
        "max_cloud_pct": max(cloud_pct1, cloud_pct2),
        "usable_clear_pct": usable_clear_pct,
        "is_cloud_obscured": is_obscured,
        "recommendation": recommendation,
        "status_label": status_label,
    }


def generate_cloud_free_composite(
    image_inputs: list[str | Path | np.ndarray | Image.Image],
    target_size: tuple[int, int] | None = None,
    include_shadow_mask: bool = True,
    output_path: str | Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate a high-quality cloud-free optical composite using multi-temporal median filtering.

    Filters out cloud and cloud-shadow pixels across multi-temporal optical passes of a feature,
    calculating the median clear-sky reflectance per pixel.

    Args:
        image_inputs: List of file paths, PIL Images, or numpy arrays.
        target_size: (width, height) tuple to normalize dimensions; defaults to first image's size.
        include_shadow_mask: If True, masks out detected cloud shadows in addition to clouds.
        output_path: Optional path to save the resulting composite PNG image.

    Returns:
        composite_rgb: (H, W, 3) uint8 numpy array of the cloud-free composite.
        metadata: Dictionary with stacking and quality metrics.
    """
    if not image_inputs:
        raise ValueError("At least one image input is required for compositing.")

    # Determine reference dimensions
    first_rgb = load_rgb(image_inputs[0])
    if target_size is not None:
        ref_w, ref_h = target_size
    else:
        ref_h, ref_w = first_rgb.shape[:2]

    loaded_arrays: list[np.ndarray] = []
    stack: list[np.ndarray] = []
    cloud_pcts: list[float] = []

    for item in image_inputs:
        rgb = load_rgb(item)
        if rgb.shape[1] != ref_w or rgb.shape[0] != ref_h:
            pil_img = Image.fromarray(rgb).resize((ref_w, ref_h), Image.LANCZOS)
            rgb = np.array(pil_img)
        loaded_arrays.append(rgb)

        c_mask = detect_cloud_mask(rgb)
        c_pct = round(float(np.sum(c_mask) / c_mask.size * 100.0), 2)
        cloud_pcts.append(c_pct)

        bad_mask = c_mask
        if include_shadow_mask:
            s_mask = detect_cloud_shadow_mask(rgb)
            bad_mask = c_mask | s_mask

        arr_float = rgb.astype(np.float32)
        arr_float[bad_mask] = np.nan
        stack.append(arr_float)

    stack_arr = np.stack(stack, axis=0)  # (N, H, W, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        composite = np.nanmedian(stack_arr, axis=0)

    # For pixels where every single pass was obscured by clouds, fall back to global median
    nan_mask = np.isnan(composite)
    fallback_count = int(np.sum(nan_mask[:, :, 0]))
    if np.any(nan_mask):
        all_stack = np.stack([a.astype(np.float32) for a in loaded_arrays], axis=0)
        fallback_median = np.median(all_stack, axis=0)
        composite[nan_mask] = fallback_median[nan_mask]

    composite_rgb = np.clip(composite, 0, 255).astype(np.uint8)
    composite_cloud_pct = calculate_cloud_cover(composite_rgb)
    total_pixels = ref_h * ref_w
    clear_coverage_pct = round(100.0 * (total_pixels - fallback_count) / total_pixels, 2)

    metadata: dict[str, Any] = {
        "images_stacked": len(image_inputs),
        "dimensions": [ref_w, ref_h],
        "input_cloud_pcts": cloud_pcts,
        "input_mean_cloud_pct": round(float(np.mean(cloud_pcts)), 2),
        "composite_cloud_pct": composite_cloud_pct,
        "clear_coverage_pct": clear_coverage_pct,
        "fallback_cloud_pixels": fallback_count,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(composite_rgb).save(out_p)
        metadata["output_path"] = str(out_p)

    return composite_rgb, metadata


def composite_feature(
    feature_key: str,
    imagery_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    min_images: int = 2,
    max_images: int = 15,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Generate and save a cloud-free composite reference image for a specific feature.

    Scans imagery_history/ for optical passes of the feature, sorts chronologically,
    and saves to {output_dir}/{feature_key}_composite_latest.png.
    """
    base_dir = Path(__file__).resolve().parent.parent
    img_dir = Path(imagery_dir) if imagery_dir else base_dir / "imagery_history"
    out_dir = Path(output_dir) if output_dir else img_dir

    if not img_dir.exists():
        print(f"Directory {img_dir} does not exist.", file=sys.stderr)
        return None

    # Find Sentinel-2 images for this feature
    pattern = str(img_dir / f"{feature_key}_sentinel2_*.png")
    matches = sorted(glob.glob(pattern))

    # Also check Planet/MODIS if no Sentinel-2
    if not matches:
        pattern = str(img_dir / f"{feature_key}_*.png")
        matches = sorted([m for m in glob.glob(pattern) if "_diff_" not in m and "_ships" not in m and "_composite" not in m])

    if len(matches) < min_images:
        print(f"Insufficient images for {feature_key}: found {len(matches)} (minimum {min_images}).")
        return None

    # Take the most recent up to max_images
    selected_matches = matches[-max_images:]
    out_file = out_dir / f"{feature_key}_composite_latest.png"
    composite_rgb, meta = generate_cloud_free_composite(selected_matches, output_path=out_file)
    meta["featureKey"] = feature_key
    meta["sourceImages"] = [Path(m).name for m in selected_matches]
    return composite_rgb, meta


def main():
    parser = argparse.ArgumentParser(description="ReefWatch Cloud Filter & Multi-Temporal Compositor")
    parser.add_argument("-c", "--composite", help="Generate cloud-free composite for a specific feature key")
    parser.add_argument("--all-composites", action="store_true", help="Generate composites for all features with >= min-images passes")
    parser.add_argument("--check", help="Check cloud cover percentage and masks for a specific image")
    parser.add_argument("--min-images", type=int, default=3, help="Minimum images needed for compositing")
    args = parser.parse_args()

    if args.check:
        pct = calculate_cloud_cover(args.check)
        print(f"Cloud cover for {args.check}: {pct}%")
    elif args.composite:
        res = composite_feature(args.composite, min_images=args.min_images)
        if res:
            _, meta = res
            print(f"✅ Created composite for {args.composite}:")
            print(f"   • Images Stacked: {meta['images_stacked']}")
            print(f"   • Input Cloud Mean: {meta['input_mean_cloud_pct']}% -> Composite Cloud: {meta['composite_cloud_pct']}%")
            print(f"   • Clear Surface Coverage: {meta['clear_coverage_pct']}%")
            print(f"   • Saved to: {meta.get('output_path')}")
    elif args.all_composites:
        base_dir = Path(__file__).resolve().parent.parent
        img_dir = base_dir / "imagery_history"
        s2_files = glob.glob(str(img_dir / "*_sentinel2_*.png"))
        features = sorted(list(set(Path(f).name.split("_sentinel2_")[0] for f in s2_files)))
        print(f"Generating cloud-free composites for {len(features)} features...")
        count = 0
        for feat in features:
            res = composite_feature(feat, min_images=args.min_images)
            if res:
                count += 1
                _, meta = res
                print(f"  [{count}/{len(features)}] {feat:<24}: {meta['images_stacked']} passes -> {meta['composite_cloud_pct']}% clouds")
        print(f"✅ Finished! Successfully generated {count} composites.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
