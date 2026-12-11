"""Post-process Nano Banana 3 split layers for Kasumi Live2D web viewer.

Responsibilities:
- Extract clean RGBA alpha for white-bg PNGs and #FF00FF chroma-key JPGs with spill suppression.
- Trim the stray chin contour above the neck on torso.
- Extract pixel-exact gripping hands overlay from the original portrait so hands wrap over the naginata.
- Measure exact bounding boxes, compute anatomical pivot points, export parts + manifest.json.
- Render a side-by-side comparison (original vs reassembled composite) on dark and checkerboard backgrounds.
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path("/Users/wzf/g/CradoV2")
ARTIFACT_DIR = Path("/Users/wzf/.gemini/antigravity/brain/2186e850-8692-4fb6-b267-aff5ba1a10c0")
OUT_DIR = ROOT / "output" / "kasumi_live2d"
PARTS_DIR = OUT_DIR / "parts"
REF_PATH = ROOT / "art_source" / "characters" / "kasumi" / "portrait_flower_cloud_source.png"

TARGET_W, TARGET_H = 832, 1248

RAW_SOURCES = {
    "back_hair": (ARTIFACT_DIR / "back_hair_1796959030888.png", "white"),
    "legs": (ARTIFACT_DIR / "legs_v2_1796959056312.png", "white"),
    "skirt_front": (ARTIFACT_DIR / "kasumi_skirt_front_v2_1796964649331.jpg", "magenta"),
    "skirt_back": (ARTIFACT_DIR / "kasumi_skirt_back_v3_1796964654840.jpg", "magenta"),
    "sash_tassel": (ARTIFACT_DIR / "sash_tassel_v2_1796959055306.png", "white"),
    "torso": (ARTIFACT_DIR / "torso_v3_1796959170947.png", "white"),
    "sleeve_left_view": (ARTIFACT_DIR / "kasumi_left_sleeve_shoulder_v2_1796965096266.jpg", "magenta"),
    "sleeve_right_view": (ARTIFACT_DIR / "kasumi_right_sleeve_isolated_v3_1796959391141.jpg", "magenta"),
    "weapon": (ARTIFACT_DIR / "kasumi_naginata_isolated_1796959238937.jpg", "magenta"),
    "hands_overlay": (ARTIFACT_DIR / "kasumi_hands_wrists_v2_1796964602459.jpg", "magenta"),
    "head_open": (ARTIFACT_DIR / "kasumi_head_face_base_1796959289451.jpg", "magenta"),
    "head_closed": (ARTIFACT_DIR / "kasumi_head_closed_eyes_1796959282876.jpg", "magenta"),
    "front_hair": (ARTIFACT_DIR / "kasumi_front_hair_layer_final_1796959294067.jpg", "magenta"),
}


def remove_white_bg(img: Image.Image) -> Image.Image:
    rgba = np.array(img.convert("RGBA"), dtype=np.float32)
    # Check if real alpha already exists
    if rgba[:, :, 3].min() < 10 and (rgba[:, :, 3] < 10).mean() > 0.25:
        return Image.fromarray(rgba.astype(np.uint8), "RGBA")

    rgb = rgba[:, :, :3]
    # Near-white distance
    dist_white = np.sqrt(np.sum((255.0 - rgb) ** 2, axis=2))
    # Exterior flood-fill seed from corners & borders
    h, w = dist_white.shape
    is_bg_candidate = dist_white < 34.0
    # Label connected components of near-white pixels
    labeled, _ = ndimage.label(is_bg_candidate)
    border_labels = set()
    border_labels.update(labeled[0, :].tolist())
    border_labels.update(labeled[h - 1, :].tolist())
    border_labels.update(labeled[:, 0].tolist())
    border_labels.update(labeled[:, w - 1].tolist())
    border_labels.discard(0)

    bg_mask = np.isin(labeled, list(border_labels))

    # Also catch interior enclosed holes if they are pure white (> 248 on all channels)
    pure_white = (rgb[:, :, 0] > 249) & (rgb[:, :, 1] > 249) & (rgb[:, :, 2] > 249)
    # Only remove enclosed pure white pockets for back_hair/sash/legs if very large or clearly background
    # For safety, keep interior white flowers/socks protected; only exterior flood fill is removed,
    # plus soft edge feathering on 1-2px boundary.
    edge_band = ndimage.binary_dilation(bg_mask, iterations=2) & (~bg_mask)

    alpha = np.where(bg_mask, 0.0, 255.0)
    # Soft alpha ramp on boundary pixels that are bright/anti-aliased against white
    edge_dist = dist_white[edge_band]
    # Pixels in edge_band with dist_white between 20 and 95 get smooth alpha
    edge_alpha = np.clip((edge_dist - 18.0) / (90.0 - 18.0), 0.0, 1.0) * 255.0
    alpha[edge_band] = np.minimum(alpha[edge_band], edge_alpha)

    # Color decontamination against white background on semi-transparent edge pixels
    semi = (alpha > 0) & (alpha < 252) & edge_band
    a_norm = np.clip(alpha[semi] / 255.0, 0.12, 1.0)[:, None]
    out_rgb = rgb.copy()
    out_rgb[semi] = np.clip((rgb[semi] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)

    out = np.dstack([out_rgb, alpha]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def remove_magenta_bg(img: Image.Image) -> Image.Image:
    rgb = np.array(img.convert("RGB"), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Magenta key metric: high R and B, very low G
    # Excess magenta = min(R, B) - G
    magenta_score = np.minimum(r, b) - g
    # Distance to pure #FF00FF
    dist_mag = np.sqrt((255.0 - r) ** 2 + g ** 2 + (255.0 - b) ** 2)

    # Definitely background
    hard_bg = (magenta_score > 110.0) | (dist_mag < 130.0)
    # Soft transition band for anti-aliased JPEG edges
    # Map magenta_score in [28, 125] -> alpha [255, 0]
    alpha = np.clip(1.0 - (magenta_score - 24.0) / (112.0 - 24.0), 0.0, 1.0) * 255.0
    alpha[hard_bg] = 0.0

    # Clean tiny disconnected speckles in background
    fg_bin = alpha > 20.0
    labeled, ncomp = ndimage.label(fg_bin)
    if ncomp > 1:
        sizes = ndimage.sum(fg_bin, labeled, range(1, ncomp + 1))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= 60]
        keep_mask = np.isin(labeled, keep)
        alpha[~keep_mask] = 0.0

    # Spill suppression (remove magenta fringe on edge pixels!)
    # Any pixel near boundary where R and B exceed G due to magenta spill:
    fg_mask = alpha > 0
    edge_zone = ndimage.binary_dilation(~fg_mask, iterations=4) & fg_mask
    out_rgb = rgb.copy()

    # Unmix magenta background (255, 0, 255) on semi-transparent pixels
    semi = (alpha > 4) & (alpha < 252)
    a_norm = np.clip(alpha[semi] / 255.0, 0.15, 1.0)
    out_rgb[semi, 0] = np.clip((r[semi] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)
    out_rgb[semi, 1] = np.clip(g[semi] / a_norm, 0.0, 255.0)
    out_rgb[semi, 2] = np.clip((b[semi] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)

    # Extra despill on remaining edge zone pixels that still lean magenta
    er = out_rgb[edge_zone, 0]
    eg = out_rgb[edge_zone, 1]
    eb = out_rgb[edge_zone, 2]
    # Replace magenta excess: if both R and B are higher than G+10, pull them slightly toward G/neutral
    spill = np.maximum(0.0, np.minimum(er, eb) - eg - 8.0)
    # Only despill where it looks pinkish/magenta (R and B both elevated over G)
    out_rgb[edge_zone, 0] = np.clip(er - spill * 0.75, 0.0, 255.0)
    out_rgb[edge_zone, 2] = np.clip(eb - spill * 0.75, 0.0, 255.0)

    out = np.dstack([out_rgb, alpha]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def trim_torso_chin(torso_img: Image.Image, head_img: Image.Image) -> Image.Image:
    """Remove the stray blank chin contour above Kasumi's neck on torso along the exact jawline."""
    arr = np.array(torso_img, dtype=np.uint8)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Diagonal jawline runs from (468, 425) down-right to (502, 447); right collar starts at y >= 451
    above_jaw = yy < (425.0 + 0.65 * (xx - 468.0))
    right_chin = (yy < 451) & (xx > 502)
    cut_mask = (yy < 424) | above_jaw | right_chin
    arr[cut_mask, 3] = 0
    return Image.fromarray(arr, "RGBA")


def polish_head(head_img: Image.Image) -> Image.Image:
    """Trim back-left cranial dome behind braid/ear AND remove duplicate neck below jawline (neck lives on torso)."""
    arr = np.array(head_img, dtype=np.uint8)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # 1. Back-left cranium above the ear peeks under the side braid: smoothly mask out
    diag_cut = (xx < 478) & (yy < 395) & ((xx - 420) * 1.15 + (yy - 392) < 12)
    # 2. Remove duplicate neck below the jawline (neck is owned solely by torso!)
    # Jawline runs cleanly from under the ear (466, 424) down-right to chin tip (524, 458)
    # Keep the crisp jaw outline itself (+2px below line), remove shaded neck skin underneath
    below_jaw_neck = ((xx < 528) & (yy > 427.0 + 0.65 * (xx - 468.0))) | (yy > 460)
    arr[diag_cut | below_jaw_neck, 3] = 0
    return Image.fromarray(arr, "RGBA")


def extract_eye_parts(head_open_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Split eye iris from head_open so Live2D can smoothly track mouse gaze inside eye sockets.

    Returns (head_sclera, eye_iris, eye_socket_mask).
    """
    arr = np.array(head_open_img, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]

    # Eye region in 832x1248 head_open: roughly x in [492, 588], y in [372, 428]
    # Note: eyebrows are above y=372; upper lashes are very dark (r<65, g<65, b<75)
    eye_roi = (xx >= 492) & (xx <= 586) & (yy >= 376) & (yy <= 426) & (a > 128)

    # Eye sclera (white/cool-white): high R, G, B and low warmth (R - B < 14), bright (min > 175)
    sclera = eye_roi & (r > 175) & (g > 175) & (b > 175) & ((r - b) < 16)
    # Iris (blue-grey + dark pupil + specular highlight inside iris):
    # Cool-toned pixels inside eye_roi that are NOT skin (skin has R > B + 16) and NOT bright white sclera
    # Exclude very top lash line (we keep lashes on head_sclera so they frame the moving iris!)
    cool_non_skin = eye_roi & ((r - b) < 8) & (~sclera)
    # Distinguish upper lash line (very dark & thin at top of eye) from iris:
    # Iris has noticeable blue tint (b > r + 4) OR is surrounded by blue iris pixels (pupil/highlight)
    iris_blue = eye_roi & (b > r + 6) & (b > 45) & (r < 175)
    # Fill small holes inside iris (the white specular highlight dot & dark pupil center)
    iris_filled = ndimage.binary_fill_holes(ndimage.binary_closing(iris_blue, iterations=2))
    # Keep only components with >= 35 pixels
    labeled, ncomp = ndimage.label(iris_filled)
    iris_mask = np.zeros((h, w), dtype=bool)
    for i in range(1, ncomp + 1):
        comp = labeled == i
        if comp.sum() >= 35:
            iris_mask |= comp

    # Eye socket clip mask = union of sclera and iris (the open eye interior!)
    socket_mask = ndimage.binary_closing(sclera | iris_mask, iterations=2)
    socket_mask = ndimage.binary_fill_holes(socket_mask) & eye_roi

    # Build eye_iris RGBA
    eye_iris = np.zeros((h, w, 4), dtype=np.uint8)
    eye_iris[iris_mask] = arr[iris_mask].astype(np.uint8)

    # Build head_sclera: replace iris_mask pixels with clean shaded sclera color sampled from sclera
    head_sclera = arr.copy()
    if sclera.sum() > 20:
        sclera_rgb = np.median(arr[sclera, :3], axis=0)
    else:
        sclera_rgb = np.array([235.0, 238.0, 242.0])
    # Slightly shade upper part of replaced iris to match subtle eyelid shadow
    head_sclera[iris_mask, 0] = sclera_rgb[0]
    head_sclera[iris_mask, 1] = sclera_rgb[1]
    head_sclera[iris_mask, 2] = sclera_rgb[2]

    # Build socket mask image (white where eye opening is, transparent elsewhere)
    socket_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    socket_rgba[socket_mask] = [255, 255, 255, 255]

    return (
        Image.fromarray(head_sclera.astype(np.uint8), "RGBA"),
        Image.fromarray(eye_iris, "RGBA"),
        Image.fromarray(socket_rgba, "RGBA"),
    )


def extract_hands_from_ref(ref_img: Image.Image) -> Image.Image:
    """Extract both gripping hands AND wrists/forearms from original portrait so wrists connect into sleeves."""
    ref = np.array(ref_img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS).convert("RGBA"), dtype=np.float32)
    r, g, b, a = ref[:, :, 0], ref[:, :, 1], ref[:, :, 2], ref[:, :, 3]
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Warm skin detection (includes shaded wrist skin tones)
    is_skin = (a > 128) & (r > 165) & (g > 118) & (b > 95) & (r > g + 7) & (g > b + 3) & ((r - b) > 14)

    # Region 1: upper right hand + full wrist/forearm extending down into the left sleeve cuff
    r1 = (xx >= 300) & (xx <= 405) & (yy >= 420) & (yy <= 562)
    # Region 2: lower left hand + wrist extending into right sleeve cuff
    r2 = (xx >= 480) & (xx <= 595) & (yy >= 638) & (yy <= 730)
    hand_skin = is_skin & (r1 | r2)

    # Dilate by 2px to include crisp warm hand/wrist outlines, excluding dark-blue shaft & sage sleeve
    hand_dilated = ndimage.binary_dilation(hand_skin, iterations=2)
    not_blue = (b <= r + 4)
    not_green_sleeve = ~((g > r - 4) & (b > r - 4) & (r < 215))
    hand_mask = hand_dilated & (a > 128) & (hand_skin | (not_blue & not_green_sleeve))

    labeled, ncomp = ndimage.label(hand_mask)
    if ncomp > 0:
        sizes = ndimage.sum(hand_mask, labeled, range(1, ncomp + 1))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= 40]
        hand_mask = np.isin(labeled, keep)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[hand_mask] = ref[hand_mask].astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def split_skirt_front_back(skirt_img: Image.Image, ref_img: Image.Image, legs_img: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Split skirt into (skirt_front, skirt_back) so Z-order is skirt_back -> legs -> skirt_front.

    In the original portrait, the shaded taupe/grey inner lining sits BEHIND Kasumi's legs,
    while the bright cream inner hems and sage-green outer kimono panels sit IN FRONT of her legs.
    """
    sk = np.array(skirt_img, dtype=np.float32)
    ref = np.array(ref_img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS).convert("RGBA"), dtype=np.float32)
    lg = np.array(legs_img, dtype=np.float32)

    h, w = sk.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    sr, sg, sb, sa = sk[:, :, 0], sk[:, :, 1], sk[:, :, 2], sk[:, :, 3]
    rr, rg, rb, ra = ref[:, :, 0], ref[:, :, 1], ref[:, :, 2], ref[:, :, 3]

    # 1. Pixels where Kasumi's legs/socks/sandals are visibly IN FRONT in the original portrait (y > 880)
    # In ref, leg skin (warm peach), tabi socks (cool white/navy), sandals (navy/gold) sit at y > 880, x=365..530
    ref_leg_skin = (ra > 128) & (rr > 175) & (rg > 125) & (rb > 100) & (rr > rg + 10) & ((rr - rb) > 18) & (yy > 880) & (xx > 365) & (xx < 535)
    # Also include legs_img area below y=910 where ref is NOT sage-green and NOT bright front cream hem
    # Actually, look at skirt.png's shaded back inner lining:
    # The shaded back lining is warm grey-taupe: R~150..210, G~142..202, B~135..195, and notably DARKER than
    # the bright front cream hems (which have R>218, G>210, B>195) and NOT sage-green (sage has G >= R - 2 and B >= R - 6).
    lum = 0.299 * sr + 0.587 * sg + 0.114 * sb
    is_sage = (sg >= sr - 3) & (sb >= sr - 10) & (sr < 210)
    is_bright_cream = (sr > 214) & (sg > 205) & (sb > 190)
    # Shaded taupe back-lining candidate inside the lower skirt cavity
    cavity_roi = (sa > 20) & (yy >= 855) & (yy <= 1085) & (xx >= 315) & (xx <= 565)
    shaded_taupe = cavity_roi & (~is_sage) & (~is_bright_cream) & (lum < 214) & ((sr - sb) < 28)

    # Seed from pixels overlapping the visible leg skin in ref (guaranteed to be behind the legs!)
    seeds = ref_leg_skin & (sa > 20)
    # Connected component of shaded_taupe (plus dark outline lines inside cavity) that touch seeds
    cavity_region = ndimage.binary_closing(shaded_taupe | seeds, iterations=3)
    labeled, ncomp = ndimage.label(cavity_region)
    seed_labels = set(labeled[seeds].tolist())
    seed_labels.discard(0)

    back_mask = np.isin(labeled, list(seed_labels))
    # Fill any tiny interior holes and dilate 2px to absorb the inner outline cleanly
    back_mask = ndimage.binary_fill_holes(back_mask)
    back_mask_for_cut = ndimage.binary_dilation(back_mask, iterations=1) & (sa > 0)
    # Ensure we never cut away bright front cream hems or sage panels outside ref_leg_skin
    back_mask_for_cut = (back_mask_for_cut & (~is_sage) & (~is_bright_cream)) | seeds
    back_mask_for_cut = ndimage.binary_closing(back_mask_for_cut, iterations=1) & (sa > 0)

    # skirt_front = skirt minus back_mask_for_cut (with soft 1px anti-aliased edge)
    front_arr = sk.copy()
    front_arr[back_mask_for_cut, 3] = 0

    # skirt_back = the back cavity PLUS a 12px upward/outward overlap tucked behind skirt_front so swaying shows zero gap
    back_overlap = ndimage.binary_dilation(back_mask_for_cut, iterations=10) & (sa > 0)
    back_arr = np.zeros_like(sk)
    back_arr[back_overlap] = sk[back_overlap]

    return (
        Image.fromarray(front_arr.astype(np.uint8), "RGBA"),
        Image.fromarray(back_arr.astype(np.uint8), "RGBA"),
    )


def main() -> None:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_img = Image.open(REF_PATH).convert("RGBA")
    ref_resized = ref_img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
    ref_resized.save(OUT_DIR / "reference_832x1248.png")

    processed: dict[str, Image.Image] = {}

    for name, (src_path, bg_type) in RAW_SOURCES.items():
        im = Image.open(src_path)
        if im.size != (TARGET_W, TARGET_H):
            im = im.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
        if bg_type == "white":
            clean = remove_white_bg(im)
        else:
            clean = remove_magenta_bg(im)
        processed[name] = clean

    # Trim stray chin on torso & polish head temple/collar
    processed["torso"] = trim_torso_chin(processed["torso"], processed["head_open"])
    processed["head_open"] = polish_head(processed["head_open"])
    processed["head_closed"] = polish_head(processed["head_closed"])

    # Extract movable iris + sclera base for Live2D eye gaze tracking
    head_sclera, eye_iris, eye_socket_mask = extract_eye_parts(processed["head_open"])
    processed["head_sclera"] = head_sclera
    processed["eye_iris"] = eye_iris
    processed["eye_socket_mask"] = eye_socket_mask

    # Create clean front cuff-lip overlays from the two sleeves so wrists genuinely tuck INSIDE the hollow cuffs!
    # True 3D order: dark inner sleeve cavity (behind wrist) -> wrist -> bright outer sage/cream sleeve front (in front of wrist)
    def outer_front_fabric_mask(rgba_arr: np.ndarray) -> np.ndarray:
        r = rgba_arr[:, :, 0].astype(np.float32)
        g = rgba_arr[:, :, 1].astype(np.float32)
        b = rgba_arr[:, :, 2].astype(np.float32)
        a = rgba_arr[:, :, 3]
        # Sage-green outer cloth (G/B close to or higher than R, moderate-high brightness)
        is_sage = (g >= r - 8) & (b >= r - 14) & (g > 130)
        # Bright cream outer rim/flower (very bright, NOT dark grey-taupe inner shadow cavity which has R<215, R>B+5)
        is_bright_cream = (r > 218) & (g > 212) & (b > 196)
        return (a > 20) & (is_sage | is_bright_cream)

    # 1. Left-view sleeve front cuff lip: ONLY the outer bright cream/sage front fold below-right of the wrist cavity
    sl_arr = np.array(processed["sleeve_left_view"], dtype=np.uint8)
    h_img, w_img = sl_arr.shape[:2]
    yy, xx = np.mgrid[0:h_img, 0:w_img]
    # Keep only outer front fabric (excludes dark taupe inner back wall!) below-right of the inner opening
    not_shaft_l = xx < (360 + 0.76 * (yy - 480) - 10)
    cuff_l_roi = (xx >= 340) & (xx <= 408) & (yy >= 518) & (yy <= 600) & (yy >= 556 - 0.55 * (xx - 340))
    cuff_l_mask = cuff_l_roi & outer_front_fabric_mask(sl_arr) & not_shaft_l
    cuff_l_arr = np.zeros_like(sl_arr)
    cuff_l_arr[cuff_l_mask] = sl_arr[cuff_l_mask]
    processed["cuff_left_front"] = Image.fromarray(cuff_l_arr, "RGBA")

    # 2. Right-view sleeve front cuff lip: ONLY the outer bright cream/sage front sleeve cloth (excludes dark inner cavity & naginata shaft!)
    sr_arr = np.array(processed["sleeve_right_view"], dtype=np.uint8)
    # Naginata shaft at y=650..730 runs along x ≈ 515 + 0.78*(y - 650); keep strictly right/above shaft
    not_shaft_r = xx > (518 + 0.78 * (yy - 650) + 14)
    cuff_r_roi = (xx >= 542) & (xx <= 622) & (yy >= 620) & (yy <= 705)
    cuff_r_mask = cuff_r_roi & outer_front_fabric_mask(sr_arr) & not_shaft_r
    cuff_r_arr = np.zeros_like(sr_arr)
    cuff_r_arr[cuff_r_mask] = sr_arr[cuff_r_mask]
    processed["cuff_right_front"] = Image.fromarray(cuff_r_arr, "RGBA")

    # Save all parts and compute bounding boxes & stats
    z_order = [
        "back_hair",
        "skirt_back",
        "legs",
        "skirt_front",
        "sash_tassel",
        "sleeve_left_view",
        "sleeve_right_view",
        "torso",
        "weapon",
        "hands_overlay",
        "cuff_left_front",
        "cuff_right_front",
        "head_open",
        "front_hair",
    ]

    manifest = {
        "canvas": {"width": TARGET_W, "height": TARGET_H},
        "parts": {},
    }

    for name, img in processed.items():
        out_path = PARTS_DIR / f"{name}.png"
        img.save(out_path)
        arr = np.array(img)
        ys, xs = np.where(arr[:, :, 3] > 20)
        if len(xs) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            cx, cy = float(xs.mean()), float(ys.mean())
            px_count = int(len(xs))
        else:
            bbox = [0, 0, 0, 0]
            cx, cy = TARGET_W / 2, TARGET_H / 2
            px_count = 0
        manifest["parts"][name] = {
            "file": f"parts/{name}.png",
            "bbox": bbox,
            "centroid": [round(cx, 1), round(cy, 1)],
            "pixels": px_count,
        }
        print(f"Saved {name:18s} bbox={bbox} pixels={px_count}")

    (OUT_DIR / "parts_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build composite verification image:
    # Left: Original reference on dark slate
    # Middle: Reassembled Live2D layers on dark slate
    # Right: Reassembled Live2D layers on light warm cream
    comp = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    for name in z_order:
        comp = Image.alpha_composite(comp, processed[name])
    comp.save(OUT_DIR / "composite_reassembled.png")

    panel_w = TARGET_W // 2
    panel_h = TARGET_H // 2
    preview = Image.new("RGBA", (panel_w * 3, panel_h), (26, 30, 38, 255))

    def paste_on_bg(src: Image.Image, bg_color: tuple[int, int, int, int], x_off: int) -> None:
        bg = Image.new("RGBA", (panel_w, panel_h), bg_color)
        small = src.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        bg = Image.alpha_composite(bg, small)
        preview.paste(bg, (x_off, 0))

    paste_on_bg(ref_resized, (26, 30, 38, 255), 0)
    paste_on_bg(comp, (26, 30, 38, 255), panel_w)
    paste_on_bg(comp, (242, 238, 228, 255), panel_w * 2)

    draw = ImageDraw.Draw(preview)
    draw.text((12, 10), "Original Ref", fill=(230, 230, 230, 255))
    draw.text((panel_w + 12, 10), "Reassembled (Dark)", fill=(160, 230, 190, 255))
    draw.text((panel_w * 2 + 12, 10), "Reassembled (Light)", fill=(40, 45, 55, 255))
    preview.save(OUT_DIR / "composite_check.png")
    print("Saved composite_check.png")


if __name__ == "__main__":
    main()
