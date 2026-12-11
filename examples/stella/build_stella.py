"""Unified build pipeline for Stella Live2D + WebGL 2D Relighting Studio.

1. Removes #FF00FF magenta chroma-key with spill suppression on all 12 generated Stella parts.
2. Trims any tiny residual neck sliver on head_closed to match pure hairless/neckless head_open.
3. Extracts Stella's emerald-green eye iris + eye_socket_mask for smooth mouse gaze tracking.
4. Builds clean front cuff-lip masks from sleeve_left_view & sleeve_right_view for inverted wrist masking.
5. Fuses Nano Banana 3 sculpted 3D Normal + Depth maps into each of the 11 Live2D layers with
   occlusion-aware fallback (zero foreground ghosts when animated) + metallic gold staff/ornament specular.
6. Exports composite_check.png and nb3_relight_check.png for visual verification.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path("/Users/wzf/g/CradoV2")
ARTIFACT_DIR = Path("/Users/wzf/.gemini/antigravity/brain/2186e850-8692-4fb6-b267-aff5ba1a10c0")
OUT_DIR = ROOT / "output" / "stella_live2d"
PARTS_DIR = OUT_DIR / "parts"
NORM_DIR = OUT_DIR / "parts_normal"
REF_PATH = ROOT / "assets" / "characters" / "stella" / "portrait.png"

# Square 1024x1024 canvas matching Stella's ~1:1 portrait (1201x1255)
W, H = 1024, 1024

RAW_PARTS = {
    "hood_back":         ARTIFACT_DIR / "stella_hood_back_v3_1796977759755.jpg",
    "back_hair":         ARTIFACT_DIR / "stella_back_hair_v3_1796977730672.jpg",
    "skirt_back":        ARTIFACT_DIR / "stella_skirt_back_1796974785148.jpg",
    "legs":              ARTIFACT_DIR / "stella_legs_boots_isolated_v2_1796974874497.jpg",
    "skirt_front":       ARTIFACT_DIR / "stella_skirt_front_clean_1796974843817.jpg",
    "torso":             ARTIFACT_DIR / "stella_torso_isolated_v2_1796974845252.jpg",
    "sleeve_left_view":  ARTIFACT_DIR / "stella_left_sleeve_isolated_1796974985012.jpg",
    "sleeve_right_view": ARTIFACT_DIR / "stella_left_sleeve_isolated_v3_1796975114439.jpg",
    "head_open":         ARTIFACT_DIR / "stella_head_only_clean_1796975027326.jpg",
    "head_closed":       ARTIFACT_DIR / "stella_head_closed_eyes_v3_1796975094490.jpg",
    "hood_front":        ARTIFACT_DIR / "stella_hood_front_v3_1796977778353.jpg",
    "front_hair":        ARTIFACT_DIR / "stella_front_hair_final_1796975081157.jpg",
    "weapon":            ARTIFACT_DIR / "stella_weapon_v2_1796975027890.jpg",
    "hands_overlay":     ARTIFACT_DIR / "hands_overlay_v3_1796975060508.jpg",
}

NB3_NORMAL_PATH = ARTIFACT_DIR / "stella_normal_map_v2_1796975028014.jpg"
NB3_DEPTH_PATH = ARTIFACT_DIR / "stella_depth_map_1796974991679.jpg"

Z_ORDER = [
    "hood_back",
    "back_hair",
    "skirt_back",
    "legs",
    "skirt_front",
    "torso",
    "sleeve_left_view",
    "sleeve_right_view",
    "head_open",
    "hood_front",
    "front_hair",
    "weapon",
    "hands_overlay",
]

PART_SPECS = {
    "hood_back":         {"z_base": 0.06, "z_span": 0.10, "puff": 0.75, "smooth": 9.0,  "rim": 0.85, "mode": "sdf"},
    "back_hair":         {"z_base": 0.14, "z_span": 0.14, "puff": 0.85, "smooth": 9.0,  "rim": 0.95, "mode": "sdf"},
    "skirt_back":        {"z_base": 0.22, "z_span": 0.10, "puff": 0.65, "smooth": 10.0, "rim": 0.25, "mode": "sdf"},
    "legs":              {"z_base": 0.32, "z_span": 0.12, "puff": 0.95, "smooth": 6.0,  "rim": 0.65, "mode": "boots"},
    "skirt_front":       {"z_base": 0.44, "z_span": 0.14, "puff": 0.92, "smooth": 8.0,  "rim": 0.78, "mode": "sdf"},
    "torso":             {"z_base": 0.54, "z_span": 0.10, "puff": 0.88, "smooth": 8.0,  "rim": 0.55, "mode": "torso"},
    "sleeve_left_view":  {"z_base": 0.58, "z_span": 0.12, "puff": 0.90, "smooth": 8.0,  "rim": 0.82, "mode": "sdf"},
    "sleeve_right_view": {"z_base": 0.64, "z_span": 0.14, "puff": 0.92, "smooth": 8.0,  "rim": 0.88, "mode": "sdf"},
    "head_open":         {"z_base": 0.70, "z_span": 0.12, "puff": 1.00, "smooth": 8.0,  "rim": 0.70, "mode": "head"},
    "hood_front":        {"z_base": 0.76, "z_span": 0.10, "puff": 0.90, "smooth": 8.0,  "rim": 0.92, "mode": "sdf"},
    "front_hair":        {"z_base": 0.82, "z_span": 0.10, "puff": 0.88, "smooth": 6.0,  "rim": 0.95, "mode": "front_hair"},
    "weapon":            {"z_base": 0.88, "z_span": 0.10, "puff": 1.15, "smooth": 4.0,  "rim": 1.00, "mode": "weapon"},
    "hands_overlay":     {"z_base": 0.92, "z_span": 0.06, "puff": 0.90, "smooth": 5.0,  "rim": 0.60, "mode": "sdf"},
}


def remove_magenta_bg(img: Image.Image) -> Image.Image:
    rgb = np.array(img.convert("RGB"), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    magenta_score = np.minimum(r, b) - g
    dist_mag = np.sqrt((255.0 - r) ** 2 + g ** 2 + (255.0 - b) ** 2)

    hard_bg = (magenta_score > 115.0) | (dist_mag < 125.0)
    # Start keying only above magenta_score > 55 so cool lavender-grey shadows on white cloth stay 100% opaque!
    alpha = np.clip(1.0 - (magenta_score - 55.0) / (115.0 - 55.0), 0.0, 1.0) * 255.0
    alpha[hard_bg] = 0.0

    # Remove tiny JPEG speckles
    fg_bin = alpha > 20.0
    labeled, ncomp = ndimage.label(fg_bin)
    if ncomp > 1:
        sizes = ndimage.sum(fg_bin, labeled, range(1, ncomp + 1))
        keep = [i + 1 for i, sz in enumerate(sizes) if sz >= 50]
        alpha[~np.isin(labeled, keep)] = 0.0

    fg_mask = alpha > 0
    edge_zone = ndimage.binary_dilation(~fg_mask, iterations=4) & fg_mask
    out_rgb = rgb.copy()

    semi = (alpha > 4) & (alpha < 252)
    a_norm = np.clip(alpha[semi] / 255.0, 0.15, 1.0)
    out_rgb[semi, 0] = np.clip((r[semi] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)
    out_rgb[semi, 1] = np.clip(g[semi] / a_norm, 0.0, 255.0)
    out_rgb[semi, 2] = np.clip((b[semi] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)

    er, eg, eb = out_rgb[edge_zone, 0], out_rgb[edge_zone, 1], out_rgb[edge_zone, 2]
    spill = np.maximum(0.0, np.minimum(er, eb) - eg - 8.0)
    out_rgb[edge_zone, 0] = np.clip(er - spill * 0.75, 0.0, 255.0)
    out_rgb[edge_zone, 2] = np.clip(eb - spill * 0.75, 0.0, 255.0)

    return Image.fromarray(np.dstack([out_rgb, alpha]).astype(np.uint8), "RGBA")


def extract_stella_eye_parts(head_open_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Extract Stella's complete irises (dark upper pupil + highlight + green lower iris) and sclera base."""
    arr = np.array(head_open_img, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Separate upper eyelash arch from eyeball interior for each eye (calibrated on 1024x1024 head_open)
    # Left eye (viewer's left, main eye): lash underside arches through (600,344)-(616,335)-(626,335)-(637,338)
    lash_y_left = 335.2 + 0.018 * (xx - 622.0) ** 2
    left_eye_box = (xx >= 598) & (xx <= 640) & (yy >= lash_y_left) & (yy <= 370) & (a > 128)
    left_iris_box = (xx >= 611) & (xx <= 636) & (yy >= lash_y_left) & (yy <= 370) & (a > 128)

    # Right eye (viewer's right, far eye): lash underside slopes gently from (660,356) to (674,353)
    lash_y_right = 354.5 - 0.15 * (xx - 666.0)
    right_eye_box = (xx >= 655) & (xx <= 674) & (yy >= lash_y_right) & (yy <= 378) & (a > 128)
    right_iris_box = (xx >= 656) & (xx <= 672) & (yy >= lash_y_right) & (yy <= 378) & (a > 128)

    # Iris pixels: emerald-green lower iris OR dark forest-black upper iris/pupil (never warm skin!)
    is_skin = (r > 155) & ((r - b) > 16) & (r >= g)
    is_green = (g > r + 4) & (g > 42) & (r < 190)
    is_dark = (lum < 148) & (~is_skin)
    raw_iris = (left_iris_box | right_iris_box) & (is_green | is_dark)

    # Keep main connected components (the two irises) and fill enclosed white specular highlights!
    iris_closed = ndimage.binary_fill_holes(ndimage.binary_closing(raw_iris, iterations=1))
    labeled, ncomp = ndimage.label(iris_closed)
    iris_mask = np.zeros((h, w), dtype=bool)
    for i in range(1, ncomp + 1):
        comp = labeled == i
        if comp.sum() >= 60:
            iris_mask |= comp

    # Sclera pixels inside the two eye openings (strictly below upper lashes)
    eye_open_box = left_eye_box | right_eye_box
    sclera = eye_open_box & (~iris_mask) & (r > 170) & (g > 170) & (b > 165) & ((r - b) < 22)

    # Eye socket clip mask = union of sclera + iris, strictly below upper lashes
    socket_mask = ndimage.binary_fill_holes(ndimage.binary_closing(sclera | iris_mask, iterations=2)) & eye_open_box

    # Build eye_iris and extend top 5px upward with dark upper-iris pigment (hidden under lash at rest,
    # slides smoothly out when looking downward without a flat chopped top edge!)
    eye_iris = np.zeros((h, w, 4), dtype=np.uint8)
    eye_iris[iris_mask] = arr[iris_mask].astype(np.uint8)
    for x_i in range(611, 673):
        ys_col = np.where(iris_mask[:, x_i])[0]
        if len(ys_col) < 6:
            continue
        y_top = int(ys_col.min())
        # Only extend if this column's top touches the upper eyelash boundary
        y_lash = lash_y_left[y_top, x_i] if x_i < 648 else lash_y_right[y_top, x_i]
        if y_top <= y_lash + 3.0:
            top_col = arr[y_top : min(h, y_top + 3), x_i, :3].mean(axis=0)
            for dy in range(1, 6):
                yy_ext = y_top - dy
                if yy_ext >= 0 and eye_iris[yy_ext, x_i, 3] == 0:
                    eye_iris[yy_ext, x_i, :3] = np.clip(top_col, 0, 255).astype(np.uint8)
                    eye_iris[yy_ext, x_i, 3] = 255

    # Dilate iris_mask by 1px on head_sclera to erase any dark anti-aliased fringe left on sclera
    erase_mask = ndimage.binary_dilation(iris_mask, iterations=1) & eye_open_box
    head_sclera = arr.copy()
    sclera_med = np.median(arr[sclera, :3], axis=0) if sclera.sum() > 20 else np.array([238.0, 240.0, 242.0])

    # Fill erased iris area with clean sclera + subtle warm-taupe upper-lash shadow gradient
    ys_e, xs_e = np.where(erase_mask)
    for y_i, x_i in zip(ys_e, xs_e):
        dy_lash = (y_i - lash_y_left[y_i, x_i]) if x_i < 648 else (y_i - lash_y_right[y_i, x_i])
        shadow_t = float(np.clip(dy_lash / 10.0, 0.0, 1.0))
        top_tint = np.array([188.0, 182.0, 185.0], dtype=np.float32)
        head_sclera[y_i, x_i, :3] = top_tint * (1.0 - shadow_t) + sclera_med * shadow_t

    socket_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    socket_rgba[socket_mask] = [255, 255, 255, 255]

    return (
        Image.fromarray(np.clip(head_sclera, 0, 255).astype(np.uint8), "RGBA"),
        Image.fromarray(eye_iris, "RGBA"),
        Image.fromarray(socket_rgba, "RGBA"),
    )


def normalize_normals(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return nx / length, ny / length, nz / length


def sdf_volume_height(alpha_mask: np.ndarray, smooth_sigma: float) -> np.ndarray:
    dist = ndimage.distance_transform_edt(alpha_mask).astype(np.float32)
    if dist.max() < 1e-3:
        return np.zeros_like(dist)
    scale = max(14.0, float(np.percentile(dist[alpha_mask], 88)) * 0.95)
    h = 1.0 - np.exp(-dist / scale)
    h = ndimage.gaussian_filter(h, sigma=smooth_sigma)
    m_max = float(h[alpha_mask].max()) if alpha_mask.any() else 1.0
    if m_max > 1e-5:
        h = np.clip(h / m_max, 0.0, 1.0)
    return h * alpha_mask.astype(np.float32)


def height_to_normal(height: np.ndarray, strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gy, gx = np.gradient(height)
    nx = -gx * strength * 42.0
    ny = gy * strength * 42.0
    nz = np.ones_like(height, dtype=np.float32)
    return normalize_normals(nx, ny, nz)


def detect_stella_metal(rgba: np.ndarray, mode: str) -> np.ndarray:
    """Detect antique-gold staff, waist star clasp, and boot gold ornaments — NEVER skin!"""
    r = rgba[:, :, 0].astype(np.float32)
    g = rgba[:, :, 1].astype(np.float32)
    b = rgba[:, :, 2].astype(np.float32)
    a = rgba[:, :, 3] > 20
    # Antique gold signature: warm ochre-gold (R > G > B + 28, strong yellow-gold saturation)
    is_gold = a & (r > 135) & (g > 100) & (r > g + 12) & (g > b + 24) & ((r - b) > 45)
    spec = np.zeros(a.shape, dtype=np.float32)

    if mode == "weapon":
        # Entire golden star staff is sculpted metallic antique gold (except dark center disk)
        is_dark_disk = a & (r < 90) & (g < 85) & (b < 85)
        spec[a & (~is_dark_disk)] = 0.88
        spec[is_dark_disk] = 0.35
    elif mode == "torso":
        # Restrict strictly to waist star clasp (y > 470), never neck!
        yy, _ = np.mgrid[0:H, 0:W]
        spec[is_gold & (yy > 470)] = 0.82
    elif mode == "boots":
        # Gold ankle stars & boot toe caps (y > 780)
        yy, _ = np.mgrid[0:H, 0:W]
        spec[is_gold & (yy > 780)] = 0.72
    elif mode == "back_hair":
        spec[a] = 0.08

    spec = ndimage.gaussian_filter(spec, sigma=1.5) * a.astype(np.float32)
    return np.clip(spec, 0.0, 1.0)


def fallback_normal_and_height(mask: np.ndarray, spec: dict, head_bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mode = spec["mode"]
    if mode == "head":
        hx0, hy0, hx1, hy1 = head_bbox
        cx = (hx0 + hx1) * 0.5 + (hx1 - hx0) * 0.08
        cy = (hy0 + hy1) * 0.5
        rx = max(40.0, (hx1 - hx0) * 0.52)
        ry = max(40.0, (hy1 - hy0) * 0.55)
        nx = (xx - cx) / rx + 0.22
        ny = -(yy - cy) / ry - 0.04
        r2 = np.clip(nx * nx + ny * ny, 0.0, 0.88)
        nz = np.sqrt(1.0 - r2)
        nx, ny, nz = normalize_normals(nx * 0.85, ny * 0.78, nz)
        return nx, ny, nz, np.clip(nz, 0.0, 1.0) * mask.astype(np.float32)
    else:
        h_sdf = sdf_volume_height(mask, spec["smooth"])
        nx, ny, nz = height_to_normal(h_sdf, spec["puff"])
        return nx, ny, nz, h_sdf


def find_best_shift(part_img: Image.Image, ref_rgba: np.ndarray, max_shift: int = 8) -> tuple[int, int]:
    """Find integer (dx, dy) shift that best aligns a generated part's interior pixels to ref_rgba."""
    arr = np.array(part_img, dtype=np.float32)
    mask = arr[:, :, 3] > 180
    # Erode 3px to avoid border noise
    interior = ndimage.binary_erosion(mask, iterations=3)
    if interior.sum() < 200:
        return (0, 0)
    ys, xs = np.where(interior)
    # Subsample up to 4000 points for fast exact search
    step = max(1, len(xs) // 4000)
    ys, xs = ys[::step], xs[::step]
    p_rgb = arr[ys, xs, :3]

    best_score = 1e18
    best_d = (0, 0)
    # Coarse step 2, then fine step 1 around best
    for stride, rng in [(2, range(-max_shift, max_shift + 1, 2)), (1, None)]:
        if stride == 2:
            candidates = [(dx, dy) for dx in rng for dy in rng]
        else:
            bx, by = best_d
            candidates = [(bx + dx, by + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        for dx, dy in candidates:
            nx = np.clip(xs + dx, 0, W - 1)
            ny = np.clip(ys + dy, 0, H - 1)
            r_a = ref_rgba[ny, nx, 3]
            r_rgb = ref_rgba[ny, nx, :3]
            # Penalize pixels landing outside ref alpha + RGB L1 error
            diff = np.mean(np.abs(p_rgb - r_rgb), axis=1)
            # Use robust 45th-percentile error (ignores occluded pixels where part is behind another layer!)
            err = np.where(r_a > 40, diff, 180.0)
            score = float(np.percentile(err, 45))
            if score < best_score:
                best_score = score
                best_d = (dx, dy)
    return best_d


def shift_image(img: Image.Image, dx: int, dy: int) -> Image.Image:
    if dx == 0 and dy == 0:
        return img
    return img.transform((W, H), Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.Resampling.BILINEAR)


def main() -> None:
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)

    # Save reference resized to 1024x1024 (matching NB3's 1:1 framing)
    ref_raw = Image.open(REF_PATH).convert("RGBA")
    ref_sq = ref_raw.resize((W, H), Image.Resampling.LANCZOS)
    ref_sq.save(OUT_DIR / "reference_1024.png")
    ref_rgba = np.array(ref_sq, dtype=np.float32)

    processed: dict[str, Image.Image] = {}
    for name, src_path in RAW_PARTS.items():
        im = Image.open(src_path)
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.LANCZOS)
        processed[name] = remove_magenta_bg(im)

    # Method 2: Per-part sub-pixel translation alignment to original reference
    print("Per-part alignment shifts (dx, dy):")
    head_shift = (0, 0)
    for name in Z_ORDER:
        dx, dy = find_best_shift(processed[name], ref_rgba, max_shift=7)
        if name == "head_open":
            head_shift = (dx, dy)
        if dx != 0 or dy != 0:
            processed[name] = shift_image(processed[name], dx, dy)
        print(f"  {name:18s} shift=({dx:+d}, {dy:+d})")
    if head_shift != (0, 0):
        processed["head_closed"] = shift_image(processed["head_closed"], head_shift[0], head_shift[1])

    # Clip head_closed cleanly to head_open's silhouette mask
    ho_arr = np.array(processed["head_open"], dtype=np.uint8)
    hc_arr = np.array(processed["head_closed"], dtype=np.uint8)
    ho_mask_dil = ndimage.binary_dilation(ho_arr[:, :, 3] > 20, iterations=3)
    hc_arr[~ho_mask_dil, 3] = 0
    processed["head_closed"] = Image.fromarray(hc_arr, "RGBA")

    # Prevent upper wrist extension on hands_overlay from overlapping IN FRONT of the golden staff shaft!
    ho_hand = np.array(processed["hands_overlay"], dtype=np.uint8)
    wp_alpha = np.array(processed["weapon"], dtype=np.uint8)[:, :, 3]
    hyy_h, _ = np.mgrid[0:H, 0:W]
    wrist_over_staff = (hyy_h > 492) & (hyy_h < 535) & (wp_alpha > 40)
    ho_hand[wrist_over_staff, 3] = 0
    processed["hands_overlay"] = Image.fromarray(ho_hand, "RGBA")

    # Method 1: Original-Pixel Anchoring on all visible (unoccluded) pixels + restore uncovered ref tips!
    # 1a. Compute front-to-back visibility ownership per pixel
    part_arrs = {k: np.array(processed[k], dtype=np.float32) for k in Z_ORDER}
    owner_map = np.full((H, W), -1, dtype=np.int32)
    for idx in range(len(Z_ORDER) - 1, -1, -1):
        name = Z_ORDER[idx]
        m = (part_arrs[name][:, :, 3] > 60) & (owner_map == -1)
        owner_map[m] = idx

    # 1b. Assign each CONNECTED component of uncovered ref pixels as ONE cohesive piece to its majority nearest owner
    #     (prevents Voronoi zipper/comb seams when an uncovered tab sits between two moving layers!)
    ref_fg = ref_rgba[:, :, 3] > 20
    uncovered = ref_fg & (owner_map == -1)
    if uncovered.any():
        has_owner = owner_map >= 0
        _, inds = ndimage.distance_transform_edt(~has_owner, return_indices=True)
        nearest_owner = owner_map[inds[0], inds[1]]
        lbl_u, n_u = ndimage.label(uncovered)
        for cid in range(1, n_u + 1):
            comp_m = lbl_u == cid
            vals, counts = np.unique(nearest_owner[comp_m], return_counts=True)
            best_owner = int(vals[np.argmax(counts)])
            owner_map[comp_m] = best_owner
        print(f"Restored {int(uncovered.sum())} uncovered ref pixels ({n_u} cohesive islands) to single owners")

    # 1c. Anchor visible pixels of each part to lossless ref RGB (smooth 2px blend into AI-inpainted occluded zones)
    for idx, name in enumerate(Z_ORDER):
        arr = part_arrs[name]
        vis_own = (owner_map == idx) & ref_fg
        # Only anchor where ref and part agree (or where ref was uncovered and restored to this part)
        w_anchor = ndimage.gaussian_filter(vis_own.astype(np.float32), sigma=1.2)
        w_anchor = np.clip(w_anchor * 1.15, 0.0, 1.0) * ref_fg.astype(np.float32)
        # Keep AI inpainting strictly untouched outside vis_own + 2px feather
        arr[:, :, :3] = arr[:, :, :3] * (1.0 - w_anchor[:, :, None]) + ref_rgba[:, :, :3] * w_anchor[:, :, None]
        # Restore exact ref alpha on uncovered tips assigned to this part, and clip stray overhang outside ref_fg on visible outer boundary
        restored_here = uncovered & (owner_map == idx)
        arr[restored_here, 3] = ref_rgba[restored_here, 3]
        # Clean stray outside-ref pixels on visible boundary (only if not covered by ref at all)
        stray_outside = (owner_map == idx) & (ref_rgba[:, :, 3] < 8)
        arr[stray_outside, 3] = np.minimum(arr[stray_outside, 3], ref_rgba[stray_outside, 3])
        processed[name] = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

    # Build tight front cuff-lip masks (ONLY cover wrist ends tucked inside sleeve cuffs, never mid-wrist!)
    sr_arr = np.array(processed["sleeve_right_view"], dtype=np.uint8)
    sl_arr = np.array(processed["sleeve_left_view"], dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    sr_lum = 0.299 * sr_arr[:, :, 0] + 0.587 * sr_arr[:, :, 1] + 0.114 * sr_arr[:, :, 2]
    cuff_r_mask = (sr_arr[:, :, 3] > 20) & (sr_lum > 155) & (xx >= 522) & (xx <= 590) & (yy >= 530) & (yy <= 620)
    cuff_r_arr = np.zeros_like(sr_arr)
    cuff_r_arr[cuff_r_mask] = sr_arr[cuff_r_mask]
    processed["cuff_right_front"] = Image.fromarray(cuff_r_arr, "RGBA")

    sl_lum = 0.299 * sl_arr[:, :, 0] + 0.587 * sl_arr[:, :, 1] + 0.114 * sl_arr[:, :, 2]
    cuff_l_mask = (sl_arr[:, :, 3] > 20) & (sl_lum > 155) & (xx >= 442) & (xx <= 505) & (yy >= 468) & (yy <= 535)
    cuff_l_arr = np.zeros_like(sl_arr)
    cuff_l_arr[cuff_l_mask] = sl_arr[cuff_l_mask]
    processed["cuff_left_front"] = Image.fromarray(cuff_l_arr, "RGBA")

    # Extract emerald-green eye iris + sclera base
    head_sclera, eye_iris, eye_socket_mask = extract_stella_eye_parts(processed["head_open"])
    processed["head_sclera"] = head_sclera
    processed["eye_iris"] = eye_iris
    processed["eye_socket_mask"] = eye_socket_mask

    # Compute head bbox for analytical sphere normal
    hys, hxs = np.where(ho_arr[:, :, 3] > 20)
    head_bbox = (int(hxs.min()), int(hys.min()), int(hxs.max()), int(hys.max()))

    # Save all color parts + manifest
    manifest = {"canvas": {"width": W, "height": H}, "parts": {}}
    for name, img in processed.items():
        img.save(PARTS_DIR / f"{name}.png")
        arr = np.array(img)
        ys, xs = np.where(arr[:, :, 3] > 20)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 0, 0]
        manifest["parts"][name] = {"file": f"parts/{name}.png", "bbox": bbox, "pixels": int(len(xs))}
        print(f"Saved {name:18s} bbox={bbox} px={len(xs)}")

    (OUT_DIR / "parts_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Composite verification (Ref vs Reassembled Dark vs Reassembled Light)
    comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for name in Z_ORDER:
        comp = Image.alpha_composite(comp, processed[name])
    comp.save(OUT_DIR / "composite_reassembled.png")

    pw = 420
    preview = Image.new("RGBA", (pw * 3, pw), (24, 28, 36, 255))
    for idx, (src, bgc, lbl, tc) in enumerate([
        (ref_sq, (24, 28, 36, 255), "Original Stella Ref", (230, 230, 230, 255)),
        (comp, (24, 28, 36, 255), "Reassembled (Dark)", (160, 230, 190, 255)),
        (comp, (242, 238, 228, 255), "Reassembled (Light)", (40, 45, 55, 255)),
    ]):
        bg = Image.new("RGBA", (pw, pw), bgc)
        bg = Image.alpha_composite(bg, src.resize((pw, pw), Image.Resampling.LANCZOS))
        preview.paste(bg, (idx * pw, 0))
        ImageDraw.Draw(preview).text((idx * pw + 12, 10), lbl, fill=tc)
    preview.save(OUT_DIR / "composite_check.png")
    preview.save(ARTIFACT_DIR / "stella_composite_check.png")

    # --- Align & Fuse Nano Banana 3 sculpted 3D Normal + Depth into each Live2D part ---
    # Align NB3 normal map and NB3 depth map INDEPENDENTLY using each map's OWN foreground silhouette bbox!
    nb3_n_raw = Image.open(NB3_NORMAL_PATH).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    nb3_d_raw = Image.open(NB3_DEPTH_PATH).convert("L").resize((W, H), Image.Resampling.LANCZOS)

    comp_a = np.array(comp)[:, :, 3] > 40
    cy_s, cx_s = np.where(comp_a)
    cx0, cy0, cx1, cy1 = int(cx_s.min()), int(cy_s.min()), int(cx_s.max()), int(cy_s.max())

    def align_to_comp(img: Image.Image, fg_mask: np.ndarray, fill) -> Image.Image:
        ys_m, xs_m = np.where(fg_mask)
        mx0, my0, mx1, my1 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())
        sx = (mx1 - mx0) / max(cx1 - cx0, 1)
        sy = (my1 - my0) / max(cy1 - cy0, 1)
        tx = mx0 - sx * cx0
        ty = my0 - sy * cy0
        print(f"  Aligned bbox ({mx0},{my0},{mx1},{my1}) -> ({cx0},{cy0},{cx1},{cy1}) scale=({sx:.4f},{sy:.4f}) shift=({tx:.1f},{ty:.1f})")
        return img.transform((W, H), Image.Transform.AFFINE, (sx, 0, tx, 0, sy, ty), resample=Image.Resampling.BILINEAR, fillcolor=fill)

    n_arr0 = np.array(nb3_n_raw, dtype=np.float32)
    n_bg = np.median(n_arr0[:20, :20].reshape(-1, 3), axis=0)
    n_fg = np.sqrt(np.sum((n_arr0 - n_bg) ** 2, axis=2)) > 18.0
    d_fg = np.array(nb3_d_raw) > 18

    print("Aligning NB3 normal map independently:")
    nb3_n_aligned = align_to_comp(nb3_n_raw, n_fg, (128, 128, 255))
    print("Aligning NB3 depth map independently:")
    nb3_d_aligned = align_to_comp(nb3_d_raw, d_fg, 0)

    nb3_n = np.array(nb3_n_aligned, dtype=np.float32) / 255.0
    nb3_nx, nb3_ny, nb3_nz = normalize_normals(nb3_n[:, :, 0] * 2.0 - 1.0, nb3_n[:, :, 1] * 2.0 - 1.0, np.clip(nb3_n[:, :, 2] * 2.0 - 1.0, 0.08, 1.0))
    nb3_d = np.array(nb3_d_aligned, dtype=np.float32) / 255.0

    # Front-to-back visibility masks so occluded regions cleanly fall back to SDF/analytical normal
    part_rgbas = {k: np.array(processed[k], dtype=np.uint8) for k in Z_ORDER}
    occ_front = np.zeros((H, W), dtype=bool)
    vis_masks: dict[str, np.ndarray] = {}
    for name in reversed(Z_ORDER):
        am = part_rgbas[name][:, :, 3] > 20
        vis_masks[name] = am & (~ndimage.binary_dilation(occ_front, iterations=2))
        occ_front |= (part_rgbas[name][:, :, 3] > 90)

    comp_n = Image.new("RGBA", (W, H), (128, 128, 255, 0))
    comp_dm = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    for name in Z_ORDER:
        rgba = part_rgbas[name]
        alpha = rgba[:, :, 3]
        mask = alpha > 16
        spec = PART_SPECS[name]

        fb_nx, fb_ny, fb_nz, fb_h = fallback_normal_and_height(mask, spec, head_bbox)
        vis_f = ndimage.gaussian_filter(vis_masks[name].astype(np.float32), sigma=3.5)
        nb3_val = ndimage.gaussian_filter((nb3_d > 0.04).astype(np.float32), sigma=1.5)
        w_nb3 = np.clip(vis_f * nb3_val, 0.0, 1.0)
        if spec["mode"] == "head":
            w_nb3 *= 0.62

        nx, ny, nz = normalize_normals(w_nb3 * nb3_nx + (1.0 - w_nb3) * fb_nx, w_nb3 * nb3_ny + (1.0 - w_nb3) * fb_ny, w_nb3 * nb3_nz + (1.0 - w_nb3) * fb_nz)
        n_r = np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_g = np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_b = np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_r[~mask] = 128; n_g[~mask] = 128; n_b[~mask] = 255
        n_img = Image.fromarray(np.dstack([n_r, n_g, n_b, alpha]), "RGBA")

        vm = vis_masks[name] & (nb3_d > 0.05)
        if vm.sum() > 50:
            p_lo, p_hi = np.percentile(nb3_d[vm], [5, 95])
            local_h = np.clip((nb3_d - p_lo) / max(p_hi - p_lo, 0.05), 0.0, 1.0)
        else:
            local_h = fb_h

        fused_h = w_nb3 * local_h + (1.0 - w_nb3) * fb_h
        depth = np.clip(spec["z_base"] + fused_h * spec["z_span"], 0.0, 1.0)
        metal = detect_stella_metal(rgba, spec["mode"])
        rim_w = np.full((H, W), spec["rim"], dtype=np.float32) * mask.astype(np.float32)

        # Nearest-neighbor edge padding on depth/metal/rim so anti-aliased borders NEVER blend toward 0!
        solid = alpha > 160
        if solid.any():
            _, inds = ndimage.distance_transform_edt(~solid, return_indices=True)
            depth_pad = depth[inds[0], inds[1]]
            metal_pad = metal[inds[0], inds[1]]
            rim_pad = rim_w[inds[0], inds[1]]
        else:
            depth_pad, metal_pad, rim_pad = depth, metal, rim_w

        dm_img = Image.fromarray(np.dstack([
            np.clip(np.round(depth_pad * 255.0), 0, 255).astype(np.uint8),
            np.clip(np.round(metal_pad * 255.0), 0, 255).astype(np.uint8),
            np.clip(np.round(rim_pad * 255.0), 0, 255).astype(np.uint8),
            alpha,
        ]), "RGBA")

        n_img.save(NORM_DIR / f"{name}_n.png")
        dm_img.save(NORM_DIR / f"{name}_dm.png")
        comp_n = Image.alpha_composite(comp_n, n_img)
        comp_dm = Image.alpha_composite(comp_dm, dm_img)

    # Save Stella 2-panel Fused Normal + Studio Clay preview
    n_arr = (np.array(comp_n, dtype=np.float32)[:, :, :3] / 255.0) * 2.0 - 1.0
    n_arr /= np.sqrt(np.sum(n_arr ** 2, axis=2, keepdims=True)) + 1e-6
    alpha_f = np.array(comp, dtype=np.float32)[:, :, 3:4] / 255.0
    l_dir = np.array([0.62, 0.45, 0.64], dtype=np.float32)
    l_dir /= np.linalg.norm(l_dir)
    ndotl = np.sum(n_arr * l_dir[None, None, :], axis=2, keepdims=True)
    clay_rgb = np.repeat(0.15 + 0.68 * np.clip(ndotl, 0.0, 1.0) ** 0.95 + 0.08 * np.clip(-ndotl, 0.0, 1.0), 3, axis=2)

    cw = 480
    sheet = Image.new("RGBA", (cw * 2, cw), (22, 26, 35, 255))
    bg_f = np.array([22 / 255.0, 26 / 255.0, 35 / 255.0], dtype=np.float32)[None, None, :]
    for idx, (rgb01, lbl) in enumerate([(np.array(comp_n, dtype=np.float32)[:, :, :3] / 255.0, "Stella NB3 Fused Normal"), (clay_rgb, "Stella NB3 Studio Clay")]):
        p = np.clip(rgb01 * alpha_f + bg_f * (1.0 - alpha_f), 0.0, 1.0)
        sheet.paste(Image.fromarray((p * 255).astype(np.uint8), "RGB").convert("RGBA").resize((cw, cw), Image.Resampling.LANCZOS), (idx * cw, 0))
        ImageDraw.Draw(sheet).text((idx * cw + 12, 10), lbl, fill=(238, 232, 218, 255))
    sheet.save(OUT_DIR / "nb3_relight_check.png")
    sheet.save(ARTIFACT_DIR / "stella_nb3_relight_check.png")
    print("Saved Stella composite_check.png & nb3_relight_check.png")


if __name__ == "__main__":
    main()
