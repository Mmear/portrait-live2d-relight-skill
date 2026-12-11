"""Fuse Nano Banana 3 sculpted 3D Normal + Depth maps into each of Kasumi's 11 Live2D parts.

Strategy (Hybrid Neural-Sculpt + Layered Live2D):
- For every pixel of a part that is VISIBLE in the original front-to-back composite:
  use Nano Banana 3's rich 3D-sculpted tangent-space normal (braids, hair waves, kimono folds,
  layered skirt pleats, obi clasp, sandals, naginata) and blend NB3 depth with our clean
  per-layer Z-depth separation.
- For pixels of a part that were OCCLUDED by a closer layer in the original portrait (e.g.,
  torso/sleeve behind the naginata, back_hair behind the body, forehead behind front_hair):
  smoothly fall back to our clean SDF/analytical normal & depth so moving parts in Live2D
  never carry a ghost imprint of foreground layers.
- Keep our clean metallic/gold specular mask (weapon blade + obi belt y>545 + gold ornaments,
  strictly excluding skin/neck!).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path("/Users/wzf/g/CradoV2/output/kasumi_live2d")
PARTS_DIR = ROOT / "parts"
NORM_DIR = ROOT / "parts_normal"
ARTIFACT_DIR = Path("/Users/wzf/.gemini/antigravity/brain/2186e850-8692-4fb6-b267-aff5ba1a10c0")

NB3_NORMAL_PATH = ARTIFACT_DIR / "kasumi_normal_map_smooth_face_1796972373148.jpg"
NB3_DEPTH_PATH = ARTIFACT_DIR / "kasumi_depth_map_1796972230996.jpg"

W, H = 832, 1248

PART_SPECS = {
    "back_hair":        {"z_base": 0.08, "z_span": 0.14, "puff": 0.85, "smooth": 9.0,  "rim": 0.95, "mode": "sdf"},
    "skirt_back":       {"z_base": 0.18, "z_span": 0.10, "puff": 0.65, "smooth": 10.0, "rim": 0.25, "mode": "sdf"},
    "legs":             {"z_base": 0.30, "z_span": 0.12, "puff": 0.95, "smooth": 6.0,  "rim": 0.65, "mode": "sdf"},
    "skirt_front":      {"z_base": 0.44, "z_span": 0.14, "puff": 0.92, "smooth": 9.0,  "rim": 0.78, "mode": "sdf"},
    "sleeve_left_view": {"z_base": 0.52, "z_span": 0.14, "puff": 0.92, "smooth": 8.0,  "rim": 0.88, "mode": "sdf"},
    "sleeve_right_view":{"z_base": 0.52, "z_span": 0.14, "puff": 0.92, "smooth": 8.0,  "rim": 0.88, "mode": "sdf"},
    "torso":            {"z_base": 0.58, "z_span": 0.12, "puff": 0.90, "smooth": 8.0,  "rim": 0.55, "mode": "torso"},
    "sash_tassel":      {"z_base": 0.68, "z_span": 0.09, "puff": 0.95, "smooth": 5.0,  "rim": 0.70, "mode": "sdf_gold"},
    "head_open":        {"z_base": 0.72, "z_span": 0.12, "puff": 1.00, "smooth": 8.0,  "rim": 0.72, "mode": "head"},
    "weapon":           {"z_base": 0.82, "z_span": 0.10, "puff": 1.15, "smooth": 4.0,  "rim": 1.00, "mode": "weapon"},
    "hands_overlay":    {"z_base": 0.85, "z_span": 0.06, "puff": 0.90, "smooth": 5.0,  "rim": 0.60, "mode": "sdf"},
    "front_hair":       {"z_base": 0.89, "z_span": 0.11, "puff": 0.92, "smooth": 6.0,  "rim": 0.95, "mode": "front_hair"},
}

Z_ORDER = [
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
    "head_open",
    "front_hair",
]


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


def detect_gold_or_metal(rgba: np.ndarray, mode: str) -> np.ndarray:
    r = rgba[:, :, 0].astype(np.float32)
    g = rgba[:, :, 1].astype(np.float32)
    b = rgba[:, :, 2].astype(np.float32)
    a = rgba[:, :, 3] > 20
    is_gold = a & (r > 135) & (g > 105) & (r > g + 8) & (g > b + 16) & ((r - b) > 32)
    spec = np.zeros(a.shape, dtype=np.float32)

    if mode == "weapon":
        yy, _ = np.mgrid[0:H, 0:W]
        is_blade = a & (yy < 325)
        spec[is_blade] = 0.95
        spec[is_gold] = 0.85
        is_shaft = a & (~is_blade) & (~is_gold) & (yy < 990)
        spec[is_shaft] = 0.28
    elif mode == "torso":
        yy, _ = np.mgrid[0:H, 0:W]
        spec[is_gold & (yy > 545)] = 0.78
    elif mode in ("sash_tassel", "front_hair"):
        spec[is_gold] = 0.78
    elif mode == "back_hair":
        spec[a] = 0.10

    spec = ndimage.gaussian_filter(spec, sigma=1.5) * a.astype(np.float32)
    return np.clip(spec, 0.0, 1.0)


def fallback_normal_and_height(mask: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mode = spec["mode"]
    if mode == "head":
        cx, cy, rx, ry = 522.0, 380.0, 92.0, 104.0
        nx = (xx - cx) / rx + 0.22
        ny = -(yy - cy) / ry - 0.04
        r2 = np.clip(nx * nx + ny * ny, 0.0, 0.88)
        nz = np.sqrt(1.0 - r2)
        nx, ny, nz = normalize_normals(nx * 0.85, ny * 0.78, nz)
        return nx, ny, nz, np.clip(nz, 0.0, 1.0) * mask.astype(np.float32)
    elif mode == "torso":
        cx, rx = 488.0, 95.0
        cyl_nx = np.clip((xx - cx) / rx + 0.18, -0.88, 0.88)
        cyl_ny = np.clip(-(yy - 540.0) / 260.0, -0.35, 0.35)
        cyl_nz = np.sqrt(np.clip(1.0 - cyl_nx ** 2 * 0.75 - cyl_ny ** 2 * 0.4, 0.25, 1.0))
        nx, ny, nz = normalize_normals(cyl_nx * 0.8, cyl_ny * 0.5, cyl_nz)
        return nx, ny, nz, np.clip(cyl_nz, 0.0, 1.0) * mask.astype(np.float32)
    else:
        h_sdf = sdf_volume_height(mask, spec["smooth"])
        nx, ny, nz = height_to_normal(h_sdf, spec["puff"])
        return nx, ny, nz, h_sdf


def main() -> None:
    NORM_DIR.mkdir(parents=True, exist_ok=True)

    # Load Nano Banana 3 sculpted 3D normal & depth maps
    nb3_n_img = Image.open(NB3_NORMAL_PATH).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    nb3_n_rgb = np.array(nb3_n_img, dtype=np.float32) / 255.0
    nb3_nx = nb3_n_rgb[:, :, 0] * 2.0 - 1.0
    nb3_ny = nb3_n_rgb[:, :, 1] * 2.0 - 1.0
    nb3_nz = np.clip(nb3_n_rgb[:, :, 2] * 2.0 - 1.0, 0.08, 1.0)
    nb3_nx, nb3_ny, nb3_nz = normalize_normals(nb3_nx, nb3_ny, nb3_nz)

    nb3_d_img = Image.open(NB3_DEPTH_PATH).convert("L").resize((W, H), Image.Resampling.LANCZOS)
    nb3_d = np.array(nb3_d_img, dtype=np.float32) / 255.0

    # Load all part images first so we can compute exact front-to-back visibility masks
    part_rgbas: dict[str, np.ndarray] = {}
    for name in Z_ORDER:
        part_rgbas[name] = np.array(Image.open(PARTS_DIR / f"{name}.png").convert("RGBA"), dtype=np.uint8)

    # Track pixels already covered by any CLOSER layer (iterating front -> back)
    occluded_by_front = np.zeros((H, W), dtype=bool)
    visibility_masks: dict[str, np.ndarray] = {}
    for name in reversed(Z_ORDER):
        alpha_mask = part_rgbas[name][:, :, 3] > 20
        # Visible pixels = in this part AND not covered by a closer layer (erode 2px away from occluder seam)
        occ_dilated = ndimage.binary_dilation(occluded_by_front, iterations=2)
        vis = alpha_mask & (~occ_dilated)
        visibility_masks[name] = vis
        occluded_by_front |= (part_rgbas[name][:, :, 3] > 90)

    comp_col = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    comp_n = Image.new("RGBA", (W, H), (128, 128, 255, 0))
    comp_dm = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    for name in Z_ORDER:
        rgba = part_rgbas[name]
        alpha = rgba[:, :, 3]
        mask = alpha > 16
        spec = PART_SPECS[name]

        fb_nx, fb_ny, fb_nz, fb_h = fallback_normal_and_height(mask, spec)

        # Smooth blend weight: 1.0 on visible pixels, smoothly transitioning to 0.0 inside occluded regions
        vis_float = ndimage.gaussian_filter(visibility_masks[name].astype(np.float32), sigma=3.5)
        # Also ensure NB3 background (#8080FF / black depth) doesn't bleed in if silhouette differs by 1-2px
        nb3_valid = (nb3_d > 0.04).astype(np.float32)
        nb3_valid = ndimage.gaussian_filter(nb3_valid, sigma=1.5)
        w_nb3 = np.clip(vis_float * nb3_valid, 0.0, 1.0)

        if spec["mode"] == "head":
            # Blend 60% NB3 smooth anime doll face + 40% analytical egg sphere for ultra-clean face
            w_nb3 = w_nb3 * 0.62

        nx = w_nb3 * nb3_nx + (1.0 - w_nb3) * fb_nx
        ny = w_nb3 * nb3_ny + (1.0 - w_nb3) * fb_ny
        nz = w_nb3 * nb3_nz + (1.0 - w_nb3) * fb_nz
        nx, ny, nz = normalize_normals(nx, ny, nz)

        # Encode Normal RGBA
        n_r = np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_g = np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_b = np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_r[~mask] = 128
        n_g[~mask] = 128
        n_b[~mask] = 255
        n_img = Image.fromarray(np.dstack([n_r, n_g, n_b, alpha]), "RGBA")

        # Local depth variation from NB3 normalized within this part's visible pixels
        vis_m = visibility_masks[name] & (nb3_d > 0.05)
        if vis_m.sum() > 50:
            p_lo, p_hi = np.percentile(nb3_d[vis_m], [5, 95])
            local_nb3_h = np.clip((nb3_d - p_lo) / max(p_hi - p_lo, 0.05), 0.0, 1.0)
        else:
            local_nb3_h = fb_h

        fused_h = w_nb3 * local_nb3_h + (1.0 - w_nb3) * fb_h
        depth = np.clip(spec["z_base"] + fused_h * spec["z_span"], 0.0, 1.0)
        metal = detect_gold_or_metal(rgba, spec["mode"])
        rim_w = np.full((H, W), spec["rim"], dtype=np.float32) * mask.astype(np.float32)

        dm_r = np.clip(np.round(depth * 255.0), 0, 255).astype(np.uint8)
        dm_g = np.clip(np.round(metal * 255.0), 0, 255).astype(np.uint8)
        dm_b = np.clip(np.round(rim_w * 255.0), 0, 255).astype(np.uint8)
        dm_img = Image.fromarray(np.dstack([dm_r, dm_g, dm_b, alpha]), "RGBA")

        n_img.save(NORM_DIR / f"{name}_n.png")
        dm_img.save(NORM_DIR / f"{name}_dm.png")

        comp_col = Image.alpha_composite(comp_col, Image.fromarray(rgba, "RGBA"))
        comp_n = Image.alpha_composite(comp_n, n_img)
        comp_dm = Image.alpha_composite(comp_dm, dm_img)
        print(f"Fused NB3 3D normal+depth for {name:18s} (vis_px={int(vis_m.sum())})")

    # Save 3-panel comparison preview (Fused Normal | Mid-Grey Studio Clay | Gouache Relit)
    col_arr = np.array(comp_col, dtype=np.float32) / 255.0
    n_arr = (np.array(comp_n, dtype=np.float32)[:, :, :3] / 255.0) * 2.0 - 1.0
    n_arr /= np.sqrt(np.sum(n_arr ** 2, axis=2, keepdims=True)) + 1e-6
    dm_arr = np.array(comp_dm, dtype=np.float32) / 255.0
    alpha_f = col_arr[:, :, 3:4]

    l_dir = np.array([0.65, 0.42, 0.62], dtype=np.float32)
    l_dir /= np.linalg.norm(l_dir)
    ndotl = np.sum(n_arr * l_dir[None, None, :], axis=2, keepdims=True)
    clay_val = 0.16 + 0.68 * np.clip(ndotl, 0.0, 1.0) ** 0.95 + 0.08 * np.clip(-ndotl, 0.0, 1.0)
    clay_rgb = np.repeat(clay_val, 3, axis=2)

    pw, ph = 360, 540
    sheet = Image.new("RGBA", (pw * 2, ph), (22, 26, 35, 255))

    def to_panel(rgb_01: np.ndarray, a_01: np.ndarray) -> Image.Image:
        bg = np.array([22 / 255.0, 26 / 255.0, 35 / 255.0], dtype=np.float32)[None, None, :]
        comp = np.clip(rgb_01 * a_01 + bg * (1.0 - a_01), 0.0, 1.0)
        return Image.fromarray((comp * 255).astype(np.uint8), "RGB").convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS)

    sheet.paste(to_panel(np.array(comp_n, dtype=np.float32)[:, :, :3] / 255.0, alpha_f), (0, 0))
    sheet.paste(to_panel(clay_rgb, alpha_f), (pw, 0))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), "NB3 Fused Live2D Normal", fill=(238, 232, 218, 255))
    draw.text((pw + 12, 10), "NB3 Studio Clay (Compare vs MoGe!)", fill=(238, 232, 218, 255))
    sheet.save(ROOT / "nb3_relight_check.png")
    sheet.save(ARTIFACT_DIR / "nb3_relight_check.png")
    print("Saved nb3_relight_check.png")


if __name__ == "__main__":
    main()
