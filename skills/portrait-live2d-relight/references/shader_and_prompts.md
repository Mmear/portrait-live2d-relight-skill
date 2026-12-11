# 通用提示词模板与核心算法配方

## 一、按角色特征选配拆层清单（先看图，再勾选）

| 角色特征 | 推荐拆法 | 无需时如何处理 |
| :--- | :--- | :--- |
| 长发 / 马尾 / 披肩发 | `back_hair` + `front_hair` | 短发贴头皮且无遮脸刘海时，可省 `back_hair`，仅保留 `front_hair` 或并入头部 |
| 长裙 / 连衣裙 / 过膝大衣 | `skirt_back → legs → skirt_front` | 裤装/紧身衣/机甲腿直接用 `legs` + `torso`，不拆前后裙 |
| 宽袖 / 振袖 / 法袍 | `sleeve_left` / `sleeve_right` +（可选）`cuff_front` | 裸臂/贴身衣袖直接拆 `arm_left` / `arm_right`，无需 `cuff_front` |
| 兜帽 / 宽檐帽 / 跨前后头饰 | `hat_back` + `hat_front`（分居头前后） | 小发卡/发带直接留在 `front_hair` 即可 |
| 手持武器 / 法杖 / 乐器 / 道具 | `weapon` +（仅手指包握在杆前时）`hands_overlay` | 空手角色直接跳过，手部随 `arm_left`/`arm_right` 运动 |
| 尾巴 / 翅膀 / 飘带 / 悬浮物 | 各自独立物理摆动层，插入对应 Z-Order | 无则跳过 |
| 清晰睁眼大眼（需视线跟随） | 从 `head_open` 派生 `head_sclera` + `eye_iris` + `eye_socket_mask` | 闭眼/墨镜/头盔/极小像素眼直接用 `head_open` + `head_closed` |

---

## 二、Nano Banana 3 通用生图提示词模板

### 1. 单部件拆层 Prompt
> 底色默认 `#FF00FF`（纯品红）；若角色自身大面积含品红色，替换为 `#00FF00` 或 `#00FFFF`。

```text
Using the attached character illustration as exact pixel-aligned reference, isolate ONLY the character's <PART_NAME> on a solid pure magenta (#FF00FF) background.
- Keep the EXACT same canvas framing, scale, pose, art style, and pixel position as the reference image. Do NOT zoom, shift, rotate, or re-pose.
- Cleanly inpaint the hidden portion of <PART_NAME> where it was occluded by <OCCLUDER_PARTS>, matching the exact shading and brushstrokes of the reference.
- STRICTLY EXCLUDE: <FORBIDDEN_PARTS> (do NOT draw any adjacent layers, shadows cast onto other layers, or dark background cavities).
- Crisp opaque edges against flat uniform #FF00FF magenta background, no drop shadow, no glow, no gradients in the background.
```

### 2. 全局 3D 雕刻切线法线图 Prompt（Tangent-Space Normal Map）
```text
Generate a clean tangent-space 3D normal map (standard OpenGL RGB encoding: neutral flat facing camera = #8080FF lavender-blue, +X right = reddish/pink, +Y up = greenish, +Z toward camera = blue) matching the EXACT silhouette, pose, proportions, and framing of the attached character illustration.
- Sculpt rich, smooth, cohesive 3D volume for hair strands, clothing folds, armor/accessories, and limbs.
- If the character has a stylized anime/illustrated face, keep the face smooth and gently rounded like a 3D figurine (NO harsh realistic nose bump, NO noisy eye-socket craters, NO embossed line-art texture).
- Flat solid #8080FF neutral background outside the character silhouette. No shading, no color texture, pure tangent-space normal map only.
```

### 3. 全局灰度深度图 Prompt（Depth Map）
```text
Generate a smooth 3D depth map (grayscale height map) matching the EXACT silhouette, pose, proportions, and framing of the attached character illustration.
- Pure black (#000000) background outside the character silhouette.
- Brighter white = closer to camera (foreground hair/limbs/props brightest), darker grey = farther from camera (background hair/cloak/back limbs darkest).
- Smooth continuous 3D form gradients with clear depth separation between overlapping layers.
```

---

## 三、核心 Python 后处理配方（与具体角色无关）

### 1. 温和品红抠图（保留冷灰紫阴影）
```python
magenta_score = np.minimum(r, b) - g
dist_mag = np.sqrt((255.0 - r) ** 2 + g ** 2 + (255.0 - b) ** 2)
hard_bg = (magenta_score > 115.0) | (dist_mag < 125.0)
# 55 起算，保护浅色布料的冷紫阴影不被误抠
alpha = np.clip(1.0 - (magenta_score - 55.0) / (115.0 - 55.0), 0.0, 1.0) * 255.0
alpha[hard_bg] = 0.0
```

### 2. 逐部件抗遮挡平移对齐（45 分位数）
```python
# 仅采内部腐蚀 3px 后的像素，45 分位数误差自动忽略被其他层遮挡的 AI 补全区
diff = np.mean(np.abs(p_rgb - r_rgb), axis=1)
err = np.where(r_a > 40, diff, 180.0)
score = float(np.percentile(err, 45))
```

### 3. 无损原图锚定 + 连通域遗漏边缘补全（零拉链毛刺）
```python
# 1) 按 Z_ORDER 从前到后计算可见像素归属 owner_map
# 2) 遗漏边缘按连通域整体归属给单一图层（严禁逐像素 Voronoi 劈裂）
lbl_u, n_u = ndimage.label(uncovered)
for cid in range(1, n_u + 1):
    comp_m = lbl_u == cid
    vals, counts = np.unique(nearest_owner[comp_m], return_counts=True)
    owner_map[comp_m] = int(vals[np.argmax(counts)])

# 3) 可见区柔边锚定原图 RGB，遮挡区保留 AI 补全
w_anchor = np.clip(ndimage.gaussian_filter(vis_own.astype(np.float32), sigma=1.2) * 1.15, 0.0, 1.0) * ref_fg
arr[:, :, :3] = arr[:, :, :3] * (1.0 - w_anchor[:, :, None]) + ref_rgba[:, :, :3] * w_anchor[:, :, None]
```

### 4. 深度图最近邻边缘扩充（消灭 Contact AO 黑缝）
```python
solid = alpha > 160
if solid.any():
    _, inds = ndimage.distance_transform_edt(~solid, return_indices=True)
    depth_pad = depth[inds[0], inds[1]]
    metal_pad = metal[inds[0], inds[1]]
    rim_pad   = rim_w[inds[0], inds[1]]
```

---

## 四、WebGL 2D 打光核心着色器要点

完整可运行示例见 `examples/stella/relight_gl.js` 与 `examples/kasumi/relight_gl.js`，四大核心通道：
1. **Contact AO**：8 方向 × 2 环（`0.012` / `0.028` UV），只采纳 `s.a > 0.85` 且 `s.r > depth + 0.055` 的前景遮挡。
2. **16 步深度光线步进投影**：沿 `normalize(uLightPos.xy - vUv)` 步进 16 次，若 `sDm.a > 0.85 && sDm.r > rayZ` 则投射随距离衰减的软阴影。
3. **3D 雕刻感实色照明**：连续明暗 `formShade` 与柔和赛璐璐阶梯混合，保留 ≥50% 亮部立体起伏，衰减钳制在 `[0.65, 1.06]` 防爆白。
4. **按角色肤色可配置的 SSS 暖阴影保护**（浅肤示例；小麦色/深肤色下调 `col.r` 下限并调整 `skinShadow` 目标色，非人/机甲角色置 `0.0`）：
```glsl
// 浅肤色示例；按目标角色实际主肤色调整阈值，或对非人/机甲设为 0.0
float skinMask = smoothstep(0.72, 0.88, col.r)
               * smoothstep(0.03, 0.09, col.r - col.g)
               * smoothstep(0.06, 0.14, col.r - col.b)
               * (1.0 - metal);
vec3 skinShadow = vec3(0.84, 0.68, 0.66);
vec3 effShadowColor = mix(uShadowColor, skinShadow, skinMask * 0.85);
```
