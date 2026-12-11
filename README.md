# Portrait Live2D + WebGL 2D Relighting Skill

把单张 2D 角色立绘升级为**像素级高还原 Live2D 拆层 + 实时 3D 雕刻感 2D 动态打光（WebGL）**的完整 Agent Skill 与实战示例库。

> **在线体验（开启 GitHub Pages 后可用）**：
> - 🏠 入口页：`https://mmear.github.io/portrait-live2d-relight-skill/`
> - 🌸 Kasumi 工作室：`https://mmear.github.io/portrait-live2d-relight-skill/examples/kasumi/`
> - ✨ Stella 工作室：`https://mmear.github.io/portrait-live2d-relight-skill/examples/stella/`

---

## 效果一览

### 1. Stella（12 语义层 + 原图无损锚定 Mean Diff `1.49 / 255` + 完整眼球追踪 + 皮肤 SSS 保护）
| 原图 vs 重组对比 | NB3 融合法线 & 3D 白模 |
| :---: | :---: |
| ![Stella Composite](examples/stella/composite_check.png) | ![Stella Normal & Clay](examples/stella/nb3_relight_check.png) |

### 2. Kasumi（11 语义层 + 武器金属高光 + 呼吸/挥刀动作 + 16 步深度投影）
| 原图 vs 重组对比 | NB3 融合法线 & 3D 白模 |
| :---: | :---: |
| ![Kasumi Composite](examples/kasumi/composite_check.png) | ![Kasumi Normal & Clay](examples/kasumi/nb3_relight_check.png) |

---

## 核心技术思路（6 阶段流水线）

```mermaid
flowchart LR
  S1["1. 语义拆层规划<br/>10-13 层 & Z-Order"] --> S2["2. Nano Banana 3 生图<br/>纯品红底拆件 + 法线 + 深度"]
  S2 --> S3["3. 抠图对齐与原图锚定<br/>平移对齐 + 可见像素锚定 + 连通域补全"]
  S3 --> S4["4. 眼部与袖口精修<br/>完整虹膜提取 + 顶部延展 + 眼白补全"]
  S4 --> S5["5. 混合法线/深度融合<br/>独立对齐 NB3 + 遮挡区 SDF 回退 + 边缘扩充"]
  S5 --> S6["6. WebGL 实时打光<br/>三缓冲同步 + Contact AO + 16 步投影 + SSS"]
```

### 相比“单图深度转法线”的核心优势
1. **真分层而非单平面浮雕**：部件按真实前后层级（如 `skirt_back → legs → skirt_front`、`hood_back → back_hair → torso → head → hood_front → front_hair`）拆分，部件运动时彼此遮挡自然。
2. **混合法线策略（NB3 可见区 + SDF 遮挡区回退）**：可见区域保留 Nano Banana 3 雕刻级发丝与衣褶细节，被遮挡区域平滑回退到 SDF/解析曲面，动起来绝不带“前景幽灵压痕”。
3. **像素级还原（Original-Pixel Anchoring + 连通域归属）**：逐部件平移对齐 + 可见像素锚定回原图 + 遗漏边缘按连通域整体归属，消除 AI 色差与拉链状边缘毛刺。
4. **二次元友好 WebGL 着色**：8 方向 Contact AO + 16 步 3D 深度光线步进投影 + 深度最近邻边缘扩充（消除黑裂缝）+ 皮肤 SSS 暖阴影保护（避免白皙肤色发灰发蓝）。

---

## 仓库目录结构

```text
.
├── index.html                                    # GitHub Pages 展示入口页
├── README.md
├── skills/
│   └── portrait-live2d-relight/
│       ├── SKILL.md                              # Agent Skill 主指令（6 阶段流水线 + 验收清单）
│       └── references/
│           ├── pitfalls_and_fixes.md             # Kasumi & Stella 实战 12 个踩坑与修复实录
│           └── shader_and_prompts.md             # Nano Banana 3 提示词模板 + Python/WebGL 配方
└── examples/
    ├── kasumi/                                   # Kasumi 可直接运行的 WebGL Live2D + 打光工作室
    └── stella/                                   # Stella 可直接运行的 WebGL Live2D + 打光工作室
```

---

## 快速使用

### 1. 本地运行示例
无需任何构建工具，在仓库根目录启动静态 HTTP 服务即可：

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

然后浏览器打开：
- 入口页：`http://127.0.0.1:8765/`
- Kasumi：`http://127.0.0.1:8765/examples/kasumi/`
- Stella：`http://127.0.0.1:8765/examples/stella/`

### 2. 作为 Agent Skill 安装
将 `skills/portrait-live2d-relight/` 复制到你的全局或项目 skills 目录即可：

```bash
# Antigravity / Gemini 全局目录
cp -r skills/portrait-live2d-relight ~/.gemini/config/skills/

# 或通用 .agents 目录
cp -r skills/portrait-live2d-relight ~/.agents/skills/
```
