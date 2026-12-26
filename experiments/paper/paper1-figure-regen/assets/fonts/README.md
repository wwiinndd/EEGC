# 字体目录

项目图表统一要求 **Times 系**字体。优先级（`tools/plot_style.py` 的 `FONT_CHAIN`）：

1. `Times New Roman`（若存在，自动使用）
2. `Nimbus Roman`（URW 的 Times 克隆，本机已安装）
3. `Liberation Serif`（与 Times New Roman 度量兼容）
4. `DejaVu Serif`（兜底）

**当前状态（2026-11-15）**：本目录已包含用户提供的 Times New Roman 字体
`times/Times_New_Roman.ttf`（family name = `Times New Roman`），`resolve_times_font()` 会递归注册并优先使用；
构建日志/图表元数据里应显示 `Times New Roman`。

**替换/补充字体**：把 `TimesNewRoman*.ttf`（Regular/Bold/Italic/BoldItalic）放到本目录任意子目录，
构建时自动 `addfont`，无需改代码。字体授权由提供者负责，仓库不额外分发其他来源的商用字体。
