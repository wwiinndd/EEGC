# img/ — 插图

按论文分区建子目录，文件名用小写连字符：

```
img/03-method/overview.pdf
img/05-results/main-results-bar.png
```

- 矢量优先（PDF/EPS）；位图 ≥300 dpi，宽度按印刷尺寸给，不要靠缩放。
- 图内文字用英文、字号 ≥7pt（缩到栏宽后仍可读）。
- 每张图在 `en/main.tex` 或对应节里用 `\includegraphics{<节名>/<文件名>}`，
  路径相对 `img/`（`\graphicspath{{../img/}}` 已设）。
- 重新出图时覆盖同名文件，不要 `-v2`、`-final` 堆版本；版本用 git 管。
- 数据来源写进 `../notes/numbers.md`，图本身不带实验临时路径。

---

## 图源与同步（2026-11-19 起）

- **不要在本目录手改图**。项目根目录 [`figures/`](../../../figures/) 是唯一权威；
  `img/05-results/` 是它的**镜像**，由 `paper/paper1/scripts/sync_figures.py` 生成。
- 论文当前只用两张雷达：`fig10-single-task-radar` 与 `fig11-multitask-radar`；
  其余镜像旧图已于 2026-11-20 清理，避免与最新雷达/主表数据冲突。
- 两张雷达以 `figures/fig10_radar_single_task_raw.*` / `figures/fig11_radar_multitask_raw.*`
  （及其 JSON 的 `source_data`）为唯一权威，与 `en/tables/tab_r1–r3`、`figures/fig02_radar_values.csv` 同源。
- 每张图同时保留 `.png` 与 `.pdf`；缺矢量 PDF 的由同步脚本报错。
- 重新出图流程：先跑 `paper/paper1/scripts/fig{...}.py`（写入 `figures/`），再跑 `sync_figures.py`。
