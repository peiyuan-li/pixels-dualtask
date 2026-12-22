# Allen Mouse Brain Connectivity Atlas 投射矩阵完整溯源归档（Fig. 4c & Fig. S4a）

> **归档时间 (PT)**：`2026-12-19 01:38:09 PST (America/Los_Angeles)`  
> **版本决策**：**保留已冻结的 `AUD` 版（`2,139` B，SHA-256 `e1fcc25e...`）** 用于 [Figure4_Main.png](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/figures/Figure4_Main.png) Panel c 与 [FigureS4_Supp.png](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/figures/FigureS4_Supp.png) Panel a；不改动任何已冻结终图、缓存或 `Source_Data_*.xlsx`。  
> **可复现脚本与机读归档目录**：[verify_allen_provenance_20261219.py](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/verify_allen_provenance_20261219.py) ｜ [allen_provenance_manifest_20261219_PT.json](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_provenance_manifest_20261219_PT.json) ｜ [allen_11_sources_summary.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_11_sources_summary.csv) ｜ [allen_11_sources_experiment_ids.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_11_sources_experiment_ids.csv) ｜ [allen_21_targets.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_21_targets.csv) ｜ [allen_10x21_AUD_frozen_verified.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv) ｜ [allen_11x21_live_api_recomputed.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_11x21_live_api_recomputed.csv)

---

## 1. 上游代码仓库与精确 Git SHA

来源仓库：[`https://gitee.com/XiaoxingZhang/pixels`](https://gitee.com/XiaoxingZhang/pixels)（*Hierarchical Replay of Multi-regional Sequential Spiking Associated with Working Memory* 配套代码）。  
**本地离线代码备份**：[allen_provenance_gitee_pixels_20261219/](file:///F:/Dual%20task/allen_provenance_gitee_pixels_20261219/)（全部 6 个脚本已逐一通过 Git Blob SHA-1 校验，附 [README_SOURCE_MANIFEST_2026-12-19_PT.md](file:///F:/Dual%20task/allen_provenance_gitee_pixels_20261219/README_SOURCE_MANIFEST_2026-12-19_PT.md)）。

| 文件路径 | Blob SHA | 字节 | 作用 |
| :--- | :--- | ---: | :--- |
| `allensdk/get_allen_sets.py` | `d206b90d9844acbe17ad1305391ccfe6985eafdb` | `1,860` | 定义 `get_conn_inj()`（set `114512891`）与 `get_conn_target()`（set `184527634`） |
| `allensdk/proj_mat.py` | `3c323969bf33473caedab1a55f5b55f8ae5201e3` | `1,992` | 生成 `proj_mat.hdf5`（`cre=False`, `hemisphere_ids=[3]`, `projection_density`, `nanmedian`） |
| `allensdk/proj_mat_hier.py` | `131b0229c54b4f7b32971d98aeb2a60fabbdde6f` | `2,642` | 定义 `get_all_children(..., lvl=7)` 与 `flatten()` |
| `align/reg_ccfid_mapping.m` | `c7fa01ab98f98a03993cd0d50b879792afbf512f` | `1,047` | 读取 `structure_tree_safe_2017.csv` 构建 `reg_ccfid_map.mat` |
| `jpsth/+wave/connectivity_proportion_GLM.m` | `0d6464f9298218d8adde0c4fd1a92570e1676262` | `20,220` | 读取 `proj_mat.hdf5`，使用同名变量 `intersect_regs`、`xlbl` 绘制条形图与散点图（对应 [corr_bar_allen.pdf](file:///F:/Dual%20task/corr_bar_allen.pdf)） |
| `jpsth/+hier/dur_sens_ordinal_hierachy.m` | `35c387975a32062e9d1093c19e0c920e25d35adb` | `11,967` | 上游层级相关脚本（调用 `proj_mat.hdf5`） |

关键提交记录：
- `2c62d87d` (`2022-02-18`): `cross region proportion-connectivity correlation`（新增 `allensdk/proj_mat.py`）
- `43d8feea` (`2022-03-02`): `further stresses duration and ordinal coding`（新增 `allensdk/get_allen_sets.py` 与 `connectivity_proportion_GLM.m`）
- `0d203d6b` (`2022-11-15`): `better handling preferred trials for selective neurons`（修正 `hemisphere_ids=[3]` 的误导注释 `# right hemisphere, ipsilateral` → `# both hemisphere`）

---

## 2. 核验确认的 Allen 提取与指标定义

| 参数 | 核验值 / 规则 |
| :--- | :--- |
| 数据集 | Allen Mouse Brain Connectivity Atlas（`product_id = 5`） |
| 参考本体与结构树 | `ontology_id = 1`；`structure_tree_safe_2017.csv`（CCFv3 2017，源自 `align/reg_ccfid_mapping.m`） |
| 宏观根脑区 | `CH`（Cerebrum, `567`）+ `BS`（Brain stem, `343`） |
| 层级截断（无手工合区） | `len(structure_id_path) == 7`（`depth == 6`）；全部 `21` 个靶区与 `11` 个源区均恰好为 `depth == 6` |
| 注射源集合 | Structure Set **`114512891`**（*Mouse Connectivity - Projection Primary Injection Structures*） |
| 投射目标集合 | Structure Set **`184527634`**（*Mouse Connectivity - Target Search*） |
| 实验筛选 | `cre = False`（无转基因系，全部为野生型雄性 `C57BL/6J`），`failed = false`，`primary_structure_only = true` |
| 半球范围 | **`hemisphere_ids = [3]`（双侧 / bilateral）**；切勿沿用早期注释写成 ipsilateral |
| 注射位点排除 | **`is_injection = false`**（AllenSDK `get_projection_matrix` 默认规则，即使自靶 `AON→AON`、`PIR→PIR`、`TT→TT`、`RSP→RSP`、`VIS→VIS`、`AUD→AUD` 亦排除注射部位体素） |
| 投射指标 | `parameter = 'projection_density'` |
| 跨实验聚合 | **`np.nanmedian(..., axis=0)`**（中位数，非均值） |

---

## 3. 版本差异登记（**`AUD` 冻结版 vs 盘上 `VENT` 变体**）

| 属性 | **已冻结 `AUD` 版（正式采用）** | 当前 `F:\Dual task\allen_index_zxx.mat`（`VENT` 变体） |
| :--- | :--- | :--- |
| 字节数 / SHA-256 | `2,139` B / `e1fcc25eab4013031ae8da6725c5e04b45fa981181312de46348ab2904138663` | `2,144` B / `41f7251e4f7a9d76ae038984d6ebcdc446b962efc5c88e49a8fbec820c5816e6` |
| 文件修改时间 (PT) | `2026-12-17 17:01:59 PST`（记录于 [snapshot.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/audit/FigS4_review_20261218_v1/snapshot.csv)） | `2026-12-19 00:56:45 PST`（MAT 头仍为 `2022-05-20 22:50:44`） |
| `xlbl` 行顺序 | `AON, PIR, PAA, TT, AAA, AUD, NOT, LAT, RSP, VIS`（`AON` 在 index `0`） | `PIR, AON, PAA, TT, AAA, RSP, NOT, VENT, VIS, LAT`（`AON` 在 index `1`） |
| `intersect_regs` (21 靶区) | 字母序 `ACA … VIS` | **完全一致** |
| 共有 9 源最大差 | 7 源 `0.000e+00`；`LAT` `5.031e-17`（9 格）、`RSP` `9.714e-17`（9 格） | 同左（均源于第 16–17 位浮点末位差别，对秩与相关零影响） |
| 相对实时 Allen API 最大绝对差 | **`1.121e-16`**（`10×21 = 210` 格） | **`9.400e-17`**（`10×21 = 210` 格） |
| 唯一权威数值留存 | [allen_10x21_AUD_frozen_verified.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv)、[regions21.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/audit/FigS4_review_20261218_v1/regions21.csv)、[atlas_inputs.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/audit/Fig4_revision_20261218_v3/atlas_inputs.csv) | 仅作只读核验记录，**严禁覆盖已冻结 Fig. S4a** |

> **关键警示**：`F:\Dual task\allen_index_zxx.mat` 目前在磁盘上存放的是 `VENT` 变体，而非已冻结的 `AUD` 版。今后任何复现脚本若需重建已冻结的 `Fig. 4c` / `Fig. S4a`（[Figure4_Main.png](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/figures/Figure4_Main.png) Panel c、[FigureS4_Supp.png](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/figures/FigureS4_Supp.png) Panel a），请直接读取 [allen_10x21_AUD_frozen_verified.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv)（或 [atlas_inputs.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/audit/Fig4_revision_20261218_v3/atlas_inputs.csv)），切勿盲跑当前盘上的 `allen_index_zxx.mat` 覆盖冻结成果。

---

## 4. 全部 11 个源区核验清单（`91` 个野生型实验；`AUD` 版 `82` 个）

| 源区 (`Allen id`) | 全称 | 版本归属 | WT `n` | 实验 ID (`C57BL/6J`, `M`, `product=5`) | 相对 `AUD` 冻结版最大差 | 相对盘上 `VENT` 版最大差 |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `AON` (`159`) | Anterior olfactory nucleus | 两版共有 | 3 | `121509711, 114755099, 113443572` | `6.982e-17` | `6.982e-17` |
| `PIR` (`961`) | Piriform area | 两版共有 | 7 | `158374671, 146857301, 127907465, 131068390, 146984209, 112307046, 157654069` | `9.021e-17` | `9.021e-17` |
| `PAA` (`788`) | Piriform-amygdalar area | 两版共有 | 1 | `122641078` | `9.400e-17` | `9.400e-17` |
| `TT` (`589`) | Taenia tecta | 两版共有 | 1 | `133286030` | `9.021e-17` | `9.021e-17` |
| `AAA` (`23`) | Anterior amygdalar area | 两版共有 | 1 | `175372863` | `8.901e-17` | `8.901e-17` |
| **`AUD` (`247`)** | Auditory areas | **仅冻结版** | 9 | `115958825, 158314278, 146858006, 112881858, 120491896, 100149109, 139519496, 116903230, 180073473` | `7.299e-17` | — |
| `NOT` (`628`) | Nucleus of the optic tract | 两版共有 | 1 | `158915602` | `5.985e-17` | `5.985e-17` |
| `LAT` (`138`) | Lateral group of the dorsal thalamus | 两版共有 | 6 | `146658879, 174781014, 100147785, 272873704, 266585624, 180708524` | `1.120e-16` | `6.603e-17` |
| `RSP` (`254`) | Retrosplenial area | 两版共有 | 6 | `100140949, 100148142, 112229103, 112424813, 112595376, 272916915` | `1.121e-16` | `8.294e-17` |
| `VIS` (`669`) | Visual areas | 两版共有 | 47 | 见 [allen_11_sources_summary.csv](file:///D:/Data/结题项目/DualTask_Final_Analysis_20261217/methods/allen_provenance_20261219/allen_11_sources_summary.csv)（`extra_vis_primary_by_max_summary_vol = []`，经 `558` 条 `proj_vol > 0.02` 候选核验无截断遗漏） | `9.096e-17` | `9.096e-17` |
| `VENT` (`637`) | Ventral group of the dorsal thalamus | 仅盘上变体 | 9 | `157063074, 174736554, 113884251, 127797441, 100141223, 158375425, 273025872, 180628971, 180707817` | — | `9.400e-17` |

- **单实验源区透明披露**：`PAA`、`TT`、`AAA`、`NOT` 在 Allen 野生型数据集中各仅 `n = 1` 个注射实验（`AON` 亦仅 `n = 3` 个）。
- **尚余 `2` 项轻度未记录细节**（投稿透明披露即可）：① 原始本地 `mouse_connectivity_manifest.json` 的下载日期与 `allensdk` 包版本号未硬编码在 Gitee 脚本中（已于 `2026-12-19 01:38:09 PST` 对实时 Allen API 逐格复现一致）；② 从 `proj_mat.hdf5` 抽取 `10 × 21` 子矩阵另存为 `allen_index_zxx.mat` 的最终封装脚本不在公开仓库 `XiaoxingZhang/pixels` 中（冻结版采用 `AUD` 与历史图 [corr_bar_allen.pdf](file:///F:/Dual%20task/corr_bar_allen.pdf) 一致）。
- **冻结附图文档说明**：`FigureS4_Legend_20261218.md` 与 `Supplementary_Information_20261218.md` 中“the source file does not specify…”描述的是 `.mat` 文件本身且当前随 Fig. S4 v3 审计冻结保留未改；待 Workstream B 装配全文手稿时一并引用本溯源档案并更新措辞。
