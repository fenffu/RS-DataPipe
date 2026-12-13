# RS-DataPipe

遥感影像（GeoTIFF）批量预处理与空间元数据入库命令行工具。

## 项目用途

对指定目录下的原始多波段遥感影像执行自动化批处理：

1. **扫描与校验**：递归扫描 `.tif` / `.tiff` 文件，检查文件可读性、CRS、波段数及是否与研究区矢量（AOI）相交；损坏或不符合条件的文件记录到 `logs/failed_files.csv` 并跳过，不中断整批任务。
2. **重投影与裁剪**：自动将影像和 AOI 统一重投影至目标坐标系（默认 `EPSG:32650`，即 WGS84 / UTM 50N），按 AOI 矢量裁剪并统一 `nodata` 值。
3. **滑窗切片与过滤**：按配置的尺寸（默认 `512×512`）和步长切片，保留每个切片的地理坐标；有效像元占比低于阈值（默认 `0.85`）的切片自动过滤不保存。
4. **元数据入库与导出**：将影像处理状态与合格切片的空间边界框写入本地 SQLite 数据库（`data/rs_datapipe.db`，支持重复运行幂等更新），产出批处理统计报告 `outputs/qc_report.json`，并支持按有效像元阈值、空间范围（BBox）或 `scene_id` 导出 `train_manifest.csv`。

---

## 使用方法

### 1. 环境准备

要求 Python 3.10+。在项目根目录创建虚拟环境并安装依赖：

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 快速运行（使用模拟测试集）

生成包含 3 景正常影像、1 份 AOI 和 2 个异常样本的测试集：

```bash
python scripts/generate_mock_data.py
```

修改 `configs/config.yaml` 中的 `paths.input_dir` 和 `paths.aoi_path` 指向 `data/mock_raw`（若之前改过路径），然后运行批处理：

```bash
python -m rs_datapipe.cli run --config configs/config.yaml
```

运行结果位置：
- 预处理后影像：`data/processed/`
- 合格切片：`data/tiles/`
- 失败文件清单：`logs/failed_files.csv`
- 运行日志：`logs/pipeline.log`
- 质检统计报告：`outputs/qc_report.json`

### 3. 使用自己的遥感影像

1. 将多波段 GeoTIFF 影像和研究区矢量文件（GeoJSON 或 Shapefile）放入数据目录（如 `data/real_raw/`）。
2. 编辑 `configs/config.yaml`，按实际数据修改路径、波段数、目标坐标系与切片参数：

```yaml
paths:
  input_dir: "data/real_raw"
  aoi_path: "data/real_raw/aoi.geojson"

validation:
  expected_bands: 4

processing:
  target_crs: "EPSG:32650"
  nodata: 0

tiling:
  tile_size: 512
  stride: 512
  min_valid_ratio: 0.85
```

3. 执行批处理命令：

```bash
python -m rs_datapipe.cli run --config configs/config.yaml
```

### 4. 按条件导出训练集清单

从数据库筛选切片并导出 CSV（包含 `tile_id, tile_path, crs, minx, miny, maxx, maxy, valid_ratio`）：

```powershell
# 按有效像素占比阈值导出
python -m rs_datapipe.cli export --config configs/config.yaml --min-valid-ratio 0.90 --output outputs/train_manifest.csv

# 叠加场景 ID 和空间边界框（minx,miny,maxx,maxy）筛选
python -m rs_datapipe.cli export --config configs/config.yaml --scene-id scene_01_utm50n --bbox 500500,3507000,505000,3511000 --output outputs/subset_manifest.csv
```

### 5. 运行测试

```bash
pytest -v
```
