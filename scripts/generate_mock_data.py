"""生成 RS-DataPipe 模拟遥感测试数据集。

在目标目录（默认 data/mock_raw/）生成：
- 3 景正常 4 波段（B/G/R/NIR, uint16）GeoTIFF 影像：
  1. scene_01_utm50n.tif：EPSG:32650 坐标系，覆盖完整研究区
  2. scene_02_wgs84.tif：EPSG:4326 经纬度坐标系，用于验证重投影与空间对齐
  3. batch_b/scene_03_partial_nodata.tif：EPSG:32650 坐标系且含大面积 NoData 区域，
     同时验证递归目录扫描与切片有效像素过滤逻辑
- 1 份匹配的矢量研究区文件 aoi.geojson（EPSG:4326）
- 2 个异常脏数据样本：
  1. dirty_01_corrupted.tif：字节损坏文件（触发底层读取异常）
  2. dirty_02_no_crs.tif：缺失坐标系（CRS 为空）的影像文件
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import Polygon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 默认空间参考与研究区范围（UTM Zone 50N，中央经线 117°E 附近，投影变形极小）
TARGET_CRS = "EPSG:32650"
GEOGRAPHIC_CRS = "EPSG:4326"
UTM_XMIN = 500_000.0
UTM_YMIN = 3_500_000.0
PIXEL_SIZE = 10.0  # 模拟 Sentinel-2 10m 空间分辨率
RASTER_SIZE = 1200  # 1200 x 1200 像素 = 12 km x 12 km
BAND_COUNT = 4
NODATA_VALUE = 0


def _build_synthetic_bands(
    height: int,
    width: int,
    band_count: int,
    seed: int,
) -> np.ndarray:
    """生成带空间渐变与随机纹理的合成多波段反射率影像（uint16，不含 0 值）。"""
    rng = np.random.default_rng(seed)
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    bands = np.empty((band_count, height, width), dtype=np.uint16)
    base_levels = [800, 1100, 1400, 2600]  # 模拟蓝、绿、红、近红外波段量级

    for idx in range(band_count):
        base = base_levels[idx % len(base_levels)]
        pattern = (
            base
            + 600.0 * np.sin((x_grad + 0.2 * idx) * np.pi)
            + 500.0 * np.cos((y_grad + 0.15 * idx) * np.pi)
            + rng.normal(0.0, 80.0, size=(height, width))
        )
        # 裁剪至合法 uint16 非零范围，避免与 nodata=0 混淆
        bands[idx] = np.clip(pattern, 100, 10000).astype(np.uint16)

    return bands


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    crs: str | None,
    transform: rasterio.Affine,
    nodata: int | None = NODATA_VALUE,
) -> None:
    """将多波段数组写入 GeoTIFF 文件（使用 DEFLATE 无损压缩减小体积）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = data.shape

    profile: dict[str, object] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": data.dtype,
        "transform": transform,
        "compress": "deflate",
    }
    if crs is not None:
        profile["crs"] = crs
    if nodata is not None:
        profile["nodata"] = nodata

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        band_descriptions = ("Blue", "Green", "Red", "NIR")
        for idx in range(1, count + 1):
            if idx <= len(band_descriptions):
                dst.set_band_description(idx, band_descriptions[idx - 1])


def create_aoi_geojson(output_path: Path) -> None:
    """生成位于测试影像覆盖范围内的多边形 AOI（存为标准 EPSG:4326 GeoJSON）。"""
    # 在 UTM 50N 下定义约 11 km x 11 km 的带切角多边形，使边缘切片自然出现部分无效像元
    utm_polygon = Polygon(
        [
            (UTM_XMIN + 500.0, UTM_YMIN + 500.0),
            (UTM_XMIN + 9_500.0, UTM_YMIN + 500.0),
            (UTM_XMIN + 11_500.0, UTM_YMIN + 2_500.0),
            (UTM_XMIN + 11_500.0, UTM_YMIN + 11_500.0),
            (UTM_XMIN + 500.0, UTM_YMIN + 11_500.0),
            (UTM_XMIN + 500.0, UTM_YMIN + 500.0),
        ]
    )

    gdf_utm = gpd.GeoDataFrame(
        {"aoi_id": ["AOI_MOCK_01"], "name": ["Synthetic Study Area"]},
        geometry=[utm_polygon],
        crs=TARGET_CRS,
    )
    gdf_wgs84 = gdf_utm.to_crs(GEOGRAPHIC_CRS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs84.to_file(output_path, driver="GeoJSON")
    logger.info("已生成 AOI 矢量: %s (CRS=%s)", output_path, GEOGRAPHIC_CRS)


def generate_mock_dataset(output_dir: Path) -> dict[str, list[Path]]:
    """生成完整的模拟正常样本、AOI 矢量与异常脏数据测试集。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    utm_ymax = UTM_YMIN + RASTER_SIZE * PIXEL_SIZE
    utm_transform = from_origin(UTM_XMIN, utm_ymax, PIXEL_SIZE, PIXEL_SIZE)

    # 1. 正常影像 1：原生目标坐标系 EPSG:32650
    scene_01 = output_dir / "scene_01_utm50n.tif"
    data_01 = _build_synthetic_bands(RASTER_SIZE, RASTER_SIZE, BAND_COUNT, seed=101)
    _write_geotiff(scene_01, data_01, crs=TARGET_CRS, transform=utm_transform)
    logger.info(
        "已生成正常影像 1: %s (CRS=%s, shape=%s)", scene_01, TARGET_CRS, data_01.shape
    )

    # 2. 正常影像 2：WGS84 经纬度坐标系 EPSG:4326（覆盖范围略大于 AOI，避免重投影后角点缺失）
    scene_02 = output_dir / "scene_02_wgs84.tif"
    wgs84_bounds = transform_bounds(
        TARGET_CRS,
        GEOGRAPHIC_CRS,
        UTM_XMIN - 1_000.0,
        UTM_YMIN - 1_000.0,
        UTM_XMIN + RASTER_SIZE * PIXEL_SIZE + 1_000.0,
        utm_ymax + 1_000.0,
    )
    wgs84_transform = from_bounds(*wgs84_bounds, width=RASTER_SIZE, height=RASTER_SIZE)
    data_02 = _build_synthetic_bands(RASTER_SIZE, RASTER_SIZE, BAND_COUNT, seed=202)
    _write_geotiff(scene_02, data_02, crs=GEOGRAPHIC_CRS, transform=wgs84_transform)
    logger.info(
        "已生成正常影像 2: %s (CRS=%s, shape=%s)", scene_02, GEOGRAPHIC_CRS, data_02.shape
    )

    # 3. 正常影像 3：位于子目录，且右侧约 45% 区域设为 NoData(0)，用于测试递归扫描与废片过滤
    scene_03 = output_dir / "batch_b" / "scene_03_partial_nodata.tif"
    data_03 = _build_synthetic_bands(RASTER_SIZE, RASTER_SIZE, BAND_COUNT, seed=303)
    data_03[:, :, 660:] = NODATA_VALUE
    _write_geotiff(scene_03, data_03, crs=TARGET_CRS, transform=utm_transform)
    logger.info(
        "已生成正常影像 3: %s (CRS=%s, shape=%s, 含局部 NoData 掩膜)",
        scene_03,
        TARGET_CRS,
        data_03.shape,
    )

    # 4. 匹配的 AOI 矢量文件
    aoi_path = output_dir / "aoi.geojson"
    create_aoi_geojson(aoi_path)

    # 5. 脏数据样本 1：字节损坏的 .tif
    dirty_corrupted = output_dir / "dirty_01_corrupted.tif"
    dirty_corrupted.write_bytes(b"II*\x00CORRUPTED_GEOTIFF_HEADER_MOCK_BYTES" * 16)
    logger.info("已生成脏数据 1（字节损坏）: %s", dirty_corrupted)

    # 6. 脏数据样本 2：结构有效但缺失 CRS 的 .tif
    dirty_no_crs = output_dir / "dirty_02_no_crs.tif"
    data_no_crs = _build_synthetic_bands(256, 256, BAND_COUNT, seed=404)
    _write_geotiff(
        dirty_no_crs,
        data_no_crs,
        crs=None,
        transform=from_origin(0.0, 256.0, 1.0, 1.0),
    )
    logger.info("已生成脏数据 2（缺失 CRS）: %s", dirty_no_crs)

    return {
        "normal_scenes": [scene_01, scene_02, scene_03],
        "aoi": [aoi_path],
        "dirty_scenes": [dirty_corrupted, dirty_no_crs],
    }


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    project_root = Path(__file__).resolve().parent.parent
    default_output = project_root / "data" / "mock_raw"

    parser = argparse.ArgumentParser(
        description="生成 RS-DataPipe 模拟遥感影像、AOI 矢量与脏数据测试集"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"模拟测试集输出目录（默认：{default_output}）",
    )
    return parser.parse_args()


def main() -> None:
    """脚本入口函数。"""
    args = parse_args()
    result = generate_mock_dataset(args.output_dir)

    logger.info("=== 模拟测试集生成完成 ===")
    logger.info("正常影像 (%d 景): %s", len(result["normal_scenes"]), [p.name for p in result["normal_scenes"]])
    logger.info("研究区矢量 (%d 份): %s", len(result["aoi"]), [p.name for p in result["aoi"]])
    logger.info("异常脏数据 (%d 景): %s", len(result["dirty_scenes"]), [p.name for p in result["dirty_scenes"]])


if __name__ == "__main__":
    main()
