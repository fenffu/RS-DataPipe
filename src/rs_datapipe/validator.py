"""原始遥感影像质量校验与异常隔离模块。

对每一景待处理影像依次执行四项校验：
1. 文件可读性（打开 GeoTIFF 并探测首个像元窗口，捕获字节损坏或截断）；
2. 空间参考完整性（CRS 不为空）；
3. 波段数一致性（与配置中的 expected_bands 匹配）；
4. 空间覆盖相交性（影像外包框重投影至 target_crs 后与 AOI 矢量存在相交）。
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from rs_datapipe.scanner import derive_scene_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationResult:
    """单景遥感影像校验结果。"""

    scene_id: str
    file_path: Path
    is_valid: bool
    orig_crs: str | None = None
    band_count: int | None = None
    width: int | None = None
    height: int | None = None
    error_type: str | None = None
    error_msg: str | None = None


def load_aoi_in_target_crs(aoi_path: Path, target_crs: str) -> gpd.GeoDataFrame:
    """读取 AOI 矢量文件并自动重投影至目标坐标系。

    Args:
        aoi_path: AOI 矢量路径（支持 GeoJSON / Shapefile 等 GeoPandas 可读格式）。
        target_crs: 目标坐标系字符串（如 "EPSG:32650"）。

    Returns:
        已转换至 target_crs 的 GeoDataFrame。

    Raises:
        FileNotFoundError: AOI 文件不存在。
        ValueError: AOI 为空或缺失原始 CRS。
    """
    path = Path(aoi_path)
    if not path.is_file():
        raise FileNotFoundError(f"AOI 矢量文件不存在: {path}")

    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"AOI 矢量文件不包含任何要素: {path}")
    if gdf.crs is None:
        raise ValueError(f"AOI 矢量文件缺失空间参考（CRS 为空）: {path}")

    return gdf.to_crs(target_crs)


def validate_scene(
    file_path: Path,
    input_dir: Path,
    aoi_geometry: BaseGeometry,
    target_crs: str,
    expected_bands: int,
) -> ValidationResult:
    """对单景影像进行完整校验，任何异常均被捕获隔离而不向上抛出。

    Args:
        file_path: 待校验影像文件路径。
        input_dir: 原始影像根目录（用于推导 scene_id）。
        aoi_geometry: 已转换到 target_crs 的 AOI 合并几何体。
        target_crs: 目标坐标系（如 "EPSG:32650"）。
        expected_bands: 期望的影像波段数量。

    Returns:
        包含通过状态、基础元数据或错误诊断信息的 ValidationResult。
    """
    scene_id = derive_scene_id(file_path, input_dir)

    try:
        with rasterio.open(file_path) as src:
            width = int(src.width)
            height = int(src.height)
            band_count = int(src.count)
            orig_crs = src.crs.to_string() if src.crs is not None else None

            if width <= 0 or height <= 0 or band_count <= 0:
                return ValidationResult(
                    scene_id=scene_id,
                    file_path=file_path,
                    is_valid=False,
                    orig_crs=orig_crs,
                    band_count=band_count,
                    width=width,
                    height=height,
                    error_type="InvalidRasterDimensionsError",
                    error_msg=f"影像尺寸或波段数非法: width={width}, height={height}, bands={band_count}",
                )

            # 读取 1x1 探测窗口，确保影像数据体本身未发生截断或底层解压损坏
            src.read(1, window=Window(0, 0, 1, 1))

            # 校验 2：必须具备有效空间参考（CRS）
            if src.crs is None:
                return ValidationResult(
                    scene_id=scene_id,
                    file_path=file_path,
                    is_valid=False,
                    orig_crs=None,
                    band_count=band_count,
                    width=width,
                    height=height,
                    error_type="MissingCRSError",
                    error_msg="影像缺失有效空间参考（CRS 为空）",
                )

            # 校验 3：波段数必须与配置一致
            if band_count != expected_bands:
                return ValidationResult(
                    scene_id=scene_id,
                    file_path=file_path,
                    is_valid=False,
                    orig_crs=orig_crs,
                    band_count=band_count,
                    width=width,
                    height=height,
                    error_type="BandCountMismatchError",
                    error_msg=f"波段数不匹配: 期望 {expected_bands}，实际 {band_count}",
                )

            # 校验 4：影像外包框转换至 target_crs 后必须与 AOI 存在空间相交
            reproj_bounds = transform_bounds(
                src.crs, target_crs, *src.bounds, densify_pts=21
            )
            scene_bbox = box(*reproj_bounds)
            if not scene_bbox.intersects(aoi_geometry):
                return ValidationResult(
                    scene_id=scene_id,
                    file_path=file_path,
                    is_valid=False,
                    orig_crs=orig_crs,
                    band_count=band_count,
                    width=width,
                    height=height,
                    error_type="NoAOIIntersectionError",
                    error_msg=f"影像范围 {tuple(round(v, 2) for v in reproj_bounds)} 与研究区 AOI 不相交",
                )

            return ValidationResult(
                scene_id=scene_id,
                file_path=file_path,
                is_valid=True,
                orig_crs=orig_crs,
                band_count=band_count,
                width=width,
                height=height,
            )

    except Exception as exc:  # noqa: BLE001 — 按脏数据容错规范隔离一切底层 I/O 或投影异常
        error_type = type(exc).__name__
        error_msg = str(exc).strip() or "未知影像读取异常"
        logger.warning("影像校验失败 [%s] (%s): %s", file_path.name, error_type, error_msg)
        return ValidationResult(
            scene_id=scene_id,
            file_path=file_path,
            is_valid=False,
            error_type=error_type,
            error_msg=error_msg,
        )


def validate_batch(
    raster_files: Sequence[Path],
    input_dir: Path,
    aoi_path: Path,
    target_crs: str,
    expected_bands: int,
) -> tuple[list[ValidationResult], list[ValidationResult]]:
    """批量校验候选影像列表，分离正常影像与异常脏数据。

    Args:
        raster_files: 扫描得到的候选影像路径列表。
        input_dir: 原始影像根目录。
        aoi_path: AOI 矢量路径。
        target_crs: 目标坐标系。
        expected_bands: 期望波段数。

    Returns:
        二元组 (valid_results, failed_results)。
    """
    aoi_gdf = load_aoi_in_target_crs(aoi_path, target_crs)
    aoi_geometry = aoi_gdf.geometry.union_all()

    valid_results: list[ValidationResult] = []
    failed_results: list[ValidationResult] = []

    for file_path in raster_files:
        result = validate_scene(
            file_path=file_path,
            input_dir=input_dir,
            aoi_geometry=aoi_geometry,
            target_crs=target_crs,
            expected_bands=expected_bands,
        )
        if result.is_valid:
            valid_results.append(result)
            logger.info(
                "校验通过: %s (CRS=%s, %dx%d, bands=%d)",
                result.scene_id,
                result.orig_crs,
                result.width,
                result.height,
                result.band_count,
            )
        else:
            failed_results.append(result)
            logger.warning(
                "隔离异常影像: %s | %s: %s",
                result.scene_id,
                result.error_type,
                result.error_msg,
            )

    logger.info(
        "批量校验完成: 总计 %d 景，通过 %d 景，失败隔离 %d 景",
        len(raster_files),
        len(valid_results),
        len(failed_results),
    )
    return valid_results, failed_results


def write_failed_files_csv(
    failed_results: Sequence[ValidationResult],
    csv_path: Path,
) -> Path:
    """将校验或处理失败的影像清单写入 CSV 日志文件。

    Args:
        failed_results: 失败记录列表。
        csv_path: 输出 CSV 文件路径（如 logs/failed_files.csv）。

    Returns:
        实际写入的 CSV 文件路径。
    """
    output = Path(csv_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    recorded_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    fieldnames = ["scene_id", "file_path", "error_type", "error_msg", "recorded_at"]
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in failed_results:
            writer.writerow(
                {
                    "scene_id": item.scene_id,
                    "file_path": str(item.file_path),
                    "error_type": item.error_type or "UnknownError",
                    "error_msg": item.error_msg or "",
                    "recorded_at": recorded_at,
                }
            )

    logger.info("已写入失败文件清单 (%d 条): %s", len(failed_results), output)
    return output
