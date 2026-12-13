"""遥感影像批量空间预处理模块：坐标系重投影（CRS 对齐）与 AOI 矢量裁剪。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.mask import mask as rasterio_mask
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject
from shapely.geometry import mapping

from rs_datapipe.validator import load_aoi_in_target_crs

logger = logging.getLogger(__name__)

_RESAMPLING_MAP: dict[str, Resampling] = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
    "cubic_spline": Resampling.cubic_spline,
    "lanczos": Resampling.lanczos,
    "average": Resampling.average,
    "mode": Resampling.mode,
}


@dataclass(frozen=True)
class ProcessedScene:
    """单景影像重投影与裁剪后的空间元数据结果。"""

    scene_id: str
    source_path: Path
    processed_path: Path
    orig_crs: str
    target_crs: str
    band_count: int
    width: int
    height: int
    valid_ratio: float
    process_seconds: float
    nodata: float | int | None
    bounds: tuple[float, float, float, float]


def compute_valid_ratio(
    data: np.ndarray,
    nodata: float | int | None = 0,
) -> float:
    """计算影像或切片的有效像素占比（非 NoData 且非全零像素比例）。

    Args:
        data: 影像数组，形状为 (bands, height, width) 或 (height, width)。
        nodata: 影像的 NoData 填充值。

    Returns:
        位于 [0.0, 1.0] 区间的有效像素比例。
    """
    if data.size == 0:
        return 0.0

    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    if arr.ndim != 3:
        raise ValueError(f"期望 2D 或 3D 影像数组，实际维度: {arr.ndim}")

    # 1. 排除所有波段全零的像元
    valid_mask = np.any(arr != 0, axis=0)

    # 2. 对浮点数组额外排除包含 NaN 的像元
    if np.issubdtype(arr.dtype, np.floating):
        valid_mask &= ~np.any(np.isnan(arr), axis=0)

    # 3. 排除显式 NoData 像元（当 nodata=0 时已在全零规则中覆盖）
    if nodata is not None:
        is_nan_nodata = isinstance(nodata, float) and np.isnan(nodata)
        if not is_nan_nodata and nodata != 0:
            valid_mask &= ~np.any(arr == nodata, axis=0)

    total_pixels = valid_mask.size
    if total_pixels == 0:
        return 0.0
    return float(np.count_nonzero(valid_mask) / total_pixels)


def _unify_nodata(
    data: np.ndarray,
    src_nodata: float | int | None,
    dst_nodata: float | int | None,
) -> np.ndarray:
    """将源影像中的旧 NoData 数值统一映射为目标 NoData 数值。"""
    if src_nodata is None or dst_nodata is None:
        return data
    if isinstance(src_nodata, float) and np.isnan(src_nodata):
        if np.issubdtype(data.dtype, np.floating):
            unified = data.copy()
            unified[np.isnan(unified)] = dst_nodata
            return unified
        return data
    if src_nodata != dst_nodata:
        unified = data.copy()
        unified[unified == src_nodata] = dst_nodata
        return unified
    return data


def _reproject_to_memory(
    src: rasterio.DatasetReader,
    dst_crs: CRS,
    dst_nodata: float | int | None,
    resampling: Resampling,
) -> MemoryFile:
    """在内存中将源影像重投影至目标坐标系，避免产生中间磁盘临时文件。"""
    transform, width, height = calculate_default_transform(
        src.crs,
        dst_crs,
        src.width,
        src.height,
        *src.bounds,
    )
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        crs=dst_crs,
        transform=transform,
        width=width,
        height=height,
        nodata=dst_nodata,
    )
    # 去除可能与内存写入冲突的压缩/分块旧配置
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.pop("tiled", None)
    profile.pop("compress", None)

    memfile = MemoryFile()
    with memfile.open(**profile) as dst:
        for band_idx in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, band_idx),
                destination=rasterio.band(dst, band_idx),
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=dst_crs,
                dst_nodata=dst_nodata,
                resampling=resampling,
            )
    return memfile


def process_scene(
    file_path: Path,
    scene_id: str,
    aoi_gdf: gpd.GeoDataFrame,
    output_dir: Path,
    target_crs: str,
    nodata: float | int | None = 0,
    resampling: str = "bilinear",
) -> ProcessedScene:
    """对单景已校验影像执行重投影（如需要）与 AOI 矢量裁剪。

    Args:
        file_path: 原始影像文件路径。
        scene_id: 唯一场景标识符。
        aoi_gdf: 已经转换至 target_crs 的 AOI 矢量 GeoDataFrame。
        output_dir: 裁剪后影像输出目录。
        target_crs: 目标坐标系字符串（如 "EPSG:32650"）。
        nodata: 统一的 NoData 填充值。
        resampling: 重投影重采样算法名称（默认 "bilinear"）。

    Returns:
        包含输出路径、尺寸、有效像素占比与耗时的 ProcessedScene 实例。
    """
    start_time = time.perf_counter()
    dst_crs = CRS.from_user_input(target_crs)
    resampling_enum = _RESAMPLING_MAP.get(resampling.lower())
    if resampling_enum is None:
        raise ValueError(f"不支持的重采样方法: {resampling}")

    if aoi_gdf.crs is None or CRS.from_user_input(aoi_gdf.crs) != dst_crs:
        aoi_projected = aoi_gdf.to_crs(dst_crs)
    else:
        aoi_projected = aoi_gdf

    geometries = [
        mapping(geom)
        for geom in aoi_projected.geometry
        if geom is not None and not geom.is_empty
    ]
    if not geometries:
        raise ValueError("AOI 中无有效几何多边形，无法执行裁剪")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{scene_id}_processed.tif"

    with rasterio.open(file_path) as src:
        orig_crs_str = src.crs.to_string() if src.crs is not None else ""
        descriptions = src.descriptions

        if src.crs == dst_crs:
            out_image, out_transform = rasterio_mask(
                src,
                geometries,
                crop=True,
                nodata=nodata,
                filled=True,
            )
            out_image = _unify_nodata(out_image, src.nodata, nodata)
            out_profile = src.profile.copy()
        else:
            logger.info(
                "影像 %s 坐标系 %s -> %s，执行重投影...",
                scene_id,
                orig_crs_str,
                target_crs,
            )
            memfile = _reproject_to_memory(
                src=src,
                dst_crs=dst_crs,
                dst_nodata=nodata,
                resampling=resampling_enum,
            )
            try:
                with memfile.open() as reproj_src:
                    out_image, out_transform = rasterio_mask(
                        reproj_src,
                        geometries,
                        crop=True,
                        nodata=nodata,
                        filled=True,
                    )
                    out_profile = reproj_src.profile.copy()
            finally:
                memfile.close()

    band_count, height, width = out_image.shape
    out_profile.update(
        driver="GTiff",
        height=height,
        width=width,
        count=band_count,
        crs=dst_crs,
        transform=out_transform,
        nodata=nodata,
        compress="deflate",
    )
    out_profile.pop("blockxsize", None)
    out_profile.pop("blockysize", None)
    out_profile.pop("tiled", None)

    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(out_image)
        for idx, desc in enumerate(descriptions, start=1):
            if desc:
                dst.set_band_description(idx, desc)

    valid_ratio = compute_valid_ratio(out_image, nodata=nodata)
    bounds = tuple(float(v) for v in array_bounds(height, width, out_transform))
    elapsed = round(time.perf_counter() - start_time, 4)

    logger.info(
        "预处理完成: %s -> %dx%d (CRS=%s, valid_ratio=%.4f, 耗时=%.3fs)",
        scene_id,
        width,
        height,
        target_crs,
        valid_ratio,
        elapsed,
    )

    return ProcessedScene(
        scene_id=scene_id,
        source_path=Path(file_path),
        processed_path=output_path,
        orig_crs=orig_crs_str,
        target_crs=dst_crs.to_string(),
        band_count=band_count,
        width=width,
        height=height,
        valid_ratio=round(valid_ratio, 6),
        process_seconds=elapsed,
        nodata=nodata,
        bounds=bounds,
    )


def prepare_aoi(aoi_path: Path, target_crs: str) -> gpd.GeoDataFrame:
    """加载并投影 AOI 矢量文件，供批处理阶段复用。"""
    return load_aoi_in_target_crs(aoi_path=aoi_path, target_crs=target_crs)
