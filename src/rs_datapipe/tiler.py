"""遥感影像滑窗切片、有效像素计算与废片过滤模块。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import rasterio
from rasterio.windows import Window
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform

from rs_datapipe.processor import compute_valid_ratio

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TileRecord:
    """单张合格切片的空间元数据记录。"""

    tile_id: str
    scene_id: str
    tile_path: Path
    crs: str
    minx: float
    miny: float
    maxx: float
    maxy: float
    width: int
    height: int
    valid_ratio: float


@dataclass(frozen=True)
class TilingResult:
    """单景影像的滑窗切片与废片过滤汇总结果。"""

    scene_id: str
    tiles: list[TileRecord]
    total_windows: int
    kept_count: int
    filtered_count: int


def tile_scene(
    processed_path: Path,
    scene_id: str,
    tiles_dir: Path,
    tile_size: int = 512,
    stride: int = 512,
    min_valid_ratio: float = 0.85,
    nodata: float | int | None = None,
) -> TilingResult:
    """对预处理后的单景影像执行固定尺寸滑窗切片，并自动过滤低有效像素废片。

    说明：
    - 边缘不足 tile_size 的窗口采用 boundless=True 以 NoData 填充至标准 tile_size x tile_size，
      保证所有落盘切片尺寸统一且地理仿射变换（Transform）完全准确；
    - 切片命名规范为 `{scene_id}_r{row}_c{col}.tif`，其中 row/col 为从 0 开始的网格行列号；
    - 有效像素占比低于 min_valid_ratio 的窗口判定为废片，不写入磁盘，仅计入 filtered_count。

    Args:
        processed_path: 重投影与裁剪后的 GeoTIFF 路径。
        scene_id: 所属场景 ID。
        tiles_dir: 切片输出目录。
        tile_size: 切片边长（像素，默认 512）。
        stride: 滑动步长（像素，默认 512）。
        min_valid_ratio: 有效像素占比阈值（默认 0.85）。
        nodata: 可选 NoData 覆盖值；为 None 时继承源影像 nodata。

    Returns:
        包含合格切片记录与过滤统计信息的 TilingResult。
    """
    if tile_size <= 0 or stride <= 0:
        raise ValueError(f"tile_size 与 stride 必须为正整数，当前: {tile_size}, {stride}")
    if not (0.0 <= min_valid_ratio <= 1.0):
        raise ValueError(f"min_valid_ratio 必须在 [0.0, 1.0] 之间，当前: {min_valid_ratio}")

    tiles_dir = Path(tiles_dir)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    kept_tiles: list[TileRecord] = []
    total_windows = 0
    filtered_count = 0

    with rasterio.open(processed_path) as src:
        effective_nodata = src.nodata if nodata is None else nodata
        fill_value = 0 if effective_nodata is None else effective_nodata
        crs_str = src.crs.to_string() if src.crs is not None else ""
        descriptions = src.descriptions

        base_profile = src.profile.copy()
        base_profile.update(
            driver="GTiff",
            height=tile_size,
            width=tile_size,
            count=src.count,
            crs=src.crs,
            nodata=effective_nodata,
            compress="deflate",
        )
        base_profile.pop("blockxsize", None)
        base_profile.pop("blockysize", None)
        base_profile.pop("tiled", None)

        for row_idx, row_off in enumerate(range(0, src.height, stride)):
            for col_idx, col_off in enumerate(range(0, src.width, stride)):
                total_windows += 1
                window = Window(
                    col_off=col_off,
                    row_off=row_off,
                    width=tile_size,
                    height=tile_size,
                )
                tile_data = src.read(
                    window=window,
                    boundless=True,
                    fill_value=fill_value,
                )
                valid_ratio = compute_valid_ratio(tile_data, nodata=effective_nodata)

                if valid_ratio < min_valid_ratio:
                    filtered_count += 1
                    continue

                tile_id = f"{scene_id}_r{row_idx}_c{col_idx}"
                tile_path = tiles_dir / f"{tile_id}.tif"
                tile_transform = window_transform(window, src.transform)
                minx, miny, maxx, maxy = window_bounds(window, src.transform)

                tile_profile = base_profile.copy()
                tile_profile.update(transform=tile_transform)

                with rasterio.open(tile_path, "w", **tile_profile) as dst:
                    dst.write(tile_data)
                    for band_idx, desc in enumerate(descriptions, start=1):
                        if desc:
                            dst.set_band_description(band_idx, desc)

                kept_tiles.append(
                    TileRecord(
                        tile_id=tile_id,
                        scene_id=scene_id,
                        tile_path=tile_path,
                        crs=crs_str,
                        minx=round(float(minx), 4),
                        miny=round(float(miny), 4),
                        maxx=round(float(maxx), 4),
                        maxy=round(float(maxy), 4),
                        width=tile_size,
                        height=tile_size,
                        valid_ratio=round(valid_ratio, 6),
                    )
                )

    logger.info(
        "切片完成: %s | 总窗口=%d, 合格落盘=%d, 废片过滤=%d (阈值=%.2f)",
        scene_id,
        total_windows,
        len(kept_tiles),
        filtered_count,
        min_valid_ratio,
    )

    return TilingResult(
        scene_id=scene_id,
        tiles=kept_tiles,
        total_windows=total_windows,
        kept_count=len(kept_tiles),
        filtered_count=filtered_count,
    )
