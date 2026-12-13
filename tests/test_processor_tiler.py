"""processor.py 与 tiler.py 的单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rasterio

from rs_datapipe.processor import compute_valid_ratio, prepare_aoi, process_scene
from rs_datapipe.scanner import derive_scene_id
from rs_datapipe.tiler import tile_scene

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_mock_generator():
    """动态加载 scripts/generate_mock_data.py 中的模拟数据生成函数。"""
    script_path = PROJECT_ROOT / "scripts" / "generate_mock_data.py"
    spec = importlib.util.spec_from_file_location("generate_mock_data", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_mock_dataset


@pytest.fixture(scope="module")
def mock_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """在临时目录生成独立模拟测试集。"""
    dataset_dir = tmp_path_factory.mktemp("mock_raw_processor")
    generate_mock_dataset = _load_mock_generator()
    generate_mock_dataset(dataset_dir)
    return dataset_dir


def test_compute_valid_ratio_edge_cases() -> None:
    """验证有效像素占比计算在全有效、全零、部分 NoData 及浮点 NaN 场景下的准确性。"""
    # 全部有效
    arr_full = np.full((4, 10, 10), 500, dtype=np.uint16)
    assert compute_valid_ratio(arr_full, nodata=0) == pytest.approx(1.0)

    # 全部为零
    arr_zero = np.zeros((4, 10, 10), dtype=np.uint16)
    assert compute_valid_ratio(arr_zero, nodata=0) == pytest.approx(0.0)

    # 一半区域为 0（NoData），一半区域有效
    arr_half = np.full((4, 10, 10), 500, dtype=np.uint16)
    arr_half[:, :, 5:] = 0
    assert compute_valid_ratio(arr_half, nodata=0) == pytest.approx(0.5)

    # 自定义非零 NoData(-9999) + 部分全零像元
    arr_sentinel = np.full((4, 10, 10), 100.0, dtype=np.float32)
    arr_sentinel[:, :2, :] = -9999.0  # 20% 显式 NoData
    arr_sentinel[:, 2:3, :] = 0.0  # 10% 全零像元
    arr_sentinel[:, 3:4, :] = np.nan  # 10% NaN 像元
    assert compute_valid_ratio(arr_sentinel, nodata=-9999.0) == pytest.approx(0.6)


def test_reproject_and_clip_alignment(
    mock_dataset_dir: Path, tmp_path: Path
) -> None:
    """验证 WGS84 影像重投影与 AOI 裁剪后的空间范围与原生 UTM 影像严格对齐无偏移。"""
    target_crs = "EPSG:32650"
    aoi_gdf = prepare_aoi(mock_dataset_dir / "aoi.geojson", target_crs)
    aoi_bounds = tuple(float(v) for v in aoi_gdf.total_bounds)

    processed_dir = tmp_path / "processed"
    scene_utm = process_scene(
        file_path=mock_dataset_dir / "scene_01_utm50n.tif",
        scene_id="scene_01_utm50n",
        aoi_gdf=aoi_gdf,
        output_dir=processed_dir,
        target_crs=target_crs,
        nodata=0,
        resampling="bilinear",
    )
    scene_wgs = process_scene(
        file_path=mock_dataset_dir / "scene_02_wgs84.tif",
        scene_id="scene_02_wgs84",
        aoi_gdf=aoi_gdf,
        output_dir=processed_dir,
        target_crs=target_crs,
        nodata=0,
        resampling="bilinear",
    )

    assert scene_utm.processed_path.is_file()
    assert scene_wgs.processed_path.is_file()
    assert scene_utm.target_crs == target_crs
    assert scene_wgs.target_crs == target_crs
    assert scene_utm.orig_crs == "EPSG:32650"
    assert scene_wgs.orig_crs == "EPSG:4326"
    assert scene_utm.band_count == 4
    assert scene_wgs.band_count == 4
    assert scene_utm.process_seconds >= 0.0
    assert scene_wgs.process_seconds >= 0.0
    assert 0.85 < scene_utm.valid_ratio <= 1.0
    assert 0.85 < scene_wgs.valid_ratio <= 1.0

    # 检查空间外包框对齐：重投影裁剪结果与 AOI 真实边界误差应控制在 2 个像元（<= 25m）内
    for idx in range(4):
        assert abs(scene_utm.bounds[idx] - aoi_bounds[idx]) <= 25.0
        assert abs(scene_wgs.bounds[idx] - aoi_bounds[idx]) <= 25.0
        assert abs(scene_utm.bounds[idx] - scene_wgs.bounds[idx]) <= 25.0


def test_tiler_dimensions_georeference_and_filtering(
    mock_dataset_dir: Path, tmp_path: Path
) -> None:
    """验证滑窗切片的尺寸、地理参考准确性以及低有效像素废片过滤逻辑。"""
    target_crs = "EPSG:32650"
    aoi_gdf = prepare_aoi(mock_dataset_dir / "aoi.geojson", target_crs)
    processed_dir = tmp_path / "processed"
    tiles_dir = tmp_path / "tiles"

    # 1. 完整影像切片测试（边缘不足 512 的窗口应被过滤，内部完整窗口应保留）
    scene_01 = process_scene(
        file_path=mock_dataset_dir / "scene_01_utm50n.tif",
        scene_id="scene_01_utm50n",
        aoi_gdf=aoi_gdf,
        output_dir=processed_dir,
        target_crs=target_crs,
        nodata=0,
    )
    res_01 = tile_scene(
        processed_path=scene_01.processed_path,
        scene_id=scene_01.scene_id,
        tiles_dir=tiles_dir,
        tile_size=512,
        stride=512,
        min_valid_ratio=0.85,
    )

    assert res_01.kept_count == 4
    assert res_01.filtered_count > 0
    assert res_01.kept_count + res_01.filtered_count == res_01.total_windows

    for tile in res_01.tiles:
        assert tile.tile_path.is_file()
        assert tile.tile_path.name == f"{tile.tile_id}.tif"
        assert tile.valid_ratio >= 0.85
        assert tile.width == 512 and tile.height == 512

        # 重新打开落盘 GeoTIFF 核验尺寸、CRS 与空间边界框一致
        with rasterio.open(tile.tile_path) as src:
            assert src.width == 512
            assert src.height == 512
            assert src.count == 4
            assert src.crs.to_string() == target_crs
            assert src.bounds.left == pytest.approx(tile.minx, abs=1e-3)
            assert src.bounds.bottom == pytest.approx(tile.miny, abs=1e-3)
            assert src.bounds.right == pytest.approx(tile.maxx, abs=1e-3)
            assert src.bounds.top == pytest.approx(tile.maxy, abs=1e-3)

    # 2. 含大面积 NoData 影像测试：右侧切片应被过滤，不落盘，保留数严格少于 scene_01
    scene_03_path = mock_dataset_dir / "batch_b" / "scene_03_partial_nodata.tif"
    scene_03_id = derive_scene_id(scene_03_path, mock_dataset_dir)
    scene_03 = process_scene(
        file_path=scene_03_path,
        scene_id=scene_03_id,
        aoi_gdf=aoi_gdf,
        output_dir=processed_dir,
        target_crs=target_crs,
        nodata=0,
    )
    res_03 = tile_scene(
        processed_path=scene_03.processed_path,
        scene_id=scene_03.scene_id,
        tiles_dir=tiles_dir,
        tile_size=512,
        stride=512,
        min_valid_ratio=0.85,
    )

    assert res_03.kept_count == 2
    assert res_03.kept_count < res_01.kept_count
    assert res_03.filtered_count > res_01.filtered_count
    assert res_03.kept_count + res_03.filtered_count == res_03.total_windows
    # 确认磁盘上实际落盘的切片总数与 kept_count 完全一致（废片未落盘）
    saved_tifs = list(tiles_dir.glob("*.tif"))
    assert len(saved_tifs) == res_01.kept_count + res_03.kept_count
