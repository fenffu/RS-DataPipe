"""scanner.py、config.py 与 validator.py 的单元测试。"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from rs_datapipe.config import load_config
from rs_datapipe.scanner import derive_scene_id, scan_raster_files
from rs_datapipe.validator import (
    load_aoi_in_target_crs,
    validate_batch,
    validate_scene,
    write_failed_files_csv,
)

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
    """在临时目录生成独立模拟测试集，确保测试完全可复现且无副作用。"""
    dataset_dir = tmp_path_factory.mktemp("mock_raw_validator")
    generate_mock_dataset = _load_mock_generator()
    generate_mock_dataset(dataset_dir)
    return dataset_dir


def test_load_default_config() -> None:
    """验证默认 configs/config.yaml 能正确加载并解析为绝对路径。"""
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    assert cfg.processing.target_crs == "EPSG:32650"
    assert cfg.validation.expected_bands == 4
    assert cfg.tiling.tile_size == 512
    assert cfg.tiling.stride == 512
    assert cfg.tiling.min_valid_ratio == pytest.approx(0.85)
    assert cfg.paths.input_dir.is_absolute()
    assert cfg.database.sqlite_path.is_absolute()


def test_scan_raster_files_recursive(mock_dataset_dir: Path) -> None:
    """验证递归扫描能发现根目录及子目录下的全部 5 个 .tif，且忽略 .geojson。"""
    found = scan_raster_files(mock_dataset_dir)
    names = [p.name for p in found]

    assert len(found) == 5
    assert "scene_01_utm50n.tif" in names
    assert "scene_02_wgs84.tif" in names
    assert "scene_03_partial_nodata.tif" in names
    assert "dirty_01_corrupted.tif" in names
    assert "dirty_02_no_crs.tif" in names
    assert "aoi.geojson" not in names

    # 验证子目录影像生成的 scene_id 唯一且不含路径分隔符
    nested = [p for p in found if p.name == "scene_03_partial_nodata.tif"][0]
    assert derive_scene_id(nested, mock_dataset_dir) == "batch_b_scene_03_partial_nodata"


def test_validate_batch_isolates_dirty_files(
    mock_dataset_dir: Path, tmp_path: Path
) -> None:
    """验证批量校验能放行 3 景正常影像、隔离 2 个脏文件并完整记录到 failed_files.csv。"""
    raster_files = scan_raster_files(mock_dataset_dir)
    aoi_path = mock_dataset_dir / "aoi.geojson"

    valid_list, failed_list = validate_batch(
        raster_files=raster_files,
        input_dir=mock_dataset_dir,
        aoi_path=aoi_path,
        target_crs="EPSG:32650",
        expected_bands=4,
    )

    assert len(valid_list) == 3
    assert len(failed_list) == 2

    failed_by_name = {item.file_path.name: item for item in failed_list}
    assert "dirty_01_corrupted.tif" in failed_by_name
    assert failed_by_name["dirty_01_corrupted.tif"].error_type == "RasterioIOError"

    assert "dirty_02_no_crs.tif" in failed_by_name
    assert failed_by_name["dirty_02_no_crs.tif"].error_type == "MissingCRSError"

    # 验证失败清单 CSV 落盘结构与记录数
    failed_csv = tmp_path / "failed_files.csv"
    write_failed_files_csv(failed_list, failed_csv)
    assert failed_csv.is_file()

    with failed_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert {row["error_type"] for row in rows} == {"RasterioIOError", "MissingCRSError"}


def test_validate_band_mismatch_and_no_intersection(
    mock_dataset_dir: Path, tmp_path: Path
) -> None:
    """验证波段数不匹配与空间不相交两类业务异常均可被准确拦截。"""
    aoi_gdf = load_aoi_in_target_crs(mock_dataset_dir / "aoi.geojson", "EPSG:32650")
    aoi_geom = aoi_gdf.geometry.union_all()

    # 1. 波段数错误样本（仅 3 波段，期望 4 波段）
    wrong_bands_path = tmp_path / "wrong_bands.tif"
    data_3b = np.full((3, 64, 64), 1000, dtype=np.uint16)
    with rasterio.open(
        wrong_bands_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=3,
        dtype="uint16",
        crs="EPSG:32650",
        transform=from_origin(505_000.0, 3_506_000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(data_3b)

    res_bands = validate_scene(
        file_path=wrong_bands_path,
        input_dir=tmp_path,
        aoi_geometry=aoi_geom,
        target_crs="EPSG:32650",
        expected_bands=4,
    )
    assert not res_bands.is_valid
    assert res_bands.error_type == "BandCountMismatchError"

    # 2. 与 AOI 空间不相交样本（远离研究区 500 km）
    far_away_path = tmp_path / "far_away.tif"
    data_4b = np.full((4, 64, 64), 1000, dtype=np.uint16)
    with rasterio.open(
        far_away_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=4,
        dtype="uint16",
        crs="EPSG:32650",
        transform=from_origin(100_000.0, 2_000_000.0, 10.0, 10.0),
        nodata=0,
    ) as dst:
        dst.write(data_4b)

    res_far = validate_scene(
        file_path=far_away_path,
        input_dir=tmp_path,
        aoi_geometry=aoi_geom,
        target_crs="EPSG:32650",
        expected_bands=4,
    )
    assert not res_far.is_valid
    assert res_far.error_type == "NoAOIIntersectionError"
