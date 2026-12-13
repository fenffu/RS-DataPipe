"""sql/schema.sql、db.py 与 exporter.py 的单元测试与幂等性验证。"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from rs_datapipe.config import DatabaseConfig
from rs_datapipe.db import MetadataRepository, SceneDBRecord, TileDBRecord
from rs_datapipe.exporter import (
    MANIFEST_FIELDNAMES,
    export_qc_report,
    export_train_manifest,
    parse_bbox,
)
from rs_datapipe.processor import prepare_aoi, process_scene
from rs_datapipe.scanner import scan_raster_files
from rs_datapipe.tiler import tile_scene
from rs_datapipe.validator import validate_batch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_mock_generator():
    """动态加载 scripts/generate_mock_data.py 中的模拟数据生成函数。"""
    script_path = PROJECT_ROOT / "scripts" / "generate_mock_data.py"
    spec = importlib.util.spec_from_file_location("generate_mock_data", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_mock_dataset


def _make_sqlite_db_config(db_path: Path) -> DatabaseConfig:
    """构造测试用 SQLite DatabaseConfig 对象。"""
    return DatabaseConfig(sqlite_path=db_path)


def test_sqlite_schema_sql_contract() -> None:
    """验证 sql/schema.sql 包含标准 SQLite 表结构与主外键约束。"""
    schema_path = PROJECT_ROOT / "sql" / "schema.sql"
    assert schema_path.is_file()
    sql_text = schema_path.read_text(encoding="utf-8")

    for required_token in (
        "CREATE TABLE IF NOT EXISTS raw_scenes",
        "CREATE TABLE IF NOT EXISTS image_tiles",
        "scene_id TEXT PRIMARY KEY",
        "tile_id TEXT PRIMARY KEY",
        "FOREIGN KEY (scene_id) REFERENCES raw_scenes(scene_id)",
        "PRAGMA foreign_keys = ON;",
    ):
        assert required_token in sql_text


def test_db_foreign_key_constraint(tmp_path: Path) -> None:
    """验证未写入父表 raw_scenes 时，向 image_tiles 插入孤儿切片会触发外键约束错误。"""
    cfg = _make_sqlite_db_config(tmp_path / "fk_test.db")
    with MetadataRepository(cfg) as repo:
        repo.init_schema()
        orphan_tile = TileDBRecord(
            tile_id="ghost_scene_r0_c0",
            scene_id="ghost_scene",
            tile_path="data/tiles/ghost_scene_r0_c0.tif",
            crs="EPSG:32650",
            minx=500000.0,
            miny=3500000.0,
            maxx=505120.0,
            maxy=3505120.0,
            width=512,
            height=512,
            valid_ratio=0.99,
            created_at="2026-12-12 12:00:00",
        )
        with pytest.raises(sqlite3.IntegrityError):
            repo.upsert_tiles([orphan_tile])


def test_db_end_to_end_write_idempotency_and_exports(tmp_path: Path) -> None:
    """端到端验证：预处理入库、重复写入幂等性、条件查询及 CSV/JSON 导出。"""
    raw_dir = tmp_path / "mock_raw"
    processed_dir = tmp_path / "processed"
    tiles_dir = tmp_path / "tiles"
    db_path = tmp_path / "rs_datapipe.db"
    target_crs = "EPSG:32650"

    generate_mock_dataset = _load_mock_generator()
    generate_mock_dataset(raw_dir)

    raster_files = scan_raster_files(raw_dir)
    valid_list, failed_list = validate_batch(
        raster_files=raster_files,
        input_dir=raw_dir,
        aoi_path=raw_dir / "aoi.geojson",
        target_crs=target_crs,
        expected_bands=4,
    )
    aoi_gdf = prepare_aoi(raw_dir / "aoi.geojson", target_crs)

    processed_scenes = []
    tiling_results = []
    for item in valid_list:
        proc = process_scene(
            file_path=item.file_path,
            scene_id=item.scene_id,
            aoi_gdf=aoi_gdf,
            output_dir=processed_dir,
            target_crs=target_crs,
            nodata=0,
        )
        tiling = tile_scene(
            processed_path=proc.processed_path,
            scene_id=proc.scene_id,
            tiles_dir=tiles_dir,
            tile_size=512,
            stride=512,
            min_valid_ratio=0.85,
        )
        processed_scenes.append(proc)
        tiling_results.append(tiling)

    db_cfg = _make_sqlite_db_config(db_path)
    with MetadataRepository(db_cfg) as repo:
        repo.init_schema()

        # 连续写入两轮，验证绝对幂等性（零报错、无主键冲突、无重复行）
        for _ in range(2):
            for failed in failed_list:
                repo.upsert_scene(SceneDBRecord.from_failed(failed, target_crs))
            for proc, tiling in zip(processed_scenes, tiling_results):
                repo.upsert_scene(SceneDBRecord.from_processed(proc))
                tile_records = [TileDBRecord.from_tile(t) for t in tiling.tiles]
                repo.upsert_tiles(tile_records)

        # 单独再次 upsert 一条已存在父表记录，确认不会误删其子表切片
        repo.upsert_scene(SceneDBRecord.from_processed(processed_scenes[0]))

        stats = repo.get_summary_stats()
        assert stats["total_scenes"] == 5
        assert stats["success_scenes"] == 3
        assert stats["failed_scenes"] == 2
        expected_tile_count = sum(t.kept_count for t in tiling_results)
        assert stats["total_tiles"] == expected_tile_count
        assert expected_tile_count == 7

        # 按 scene_id 查询
        scene01_tiles = repo.query_tiles(scene_id="scene_01_utm50n")
        assert len(scene01_tiles) == 4

        # 按空间 BBox 查询（命中左上角 vs 远离研究区）
        first_tile = scene01_tiles[0]
        hit_bbox = (
            first_tile["minx"] + 100.0,
            first_tile["miny"] + 100.0,
            first_tile["minx"] + 500.0,
            first_tile["miny"] + 500.0,
        )
        hit_tiles = repo.query_tiles(bbox=hit_bbox)
        assert len(hit_tiles) >= 1
        assert any(t["tile_id"] == first_tile["tile_id"] for t in hit_tiles)

        miss_tiles = repo.query_tiles(bbox=(0.0, 0.0, 100.0, 100.0))
        assert miss_tiles == []

        # 按 min_valid_ratio 导出 train_manifest.csv（测试高阈值 0.999 精准筛出完全满像元切片）
        manifest_all_path = tmp_path / "outputs" / "train_manifest_all.csv"
        res_all = export_train_manifest(
            repo=repo,
            output_path=manifest_all_path,
            min_valid_ratio=0.90,
        )
        assert res_all.exported_count == expected_tile_count
        assert manifest_all_path.is_file()

        with manifest_all_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == MANIFEST_FIELDNAMES
            csv_rows = list(reader)
        assert len(csv_rows) == expected_tile_count
        assert all(float(row["valid_ratio"]) >= 0.90 for row in csv_rows)

        manifest_strict_path = tmp_path / "outputs" / "train_manifest_strict.csv"
        res_strict = export_train_manifest(
            repo=repo,
            output_path=manifest_strict_path,
            min_valid_ratio=0.999,
        )
        assert 1 <= res_strict.exported_count < res_all.exported_count

        # 导出 qc_report.json 并核验关键字段
        total_filtered = sum(t.filtered_count for t in tiling_results)
        qc_path = export_qc_report(
            output_path=tmp_path / "outputs" / "qc_report.json",
            total_scanned_scenes=len(raster_files),
            success_scenes=stats["success_scenes"],
            failed_scenes=stats["failed_scenes"],
            valid_tiles=stats["total_tiles"],
            filtered_tiles=total_filtered,
            total_process_seconds=stats["total_process_seconds"],
            avg_scene_process_seconds=stats["avg_scene_seconds"],
            extra_metadata={"sqlite_path": str(db_path), "target_crs": target_crs},
            failed_details=[
                {
                    "scene_id": f.scene_id,
                    "error_type": f.error_type,
                    "error_msg": f.error_msg,
                }
                for f in failed_list
            ],
        )
        assert qc_path.is_file()
        report_data = json.loads(qc_path.read_text(encoding="utf-8"))
        assert report_data["total_scanned_scenes"] == 5
        assert report_data["success_scenes"] == 3
        assert report_data["failed_scenes"] == 2
        assert report_data["valid_tiles"] == 7
        assert report_data["filtered_tiles"] == total_filtered
        assert report_data["total_process_seconds"] >= 0.0
        assert report_data["avg_scene_process_seconds"] >= 0.0
        assert len(report_data["failed_scenes_detail"]) == 2


def test_parse_bbox_validation() -> None:
    """验证空间 BBox 字符串解析及非法输入拦截。"""
    assert parse_bbox("500000,3500000,510000,3510000") == (
        500000.0,
        3500000.0,
        510000.0,
        3510000.0,
    )
    with pytest.raises(ValueError):
        parse_bbox("500000,3500000,510000")
    with pytest.raises(ValueError):
        parse_bbox("510000,3500000,500000,3510000")
    with pytest.raises(ValueError):
        parse_bbox("a,b,c,d")
