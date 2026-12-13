"""RS-DataPipe 命令行入口模块（支持 run 全流程批处理与 export 条件导出）。

使用示例：
- 全流程批处理：
  python -m rs_datapipe.cli run --config configs/config.yaml
- 按条件导出训练集清单：
  python -m rs_datapipe.cli export --config configs/config.yaml --min-valid-ratio 0.90 --output outputs/train_manifest.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rs_datapipe.config import PipelineConfig, load_config, setup_logging
from rs_datapipe.db import MetadataRepository, SceneDBRecord, TileDBRecord
from rs_datapipe.exporter import (
    ManifestExportResult,
    export_qc_report,
    export_train_manifest,
    parse_bbox,
)
from rs_datapipe.processor import prepare_aoi, process_scene
from rs_datapipe.scanner import scan_raster_files
from rs_datapipe.tiler import tile_scene
from rs_datapipe.validator import (
    ValidationResult,
    validate_batch,
    write_failed_files_csv,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineRunSummary:
    """单次批处理管线执行的汇总结果。"""

    total_scanned_scenes: int
    success_scenes: int
    failed_scenes: int
    valid_tiles: int
    filtered_tiles: int
    total_process_seconds: float
    avg_scene_process_seconds: float
    qc_report_path: Path
    failed_csv_path: Path


"""执行端到端遥感影像清洗、重投影裁剪、滑窗切片、元数据入库与质检报告生成
Args:
    config: 已校验的 PipelineConfig 实例。
Returns:
    PipelineRunSummary: 批处理结果。
"""
def run_pipeline(config: PipelineConfig) -> PipelineRunSummary:
    setup_logging(config)
    pipeline_start = time.perf_counter()

    logger.info(
        "=== 启动 RS-DataPipe 批处理管线 (target_crs=%s, db=%s) ===",
        config.processing.target_crs,
        config.database.sqlite_path,
    )

    # 1. 扫描影像文件
    raster_files = scan_raster_files(
        input_dir=config.paths.input_dir,
        allowed_extensions=config.validation.allowed_extensions,
    )

    # 2. 质检与分类
    valid_results, failed_results = validate_batch(
        raster_files=raster_files,
        input_dir=config.paths.input_dir,
        aoi_path=config.paths.aoi_path,
        target_crs=config.processing.target_crs,
        expected_bands=config.validation.expected_bands,
    )

    all_failed: list[ValidationResult] = list(failed_results)

    # 3. 设置研究区
    aoi_gdf = prepare_aoi(
        aoi_path=config.paths.aoi_path,
        target_crs=config.processing.target_crs,
    )

    success_count = 0
    total_valid_tiles = 0
    total_filtered_tiles = 0
    scene_elapsed_list: list[float] = []

    # 4. 连接数据库，执行预处理
    with MetadataRepository(config.database) as repo:
        repo.init_schema()

        # 将校验阶段隔离的失败影像写入 raw_scenes 表
        for failed_item in failed_results:
            repo.upsert_scene(
                SceneDBRecord.from_failed(
                    validation=failed_item,
                    target_crs=config.processing.target_crs,
                )
            )

        # 处理通过校验的正常影像
        for valid_item in valid_results:
            try:
                processed = process_scene(
                    file_path=valid_item.file_path,
                    scene_id=valid_item.scene_id,
                    aoi_gdf=aoi_gdf,
                    output_dir=config.paths.processed_dir,
                    target_crs=config.processing.target_crs,
                    nodata=config.processing.nodata,
                    resampling=config.processing.resampling,
                )
                tiling = tile_scene(
                    processed_path=processed.processed_path,
                    scene_id=processed.scene_id,
                    tiles_dir=config.paths.tiles_dir,
                    tile_size=config.tiling.tile_size,
                    stride=config.tiling.stride,
                    min_valid_ratio=config.tiling.min_valid_ratio,
                    nodata=config.processing.nodata,
                )

                repo.upsert_scene(SceneDBRecord.from_processed(processed))
                tile_db_records = [TileDBRecord.from_tile(t) for t in tiling.tiles]
                repo.upsert_tiles(tile_db_records)

                success_count += 1
                total_valid_tiles += tiling.kept_count
                total_filtered_tiles += tiling.filtered_count
                scene_elapsed_list.append(processed.process_seconds)
            except Exception as exc:  # noqa: BLE001 — 单景处理失败绝不中断整批任务
                runtime_failed = ValidationResult(
                    scene_id=valid_item.scene_id,
                    file_path=valid_item.file_path,
                    is_valid=False,
                    orig_crs=valid_item.orig_crs,
                    band_count=valid_item.band_count,
                    width=valid_item.width,
                    height=valid_item.height,
                    error_type=type(exc).__name__,
                    error_msg=str(exc).strip() or "预处理或切片阶段发生未知错误",
                )
                all_failed.append(runtime_failed)
                repo.upsert_scene(
                    SceneDBRecord.from_failed(
                        validation=runtime_failed,
                        target_crs=config.processing.target_crs,
                    )
                )
                logger.exception("影像 %s 处理失败，已隔离并记录至数据库", valid_item.scene_id)

    # 5. 输出失败清单与质检报告
    failed_csv_path = write_failed_files_csv(all_failed, config.paths.failed_csv)

    total_seconds = round(time.perf_counter() - pipeline_start, 4)
    avg_scene_seconds = (
        round(sum(scene_elapsed_list) / len(scene_elapsed_list), 4)
        if scene_elapsed_list
        else 0.0
    )

    qc_report_path = export_qc_report(
        output_path=config.paths.qc_report_path,
        total_scanned_scenes=len(raster_files),
        success_scenes=success_count,
        failed_scenes=len(all_failed),
        valid_tiles=total_valid_tiles,
        filtered_tiles=total_filtered_tiles,
        total_process_seconds=total_seconds,
        avg_scene_process_seconds=avg_scene_seconds,
        extra_metadata={
            "sqlite_path": str(config.database.sqlite_path),
            "target_crs": config.processing.target_crs,
            "tile_size": config.tiling.tile_size,
            "stride": config.tiling.stride,
            "min_valid_ratio": config.tiling.min_valid_ratio,
        },
        failed_details=[
            {
                "scene_id": f.scene_id,
                "file_path": str(f.file_path),
                "error_type": f.error_type,
                "error_msg": f.error_msg,
            }
            for f in all_failed
        ],
    )

    logger.info(
        "=== 批处理完成 | 扫描=%d, 成功=%d, 失败=%d, 有效切片=%d, 过滤废片=%d, 总耗时=%.3fs, 单景均值=%.3fs ===",
        len(raster_files),
        success_count,
        len(all_failed),
        total_valid_tiles,
        total_filtered_tiles,
        total_seconds,
        avg_scene_seconds,
    )

    

    return PipelineRunSummary(
        total_scanned_scenes=len(raster_files),
        success_scenes=success_count,
        failed_scenes=len(all_failed),
        valid_tiles=total_valid_tiles,
        filtered_tiles=total_filtered_tiles,
        total_process_seconds=total_seconds,
        avg_scene_process_seconds=avg_scene_seconds,
        qc_report_path=qc_report_path,
        failed_csv_path=failed_csv_path,
    )


"""导出训练集清单
Args:
    config: 已校验的 PipelineConfig 实例。
    output_path: 训练集清单输出 CSV 路径。
    min_valid_ratio: 最小有效像素占比阈值。
    bbox_str: 空间边界框过滤条件。
    scene_id: 按所属 scene_id 精确过滤切片。
Returns:
    ManifestExportResult: 训练集清单导出结果。
"""
def run_export(
    config: PipelineConfig,
    output_path: Path | None = None,
    min_valid_ratio: float | None = None,
    bbox_str: str | None = None,
    scene_id: str | None = None,
) -> ManifestExportResult:
    setup_logging(config)
    bbox = parse_bbox(bbox_str) if bbox_str else None
    target_output = (
        output_path
        if output_path is not None
        else config.paths.default_manifest_path
    )
    
    with MetadataRepository(config.database) as repo:
        repo.init_schema()
        result = export_train_manifest(
            repo=repo,
            output_path=target_output,
            min_valid_ratio=min_valid_ratio,
            bbox=bbox,
            scene_id=scene_id,
        )

    return result

"""构建 CLI 命令行参数解析器。"""
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rs-datapipe",
        description="RS-DataPipe：遥感影像自动化预处理与空间元数据入库管线",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 子命令 1：run
    run_parser = subparsers.add_parser(
        "run",
        help="执行全流程批处理",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="YAML 配置文件路径（默认：configs/config.yaml）",
    )

    # 子命令 2：export
    export_parser = subparsers.add_parser(
        "export",
        help="按有效像素阈值、空间 BBox 或 scene_id 导出训练集清单 CSV",
    )
    export_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="YAML 配置文件路径（默认：configs/config.yaml）",
    )
    export_parser.add_argument(
        "--min-valid-ratio",
        type=float,
        default=None,
        help="最小有效像素占比阈值（如 0.90）",
    )
    export_parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help="空间边界框过滤条件，格式：minx,miny,maxx,maxy",
    )
    export_parser.add_argument(
        "--scene-id",
        type=str,
        default=None,
        help="按所属 scene_id 精确过滤切片",
    )
    export_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="训练集清单输出 CSV 路径（默认使用配置文件中的 default_manifest_path）",
    )

    return parser

    
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)

    if args.command == "run":
        run_pipeline(config)
        return 0

    if args.command == "export":
        if args.min_valid_ratio is not None and not (0.0 <= args.min_valid_ratio <= 1.0):
            parser.error("--min-valid-ratio 必须在 [0.0, 1.0] 范围内")
        run_export(
            config=config,
            output_path=args.output,
            min_valid_ratio=args.min_valid_ratio,
            bbox_str=args.bbox,
            scene_id=args.scene_id,
        )
        return 0

    parser.error(f"未知子命令: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
