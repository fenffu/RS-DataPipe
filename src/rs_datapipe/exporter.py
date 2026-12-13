"""训练集清单（train_manifest.csv）与批处理质检报告（qc_report.json）导出模块。"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from rs_datapipe.db import MetadataRepository

logger = logging.getLogger(__name__)

MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "tile_id",
    "tile_path",
    "crs",
    "minx",
    "miny",
    "maxx",
    "maxy",
    "valid_ratio",
)


@dataclass(frozen=True)
class ManifestExportResult:
    """训练集清单导出结果摘要。"""

    output_path: Path
    exported_count: int
    min_valid_ratio: float | None
    bbox: tuple[float, float, float, float] | None
    scene_id: str | None


def parse_bbox(bbox_str: str) -> tuple[float, float, float, float]:
    """解析逗号分隔的空间边界框字符串 "minx,miny,maxx,maxy"。

    Args:
        bbox_str: 4 个浮点数组成的逗号分隔字符串。

    Returns:
        四元组 (minx, miny, maxx, maxy)。

    Raises:
        ValueError: 格式不正确或 min >= max。
    """
    parts = [p.strip() for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"bbox 格式错误，期望 'minx,miny,maxx,maxy'（4 个数值），实际: '{bbox_str}'"
        )
    try:
        minx, miny, maxx, maxy = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"bbox 包含非数字项: '{bbox_str}'") from exc

    if minx > maxx or miny > maxy:
        raise ValueError(
            f"bbox 坐标范围非法，需满足 minx <= maxx 且 miny <= maxy，实际: {(minx, miny, maxx, maxy)}"
        )
    return (minx, miny, maxx, maxy)


def export_train_manifest(
    repo: MetadataRepository,
    output_path: Path,
    min_valid_ratio: float | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    scene_id: str | None = None,
) -> ManifestExportResult:
    """按 SQL 过滤条件从数据库导出可供算法团队直接调用的 train_manifest.csv。

    Args:
        repo: 已连接的元数据仓储对象。
        output_path: 目标 CSV 路径（如 outputs/train_manifest.csv）。
        min_valid_ratio: 可选最小有效像素占比阈值。
        bbox: 可选空间范围 (minx, miny, maxx, maxy)。
        scene_id: 可选场景 ID 过滤。

    Returns:
        包含导出路径与记录数的 ManifestExportResult。
    """
    rows = repo.query_tiles(
        min_valid_ratio=min_valid_ratio,
        bbox=bbox,
        scene_id=scene_id,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in MANIFEST_FIELDNAMES})

    logger.info(
        "已导出训练集清单 (%d 条切片): %s (min_valid_ratio=%s, bbox=%s, scene_id=%s)",
        len(rows),
        out_file,
        min_valid_ratio,
        bbox,
        scene_id,
    )

    return ManifestExportResult(
        output_path=out_file,
        exported_count=len(rows),
        min_valid_ratio=min_valid_ratio,
        bbox=bbox,
        scene_id=scene_id,
    )


def export_qc_report(
    output_path: Path,
    total_scanned_scenes: int,
    success_scenes: int,
    failed_scenes: int,
    valid_tiles: int,
    filtered_tiles: int,
    total_process_seconds: float,
    avg_scene_process_seconds: float,
    extra_metadata: dict[str, Any] | None = None,
    failed_details: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """将批处理全量质检统计写入结构化 JSON 报告（qc_report.json）。

    Args:
        output_path: 质检报告输出路径。
        total_scanned_scenes: 总扫描原始影像景数。
        success_scenes: 预处理与切片成功景数。
        failed_scenes: 校验或处理失败隔离景数。
        valid_tiles: 达标落盘的有效切片总数。
        filtered_tiles: 因有效像素占比不足被过滤的废片总数。
        total_process_seconds: 本次管线批处理总耗时（秒）。
        avg_scene_process_seconds: 单景成功影像平均处理耗时（秒）。
        extra_metadata: 可选附加配置上下文（如 target_crs、tile_size 等）。
        failed_details: 可选失败文件明细列表。

    Returns:
        实际写入的 JSON 报告文件路径。
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_tile_windows = valid_tiles + filtered_tiles
    tile_keep_rate = (
        round(valid_tiles / total_tile_windows, 4) if total_tile_windows > 0 else 0.0
    )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds"),
        "total_scanned_scenes": int(total_scanned_scenes),
        "success_scenes": int(success_scenes),
        "failed_scenes": int(failed_scenes),
        "valid_tiles": int(valid_tiles),
        "filtered_tiles": int(filtered_tiles),
        "tile_keep_rate": tile_keep_rate,
        "total_process_seconds": round(float(total_process_seconds), 4),
        "avg_scene_process_seconds": round(float(avg_scene_process_seconds), 4),
    }

    if extra_metadata:
        report["pipeline_config"] = extra_metadata
    if failed_details is not None:
        report["failed_scenes_detail"] = list(failed_details)

    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    logger.info("已导出质检报告: %s", out_file)
    return out_file
