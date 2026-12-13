"""原始遥感影像递归扫描与场景 ID 生成模块。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


def scan_raster_files(
    input_dir: Path,
    allowed_extensions: Sequence[str] = (".tif", ".tiff"),
) -> list[Path]:
    """递归扫描输入目录下所有符合扩展名要求的影像文件。

    Args:
        input_dir: 原始影像根目录。
        allowed_extensions: 允许的影像文件扩展名集合（大小写不敏感）。

    Returns:
        按相对路径升序排列的影像文件路径列表（保证批处理顺序可复现）。

    Raises:
        FileNotFoundError: 输入目录不存在。
        NotADirectoryError: 输入路径不是目录。
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"输入影像目录不存在: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"输入路径不是有效目录: {root}")

    ext_set = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in allowed_extensions
    }

    matched_files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in ext_set
    ]
    matched_files.sort(key=lambda p: p.relative_to(root).as_posix().lower())

    logger.info("在目录 %s 中共扫描到 %d 个候选影像文件", root, len(matched_files))
    return matched_files


def derive_scene_id(file_path: Path, input_dir: Path) -> str:
    """根据影像相对于输入目录的路径生成唯一、跨平台安全的 scene_id。

    示例：
    - data/mock_raw/scene_01_utm50n.tif -> scene_01_utm50n
    - data/mock_raw/batch_b/scene_03_partial_nodata.tif -> batch_b_scene_03_partial_nodata

    Args:
        file_path: 原始影像文件路径。
        input_dir: 原始影像根目录。

    Returns:
        可用于数据库主键与切片文件名的唯一场景标识符。
    """
    resolved_file = file_path.resolve()
    resolved_root = input_dir.resolve()
    try:
        rel = resolved_file.relative_to(resolved_root)
        parts = list(rel.parent.parts) + [rel.stem]
        return "_".join(part for part in parts if part and part != ".")
    except ValueError:
        return resolved_file.stem
