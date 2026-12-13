"""配置加载、参数校验与统一日志初始化模块。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_RESAMPLING_METHODS = frozenset(
    {"nearest", "bilinear", "cubic", "cubic_spline", "lanczos", "average", "mode"}
)


@dataclass(frozen=True)
class PathsConfig:
    """管线输入输出及日志路径配置。"""

    input_dir: Path
    aoi_path: Path
    processed_dir: Path
    tiles_dir: Path
    outputs_dir: Path
    qc_report_path: Path
    default_manifest_path: Path
    log_dir: Path
    log_file: Path
    failed_csv: Path


@dataclass(frozen=True)
class ValidationConfig:
    """原始影像质检参数配置。"""

    expected_bands: int
    allowed_extensions: tuple[str, ...]


@dataclass(frozen=True)
class ProcessingConfig:
    """空间重投影与裁剪参数配置。"""

    target_crs: str
    nodata: float | int | None
    resampling: str


@dataclass(frozen=True)
class TilingConfig:
    """滑窗切片与废片过滤参数配置。"""

    tile_size: int
    stride: int
    min_valid_ratio: float


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLite 数据库文件路径配置。"""

    sqlite_path: Path


@dataclass(frozen=True)
class LoggingConfig:
    """日志级别配置。"""

    level: str


@dataclass(frozen=True)
class PipelineConfig:
    """RS-DataPipe 完整配置对象。"""

    paths: PathsConfig
    validation: ValidationConfig
    processing: ProcessingConfig
    tiling: TilingConfig
    database: DatabaseConfig
    logging: LoggingConfig
    base_dir: Path


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    """将配置中的路径解析为绝对路径（相对路径基于 base_dir 解析）。"""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _infer_base_dir(config_path: Path, base_dir: Path | None) -> Path:
    """推断项目根目录，确保在不同工作目录或 pytest 临时目录下均可稳定解析相对路径。"""
    if base_dir is not None:
        return base_dir.resolve()
    resolved = config_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return resolved.parent


def _require_section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    """读取必填配置分段并做类型检查。"""
    section = raw.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"配置文件缺少必要的 '{key}' 分段或格式错误")
    return section


def load_config(
    config_path: str | Path,
    base_dir: Path | None = None,
) -> PipelineConfig:
    """加载并校验 YAML 配置文件。

    Args:
        config_path: YAML 配置文件路径。
        base_dir: 可选的相对路径解析基准目录；默认自动推断。

    Returns:
        校验通过的 PipelineConfig 实例。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置项缺失或参数不合法。
    """
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    project_base = _infer_base_dir(cfg_path, base_dir)

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"配置文件内容无效（期望字典结构）: {cfg_path}")

    paths_raw = _require_section(raw, "paths")
    val_raw = _require_section(raw, "validation")
    proc_raw = _require_section(raw, "processing")
    tile_raw = _require_section(raw, "tiling")
    db_raw = _require_section(raw, "database")
    log_raw = raw.get("logging", {})
    if not isinstance(log_raw, dict):
        raise ValueError("配置文件 'logging' 分段格式错误")

    # 1. 路径配置
    paths = PathsConfig(
        input_dir=_resolve_path(paths_raw["input_dir"], project_base),
        aoi_path=_resolve_path(paths_raw["aoi_path"], project_base),
        processed_dir=_resolve_path(paths_raw["processed_dir"], project_base),
        tiles_dir=_resolve_path(paths_raw["tiles_dir"], project_base),
        outputs_dir=_resolve_path(paths_raw.get("outputs_dir", "outputs"), project_base),
        qc_report_path=_resolve_path(
            paths_raw.get("qc_report_path", "outputs/qc_report.json"), project_base
        ),
        default_manifest_path=_resolve_path(
            paths_raw.get("default_manifest_path", "outputs/train_manifest.csv"),
            project_base,
        ),
        log_dir=_resolve_path(paths_raw.get("log_dir", "logs"), project_base),
        log_file=_resolve_path(
            paths_raw.get("log_file", "logs/pipeline.log"), project_base
        ),
        failed_csv=_resolve_path(
            paths_raw.get("failed_csv", "logs/failed_files.csv"), project_base
        ),
    )

    # 2. 校验配置
    expected_bands = int(val_raw.get("expected_bands", 4))
    if expected_bands < 1:
        raise ValueError(f"validation.expected_bands 必须 >= 1，当前值: {expected_bands}")
    raw_exts = val_raw.get("allowed_extensions", [".tif", ".tiff"])
    if not isinstance(raw_exts, list) or not raw_exts:
        raise ValueError("validation.allowed_extensions 必须为非空列表")
    allowed_extensions = tuple(
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in raw_exts
    )
    validation = ValidationConfig(
        expected_bands=expected_bands,
        allowed_extensions=allowed_extensions,
    )

    # 3. 空间预处理配置
    target_crs = str(proc_raw.get("target_crs", "")).strip()
    if not target_crs:
        raise ValueError("processing.target_crs 不能为空")
    resampling = str(proc_raw.get("resampling", "bilinear")).strip().lower()
    if resampling not in VALID_RESAMPLING_METHODS:
        raise ValueError(
            f"不支持的重采样方法 '{resampling}'，可选值: {sorted(VALID_RESAMPLING_METHODS)}"
        )
    nodata = proc_raw.get("nodata", 0)
    processing = ProcessingConfig(
        target_crs=target_crs,
        nodata=nodata,
        resampling=resampling,
    )

    # 4. 滑窗切片配置
    tile_size = int(tile_raw.get("tile_size", 512))
    stride = int(tile_raw.get("stride", 512))
    min_valid_ratio = float(tile_raw.get("min_valid_ratio", 0.85))
    if tile_size <= 0:
        raise ValueError(f"tiling.tile_size 必须 > 0，当前值: {tile_size}")
    if stride <= 0:
        raise ValueError(f"tiling.stride 必须 > 0，当前值: {stride}")
    if not (0.0 <= min_valid_ratio <= 1.0):
        raise ValueError(
            f"tiling.min_valid_ratio 必须在 [0.0, 1.0] 范围内，当前值: {min_valid_ratio}"
        )
    tiling = TilingConfig(
        tile_size=tile_size,
        stride=stride,
        min_valid_ratio=min_valid_ratio,
    )

    # 5. 数据库配置（本地 SQLite）
    sqlite_path = _resolve_path(
        db_raw.get("sqlite_path", "data/rs_datapipe.db"), project_base
    )
    database = DatabaseConfig(sqlite_path=sqlite_path)

    # 6. 日志配置
    log_level = str(log_raw.get("level", "INFO")).strip().upper()
    logging_cfg = LoggingConfig(level=log_level)

    return PipelineConfig(
        paths=paths,
        validation=validation,
        processing=processing,
        tiling=tiling,
        database=database,
        logging=logging_cfg,
        base_dir=project_base,
    )


def setup_logging(config: PipelineConfig) -> logging.Logger:
    """配置标准库日志，同时输出到控制台与日志文件。

    Args:
        config: 管线配置对象。

    Returns:
        rs_datapipe 根日志记录器。
    """
    log_file = config.paths.log_file
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("rs_datapipe")
    level = getattr(logging, config.logging.level, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # 清理旧 handler，避免多次调用时产生重复日志行
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
