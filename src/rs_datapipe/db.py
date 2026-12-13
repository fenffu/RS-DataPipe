"""空间元数据 SQLite 数据库封装模块。

核心特性：
- 使用 Python 标准库 sqlite3 管理 raw_scenes 与 image_tiles 两张元数据表，零外部服务依赖；
- 开启外键约束（PRAGMA foreign_keys = ON），并通过 ON CONFLICT DO UPDATE /
  INSERT OR REPLACE 保证重复运行批处理零主键冲突、零重复脏行；
- 所有查询均采用参数化绑定，杜绝 SQL 注入风险。
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from rs_datapipe.config import DatabaseConfig
from rs_datapipe.processor import ProcessedScene
from rs_datapipe.tiler import TileRecord
from rs_datapipe.validator import ValidationResult

logger = logging.getLogger(__name__)

_SQLITE_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS raw_scenes (
        scene_id TEXT PRIMARY KEY,
        file_path TEXT NOT NULL,
        orig_crs TEXT,
        target_crs TEXT NOT NULL,
        band_count INTEGER,
        width INTEGER,
        height INTEGER,
        valid_ratio REAL,
        status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
        error_msg TEXT,
        process_seconds REAL,
        processed_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS image_tiles (
        tile_id TEXT PRIMARY KEY,
        scene_id TEXT NOT NULL,
        tile_path TEXT NOT NULL,
        crs TEXT NOT NULL,
        minx REAL NOT NULL,
        miny REAL NOT NULL,
        maxx REAL NOT NULL,
        maxy REAL NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        valid_ratio REAL NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (scene_id) REFERENCES raw_scenes(scene_id)
            ON DELETE CASCADE
            ON UPDATE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_raw_scenes_status ON raw_scenes(status)",
    "CREATE INDEX IF NOT EXISTS idx_image_tiles_scene_id ON image_tiles(scene_id)",
    "CREATE INDEX IF NOT EXISTS idx_image_tiles_valid_ratio ON image_tiles(valid_ratio)",
    "CREATE INDEX IF NOT EXISTS idx_image_tiles_bbox ON image_tiles(minx, maxx, miny, maxy)",
)


def _now_timestamp() -> str:
    """返回标准本地时间戳字符串（YYYY-MM-DD HH:MM:SS）。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class SceneDBRecord:
    """raw_scenes 表映射记录。"""

    scene_id: str
    file_path: str
    orig_crs: str | None
    target_crs: str
    band_count: int | None
    width: int | None
    height: int | None
    valid_ratio: float | None
    status: str
    error_msg: str | None
    process_seconds: float | None
    processed_at: str

    @classmethod
    def from_processed(cls, scene: ProcessedScene) -> SceneDBRecord:
        """由预处理成功的 ProcessedScene 构建数据库入库记录。"""
        return cls(
            scene_id=scene.scene_id,
            file_path=str(scene.source_path),
            orig_crs=scene.orig_crs,
            target_crs=scene.target_crs,
            band_count=scene.band_count,
            width=scene.width,
            height=scene.height,
            valid_ratio=scene.valid_ratio,
            status="SUCCESS",
            error_msg=None,
            process_seconds=scene.process_seconds,
            processed_at=_now_timestamp(),
        )

    @classmethod
    def from_failed(
        cls,
        validation: ValidationResult,
        target_crs: str,
    ) -> SceneDBRecord:
        """由校验或处理失败的 ValidationResult 构建 FAILED 状态入库记录。"""
        err_prefix = f"{validation.error_type}: " if validation.error_type else ""
        error_msg = f"{err_prefix}{validation.error_msg or '未知异常'}".strip()
        return cls(
            scene_id=validation.scene_id,
            file_path=str(validation.file_path),
            orig_crs=validation.orig_crs,
            target_crs=target_crs,
            band_count=validation.band_count,
            width=validation.width,
            height=validation.height,
            valid_ratio=None,
            status="FAILED",
            error_msg=error_msg,
            process_seconds=None,
            processed_at=_now_timestamp(),
        )


@dataclass(frozen=True)
class TileDBRecord:
    """image_tiles 表映射记录。"""

    tile_id: str
    scene_id: str
    tile_path: str
    crs: str
    minx: float
    miny: float
    maxx: float
    maxy: float
    width: int
    height: int
    valid_ratio: float
    created_at: str

    @classmethod
    def from_tile(cls, tile: TileRecord) -> TileDBRecord:
        """由 tiler.py 产出的 TileRecord 构建数据库入库记录。"""
        return cls(
            tile_id=tile.tile_id,
            scene_id=tile.scene_id,
            tile_path=str(tile.tile_path),
            crs=tile.crs,
            minx=tile.minx,
            miny=tile.miny,
            maxx=tile.maxx,
            maxy=tile.maxy,
            width=tile.width,
            height=tile.height,
            valid_ratio=tile.valid_ratio,
            created_at=_now_timestamp(),
        )


class MetadataRepository:
    """遥感空间元数据仓储类，封装 SQLite 的连接、幂等写入与多条件查询。"""

    def __init__(self, db_config: DatabaseConfig) -> None:
        self.db_config = db_config
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        """建立 SQLite 数据库连接并启用外键约束。"""
        if self._conn is not None:
            return

        db_path = self.db_config.sqlite_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        self._conn = conn
        logger.info("已连接 SQLite 数据库: %s", db_path)

    def close(self) -> None:
        """关闭数据库连接并释放资源。"""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> MetadataRepository:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._conn is not None:
            if exc_type is not None:
                self._conn.rollback()
            self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    def init_schema(self) -> None:
        """初始化 raw_scenes 与 image_tiles 表及查询索引（幂等建表）。"""
        conn = self._require_conn()
        cur = conn.cursor()
        try:
            for statement in _SQLITE_DDL:
                cur.execute(statement)
            conn.commit()
            logger.info("SQLite 表结构初始化完成")
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def upsert_scene(self, record: SceneDBRecord) -> None:
        """幂等写入或更新单条原始影像记录。"""
        if record.status not in {"SUCCESS", "FAILED"}:
            raise ValueError(f"非法的影像状态: {record.status}")

        conn = self._require_conn()
        params = (
            record.scene_id,
            record.file_path,
            record.orig_crs,
            record.target_crs,
            record.band_count,
            record.width,
            record.height,
            record.valid_ratio,
            record.status,
            record.error_msg,
            record.process_seconds,
            record.processed_at,
        )

        # 使用 ON CONFLICT DO UPDATE 原地更新，避免外键开启时 REPLACE 触发子表级联删除
        sql = """
            INSERT INTO raw_scenes (
                scene_id, file_path, orig_crs, target_crs,
                band_count, width, height, valid_ratio,
                status, error_msg, process_seconds, processed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scene_id) DO UPDATE SET
                file_path = excluded.file_path,
                orig_crs = excluded.orig_crs,
                target_crs = excluded.target_crs,
                band_count = excluded.band_count,
                width = excluded.width,
                height = excluded.height,
                valid_ratio = excluded.valid_ratio,
                status = excluded.status,
                error_msg = excluded.error_msg,
                process_seconds = excluded.process_seconds,
                processed_at = excluded.processed_at
        """

        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def upsert_tiles(self, records: Sequence[TileDBRecord]) -> int:
        """批量幂等写入或更新切片元数据记录。

        Args:
            records: 切片数据库记录序列。

        Returns:
            本次写入的记录条数。
        """
        if not records:
            return 0

        conn = self._require_conn()
        param_rows = [
            (
                r.tile_id,
                r.scene_id,
                r.tile_path,
                r.crs,
                r.minx,
                r.miny,
                r.maxx,
                r.maxy,
                r.width,
                r.height,
                r.valid_ratio,
                r.created_at,
            )
            for r in records
        ]

        sql = """
            INSERT OR REPLACE INTO image_tiles (
                tile_id, scene_id, tile_path, crs,
                minx, miny, maxx, maxy,
                width, height, valid_ratio, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        cur = conn.cursor()
        try:
            cur.executemany(sql, param_rows)
            conn.commit()
            return len(param_rows)
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()

    def query_scenes(self, status: str | None = None) -> list[dict[str, Any]]:
        """查询 raw_scenes 表中的影像处理记录。"""
        conn = self._require_conn()
        sql = "SELECT * FROM raw_scenes"
        params: list[Any] = []

        if status is not None:
            sql += " WHERE status = ?"
            params.append(status.upper())
        sql += " ORDER BY scene_id ASC"

        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
        finally:
            cur.close()

    def query_tiles(
        self,
        min_valid_ratio: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        scene_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """按有效像素占比阈值、空间边界框（相交）或 scene_id 条件查询切片元数据。

        Args:
            min_valid_ratio: 最小有效像素占比过滤阈值（闭区间 >=）。
            bbox: 空间查询外包框 (minx, miny, maxx, maxy)，匹配所有与之相交的切片。
            scene_id: 按所属场景 ID 精确过滤。

        Returns:
            满足全部条件的切片字典记录列表（按 tile_id 升序排列）。
        """
        conn = self._require_conn()
        conditions: list[str] = []
        params: list[Any] = []

        if min_valid_ratio is not None:
            conditions.append("valid_ratio >= ?")
            params.append(float(min_valid_ratio))

        if scene_id is not None:
            conditions.append("scene_id = ?")
            params.append(scene_id)

        if bbox is not None:
            q_minx, q_miny, q_maxx, q_maxy = bbox
            # 二维矩形空间相交条件：两矩形在 X 和 Y 轴投影均存在重叠
            conditions.append("(maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?)")
            params.extend([float(q_minx), float(q_maxx), float(q_miny), float(q_maxy)])

        sql = (
            "SELECT tile_id, scene_id, tile_path, crs, "
            "minx, miny, maxx, maxy, width, height, valid_ratio, created_at "
            "FROM image_tiles"
        )
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY tile_id ASC"

        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
        finally:
            cur.close()

    def get_summary_stats(self) -> dict[str, Any]:
        """从数据库汇总当前已入库的影像与切片统计指标。"""
        conn = self._require_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_scenes,
                    SUM(CASE WHEN status = 'SUCCESS' THEN 1 ELSE 0 END) AS success_scenes,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed_scenes,
                    COALESCE(SUM(process_seconds), 0.0) AS total_process_seconds,
                    AVG(CASE WHEN status = 'SUCCESS' THEN process_seconds END) AS avg_scene_seconds
                FROM raw_scenes
                """
            )
            scene_row = dict(cur.fetchone())

            cur.execute("SELECT COUNT(*) AS total_tiles FROM image_tiles")
            tile_row = dict(cur.fetchone())

            return {
                "total_scenes": int(scene_row["total_scenes"] or 0),
                "success_scenes": int(scene_row["success_scenes"] or 0),
                "failed_scenes": int(scene_row["failed_scenes"] or 0),
                "total_tiles": int(tile_row["total_tiles"] or 0),
                "total_process_seconds": round(
                    float(scene_row["total_process_seconds"] or 0.0), 4
                ),
                "avg_scene_seconds": round(
                    float(scene_row["avg_scene_seconds"] or 0.0), 4
                ),
            }
        finally:
            cur.close()
