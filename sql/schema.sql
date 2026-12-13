-- RS-DataPipe SQLite 元数据建表脚本
-- 用途：存储原始遥感影像处理状态（raw_scenes）与合格切片空间元数据（image_tiles）

PRAGMA foreign_keys = ON;

-- 1. 原始影像元数据与批处理状态表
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
);

-- 2. 合格切片空间元数据表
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
);

CREATE INDEX IF NOT EXISTS idx_raw_scenes_status ON raw_scenes(status);
CREATE INDEX IF NOT EXISTS idx_image_tiles_scene_id ON image_tiles(scene_id);
CREATE INDEX IF NOT EXISTS idx_image_tiles_valid_ratio ON image_tiles(valid_ratio);
CREATE INDEX IF NOT EXISTS idx_image_tiles_bbox ON image_tiles(minx, maxx, miny, maxy);
