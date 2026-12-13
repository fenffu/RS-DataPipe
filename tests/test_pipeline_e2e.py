"""RS-DataPipe 端到端集成测试（CLI run / 重复幂等执行 / CLI export）。"""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

from rs_datapipe.exporter import MANIFEST_FIELDNAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_mock_generator():
    """动态加载 scripts/generate_mock_data.py 中的模拟数据生成函数。"""
    script_path = PROJECT_ROOT / "scripts" / "generate_mock_data.py"
    spec = importlib.util.spec_from_file_location("generate_mock_data", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_mock_dataset


def _write_e2e_config(workspace: Path) -> Path:
    """在临时目录中生成隔离的端到端测试 config.yaml。"""
    cfg = {
        "paths": {
            "input_dir": "data/mock_raw",
            "aoi_path": "data/mock_raw/aoi.geojson",
            "processed_dir": "data/processed",
            "tiles_dir": "data/tiles",
            "outputs_dir": "outputs",
            "qc_report_path": "outputs/qc_report.json",
            "default_manifest_path": "outputs/train_manifest.csv",
            "log_dir": "logs",
            "log_file": "logs/pipeline.log",
            "failed_csv": "logs/failed_files.csv",
        },
        "validation": {
            "expected_bands": 4,
            "allowed_extensions": [".tif", ".tiff"],
        },
        "processing": {
            "target_crs": "EPSG:32650",
            "nodata": 0,
            "resampling": "bilinear",
        },
        "tiling": {
            "tile_size": 512,
            "stride": 512,
            "min_valid_ratio": 0.85,
        },
        "database": {
            "sqlite_path": "data/rs_datapipe.db",
        },
        "logging": {"level": "INFO"},
    }
    config_path = workspace / "configs" / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config_path


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """通过真实子进程调用 python -m rs_datapipe.cli，验证完整命令行封装。"""
    return subprocess.run(
        [sys.executable, "-m", "rs_datapipe.cli", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_full_pipeline_idempotency_and_export(tmp_path: Path) -> None:
    """验收测试：模拟数据生成 -> 连续两次 CLI run（幂等） -> 多条件 CLI export。"""
    generate_mock_dataset = _load_mock_generator()
    generate_mock_dataset(tmp_path / "data" / "mock_raw")
    config_path = _write_e2e_config(tmp_path)

    # 1. 首次执行 CLI run
    res_run_1 = _run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert res_run_1.returncode == 0, f"stderr:\n{res_run_1.stderr}"

    failed_csv = tmp_path / "logs" / "failed_files.csv"
    qc_report = tmp_path / "outputs" / "qc_report.json"
    db_path = tmp_path / "data" / "rs_datapipe.db"
    tiles_dir = tmp_path / "data" / "tiles"

    assert failed_csv.is_file()
    assert qc_report.is_file()
    assert db_path.is_file()
    assert (tmp_path / "logs" / "pipeline.log").is_file()

    # 核验 failed_files.csv 准确记录 2 个脏文件
    with failed_csv.open("r", encoding="utf-8", newline="") as fh:
        failed_rows = list(csv.DictReader(fh))
    assert len(failed_rows) == 2
    assert {r["scene_id"] for r in failed_rows} == {
        "dirty_01_corrupted",
        "dirty_02_no_crs",
    }

    # 核验 qc_report.json 关键量化指标
    qc_data = json.loads(qc_report.read_text(encoding="utf-8"))
    assert qc_data["total_scanned_scenes"] == 5
    assert qc_data["success_scenes"] == 3
    assert qc_data["failed_scenes"] == 2
    assert qc_data["valid_tiles"] == 7
    assert qc_data["filtered_tiles"] == 15
    assert qc_data["total_process_seconds"] > 0
    assert qc_data["avg_scene_process_seconds"] > 0
    assert len(list(tiles_dir.glob("*.tif"))) == 7

    # 2. 连续第二次执行 CLI run：验证数据库幂等写入（无主键冲突、无重复行）
    res_run_2 = _run_cli(["run", "--config", str(config_path)], cwd=tmp_path)
    assert res_run_2.returncode == 0, f"stderr:\n{res_run_2.stderr}"

    conn = sqlite3.connect(str(db_path))
    try:
        scene_total = conn.execute("SELECT COUNT(*) FROM raw_scenes").fetchone()[0]
        scene_ok = conn.execute(
            "SELECT COUNT(*) FROM raw_scenes WHERE status = 'SUCCESS'"
        ).fetchone()[0]
        scene_fail = conn.execute(
            "SELECT COUNT(*) FROM raw_scenes WHERE status = 'FAILED'"
        ).fetchone()[0]
        tile_total = conn.execute("SELECT COUNT(*) FROM image_tiles").fetchone()[0]
    finally:
        conn.close()

    assert scene_total == 5
    assert scene_ok == 3
    assert scene_fail == 2
    assert tile_total == 7

    # 3. 执行 CLI export：按 min-valid-ratio 导出 train_manifest.csv
    manifest_path = tmp_path / "outputs" / "train_manifest.csv"
    res_exp_1 = _run_cli(
        [
            "export",
            "--config",
            str(config_path),
            "--min-valid-ratio",
            "0.90",
            "--output",
            str(manifest_path),
        ],
        cwd=tmp_path,
    )
    assert res_exp_1.returncode == 0, f"stderr:\n{res_exp_1.stderr}"
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == MANIFEST_FIELDNAMES
        rows = list(reader)
    assert len(rows) == 7
    assert all(float(r["valid_ratio"]) >= 0.90 for r in rows)

    # 4. 执行 CLI export：组合 scene-id 与空间 bbox 条件过滤
    filtered_manifest = tmp_path / "outputs" / "scene01_bbox_manifest.csv"
    res_exp_2 = _run_cli(
        [
            "export",
            "--config",
            str(config_path),
            "--scene-id",
            "scene_01_utm50n",
            "--bbox",
            "500500,3507000,505000,3511000",
            "--output",
            str(filtered_manifest),
        ],
        cwd=tmp_path,
    )
    assert res_exp_2.returncode == 0, f"stderr:\n{res_exp_2.stderr}"
    with filtered_manifest.open("r", encoding="utf-8", newline="") as fh:
        filtered_rows = list(csv.DictReader(fh))
    assert len(filtered_rows) == 1
    assert filtered_rows[0]["tile_id"] == "scene_01_utm50n_r0_c0"
