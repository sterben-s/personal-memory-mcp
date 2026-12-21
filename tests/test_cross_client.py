"""跨进程验收只在隔离目录内启动本地 Stdio，空缓存不能通过语义组。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.slow
def test_requested_semantic_check_fails_without_local_vectors(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "check_cross_client.py"
    cache = tmp_path / "empty-cache"
    cache.mkdir()
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), "--cache-dir", str(cache)],
                            cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=120)
    assert result.stdout, result.stderr
    report = json.loads(result.stdout)
    assert report["passed"] is False
    assert result.returncode == 1
    assert report["cold_fallback"] is True
    assert report["semantic_hit"] is False
    assert report["lexical_control_empty"] is True
