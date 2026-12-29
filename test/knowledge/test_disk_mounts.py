# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Linux integration tests for scoped disk operations in a private mount namespace."""

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ag2.knowledge import DiskKnowledgeStore, KnowledgeMutationScope


async def _check_scoped_mutations(root: Path) -> None:
    store = DiskKnowledgeStore(root)
    scope = KnowledgeMutationScope("/log/")
    mounted_note = "/workspace/Mounted/note.md"
    ordinary_note = "/workspace/mounted/note.md"
    assert await store.read(mounted_note) == "mounted"

    await store.write_scoped(ordinary_note, "draft", scope=scope)
    assert await store.read(ordinary_note) == "draft"

    with pytest.raises(PermissionError):
        await store.write_scoped(mounted_note, "new", scope=scope)
    with pytest.raises(PermissionError):
        await store.delete_scoped("/workspace/", scope=scope)

    assert await store.read(mounted_note) == "mounted"
    assert await store.read(ordinary_note) == "draft"
    await store.delete_scoped("/workspace/mounted/", scope=scope)
    assert await store.read(ordinary_note) is None
    assert await store.read(mounted_note) == "mounted"


def _run_bind_mount_test(tmp_path: Path, mount: str) -> None:
    source = tmp_path / "source"
    root = tmp_path / "store"
    target = root / "workspace" / "Mounted"
    source.mkdir()
    target.mkdir(parents=True)
    (source / "note.md").write_text("mounted", encoding="utf-8")
    if target.with_name("mounted").exists():
        sys.exit(77)  # The case-variant sibling requires a case-sensitive filesystem.
    result = subprocess.run([mount, "--bind", str(source), str(target)], capture_output=True, text=True, timeout=5)
    if result.returncode:
        print(result.stderr, file=sys.stderr)
        if _mount_permission_unavailable(result.stderr):
            sys.exit(77)
        result.check_returncode()
    asyncio.run(_check_scoped_mutations(root))


def _mount_permission_unavailable(stderr: str) -> bool:
    return any(message in stderr.lower() for message in ("operation not permitted", "permission denied"))


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux bind mounts")
def test_scoped_disk_mutations_with_nested_bind_mount(tmp_path: Path) -> None:
    pytest.importorskip("watchdog")
    unshare = shutil.which("unshare")
    mount = shutil.which("mount")
    if unshare is None or mount is None:
        pytest.skip("requires unshare and mount")

    env = {**os.environ, "LC_ALL": "C"}
    namespace = [unshare, "--user", "--map-root-user", "--mount", "--propagation", "private", "--"]
    probe = subprocess.run(
        [*namespace, sys.executable, "-c", "pass"], env=env, capture_output=True, text=True, timeout=5
    )
    if probe.returncode and _mount_permission_unavailable(probe.stderr):
        pytest.skip(f"private mount namespace unavailable: {probe.stderr.strip()}")
    assert probe.returncode == 0, probe.stderr

    # The child's bind mount is confined to its namespace and both paths are under tmp_path.
    program = (
        "from pathlib import Path; import sys; "
        "from test.knowledge.test_disk_mounts import _run_bind_mount_test; "
        "_run_bind_mount_test(Path(sys.argv[1]), sys.argv[2])"
    )
    result = subprocess.run(
        [*namespace, sys.executable, "-c", program, str(tmp_path), mount],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip() or "bind-mount test requires a case-sensitive filesystem")
    assert result.returncode == 0, result.stderr
