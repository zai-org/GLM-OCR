"""Race the public task API with the backend's real SQLite workers."""

import asyncio
from threading import Event

import pytest


def upload(client, png_bytes):
    response = client.post(
        "/api/v1/tasks/upload",
        files={"file": ("page.png", png_bytes, "image/png")},
    )
    assert response.status_code == 201
    return response.json()["data"]["task_id"]


async def claim(task_id, worker_id, timeout=3600):
    from app.core.lock_manager import LockManager
    from app.db.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        task = await LockManager(db).acquire(task_id, worker_id, timeout)
        await db.commit()
        return task


def read_status(client, task_id):
    response = client.get(f"/api/v1/tasks/{task_id}")
    assert response.status_code == 200
    return response.json()["data"]


@pytest.mark.parametrize("outcome", ["success", "timeout", "invalid input"])
def test_cancel_while_ocr_is_in_flight(client, output_dir, png_bytes, monkeypatch, outcome):
    from app.core.ocr_client import LayoutAndOCRClient
    from app.core.worker import Worker

    started, resume = Event(), Event()

    async def recognize(self, image_path, **kwargs):
        started.set()
        assert await asyncio.to_thread(resume.wait, 10)
        if outcome != "success":
            raise RuntimeError(outcome)
        return [{"label": "text", "bbox_2d": [0, 0, 10, 10], "content": "late"}]

    monkeypatch.setattr(LayoutAndOCRClient, "process_single_image", recognize)
    task_id = upload(client, png_bytes)
    worker = Worker()
    task = client.portal.call(claim, task_id, worker.worker_id)
    assert task is not None
    processing = client.portal.start_task_soon(worker._process_task, task)
    url = f"/api/v1/tasks/{task_id}"
    try:
        assert started.wait(10)
        assert read_status(client, task_id)["status"] == "processing"
        response = client.delete(url)
        assert response.status_code == 200
        assert response.json()["data"]["status"] == "cancelled"
        cancelled = read_status(client, task_id)
    finally:
        resume.set()
        processing.result(timeout=10)

    final = read_status(client, task_id)
    assert final["status"] == "cancelled"
    assert final == cancelled
    assert final["worker_id"] is None
    assert final["retry_count"] == 0
    assert "full_markdown" not in final
    assert client.portal.call(claim, task_id, "next-worker") is None
    assert client.delete(url).status_code == 404
    assert worker.current_task_id is None
    assert worker.metrics.tasks_completed == worker.metrics.tasks_failed == 0


def test_retry_and_completion_can_still_win_before_cancel(
    client, output_dir, png_bytes, monkeypatch
):
    from app.core.ocr_client import LayoutAndOCRClient
    from app.core.worker import Worker

    calls = 0

    async def recognize(self, image_path, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("timeout")
        return [{"label": "text", "bbox_2d": [0, 0, 10, 10], "content": "retry"}]

    monkeypatch.setattr(LayoutAndOCRClient, "process_single_image", recognize)
    task_id = upload(client, png_bytes)
    worker = Worker()
    for expected in ("pending", "completed"):
        task = client.portal.call(claim, task_id, worker.worker_id)
        assert task is not None
        client.portal.call(worker._process_task, task)
        state = read_status(client, task_id)
        assert state["status"] == expected
        assert state["retry_count"] == 1
        assert state["worker_id"] is None
    assert state["full_markdown"].strip() == "retry"
    assert client.delete(f"/api/v1/tasks/{task_id}").status_code == 404
    assert read_status(client, task_id) == state


def test_cancel_after_expired_task_was_selected(client, output_dir, png_bytes):
    from app.core.recovery_handler import RecoveryHandler
    from app.db.database import AsyncSessionLocal
    from app.repository.task import TaskRepository

    task_id = upload(client, png_bytes)
    expired = client.portal.call(claim, task_id, "old-worker", -1)
    assert expired is not None
    assert client.delete(f"/api/v1/tasks/{task_id}").status_code == 200
    cancelled = read_status(client, task_id)

    async def recover():
        async with AsyncSessionLocal() as db:
            repo = TaskRepository(db)
            await RecoveryHandler(repo)._recover_single_task(expired, "lock_expired")
            await repo.update_task_progress(task_id, 91.0, "late progress")
            await db.commit()

    client.portal.call(recover)
    assert read_status(client, task_id) == cancelled
    assert client.portal.call(claim, task_id, "next-worker") is None


@pytest.mark.parametrize("worker_finishes", [False, True])
def test_recovery_snapshot_respects_completion(
    client, output_dir, png_bytes, monkeypatch, worker_finishes
):
    from app.core.ocr_client import LayoutAndOCRClient
    from app.core.recovery_handler import RecoveryHandler
    from app.core.worker import Worker
    from app.db.database import AsyncSessionLocal
    from app.repository.task import TaskRepository

    async def recognize(self, image_path, **kwargs):
        return [{"label": "text", "bbox_2d": [0, 0, 500, 200], "content": "done"}]

    monkeypatch.setattr(LayoutAndOCRClient, "process_single_image", recognize)
    task_id = upload(client, png_bytes)
    worker = Worker()
    task = client.portal.call(claim, task_id, worker.worker_id, -1)
    assert task is not None

    async def scan():
        async with AsyncSessionLocal() as db:
            rows = await TaskRepository(db).get_expired_locks()
            return next(row for row in rows if row.task_id == task_id)

    async def recover(snapshot):
        async with AsyncSessionLocal() as db:
            handler = RecoveryHandler(TaskRepository(db))
            await handler._recover_single_task(snapshot, "lock_expired")
            await db.commit()

    snapshot = client.portal.call(scan)
    if worker_finishes:
        client.portal.call(worker._process_task, task)
        assert read_status(client, task_id)["full_markdown"].strip() == "done"
    client.portal.call(recover, snapshot)
    state = read_status(client, task_id)
    response = client.delete(f"/api/v1/tasks/{task_id}")
    if worker_finishes:
        assert response.status_code == 404
        assert state["status"] == "completed"
        assert read_status(client, task_id)["full_markdown"].strip() == "done"
    else:
        assert state["status"] == "pending"
        assert state["retry_count"] == 1
        assert response.status_code == 200
        assert read_status(client, task_id)["status"] == "cancelled"


@pytest.mark.parametrize("legacy_status", ["pending", "cancelled"])
def test_cancelled_task_does_not_serve_a_previous_result(
    client, output_dir, png_bytes, legacy_status
):
    from app.db.database import AsyncSessionLocal
    from app.repository.task import TaskRepository

    task_id = upload(client, png_bytes)
    path = output_dir / task_id / "merged.json"
    previous = '{"full_markdown": "previous", "layout": [], "metadata": {}}'
    path.write_text(previous, encoding="utf-8")

    async def seed_previous_result():
        async with AsyncSessionLocal() as db:
            await TaskRepository(db).update_task_status(
                task_id, legacy_status, result_file_path=str(path), result={"old": True}
            )
            await db.commit()

    async def read_row():
        async with AsyncSessionLocal() as db:
            return await TaskRepository(db).get_by_task_id(task_id)

    # Older versions could leave the previous attempt's result on a reset row.
    client.portal.call(seed_previous_result)
    if legacy_status == "pending":
        assert client.delete(f"/api/v1/tasks/{task_id}").status_code == 200
    state = read_status(client, task_id)
    assert state["status"] == "cancelled"
    assert not {"full_markdown", "layout", "metadata"}.intersection(state)
    if legacy_status == "pending":
        row = client.portal.call(read_row)
        assert row.result_file_path is None
        assert row.result is None
    assert path.read_text(encoding="utf-8") == previous
