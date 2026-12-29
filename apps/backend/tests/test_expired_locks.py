from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def _expired_task(i, count):
    from app.models.task import Task, TaskStatus

    return Task(
        task_id=str(i),
        document_id=str(i),
        original_filename="page.png",
        file_type="png",
        file_size=1,
        file_path="page.png",
        processing_mode="pipeline",
        status=TaskStatus.PROCESSING,
        worker_id="old-worker",
        retry_count=count,
        max_retries=3,
        lock_expires_at=datetime.now(UTC) - timedelta(minutes=5),
    )


@pytest.mark.parametrize(
    "retries,expected,requeued",
    [
        ([3], [("dead_letter", 3)], 0),
        ([3, 3], [("dead_letter", 3), ("dead_letter", 3)], 0),
        ([3, 0], [("dead_letter", 3), ("pending", 1)], 1),
        ([2], [("pending", 3)], 1),
        ([], [], 0),
    ],
)
def test_recover_expired_locks(client, retries, expected, requeued):
    from app.core.lock_manager import LockManager
    from app.models.task import Task

    async def recover():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Task.__table__.create)

            sessions = async_sessionmaker(engine)
            async with sessions.begin() as db:
                for i, count in enumerate(retries):
                    db.add(_expired_task(i, count))

            async with sessions() as db:
                assert await LockManager(db).recover_expired_locks() == requeued

            # The monitor closes its session without committing a second time.
            async with sessions() as db:
                states = await db.execute(
                    select(Task.status, Task.retry_count).order_by(Task.id)
                )
                assert states.all() == expected
                assert await LockManager(db).recover_expired_locks() == 0
                for i, (status, _) in enumerate(expected):
                    if status == "dead_letter":
                        assert not await LockManager(db).release(str(i), "old-worker")
        finally:
            await engine.dispose()

    client.portal.call(recover)


@pytest.mark.parametrize("retries", [0, 3])
@pytest.mark.parametrize("action", ["complete", "renew", "reacquire"])
def test_worker_wins_after_expiry_scan(client, tmp_path, retries, action):
    from app.core.lock_manager import LockManager
    from app.models.task import Task, TaskStatus

    async def recover():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'race.db'}")
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Task.__table__.create)

            sessions = async_sessionmaker(engine)
            async with sessions.begin() as db:
                db.add(_expired_task(0, retries))

            async with sessions() as db:
                monitor = LockManager(db)
                scan = monitor.task_repo.get_expired_locks

                async def scan_then_update(limit):
                    rows = await scan(limit)
                    assert len(rows) == 1
                    # A second connection commits before the monitor acts.
                    async with sessions.begin() as worker:
                        locks = LockManager(worker)
                        if action == "complete":
                            assert await locks.release("0", "old-worker")
                        elif action == "renew":
                            assert await locks.renew("0", "old-worker")
                        else:
                            assert await locks.acquire("0", "new-worker")
                    return rows

                monitor.task_repo.get_expired_locks = scan_then_update
                assert await monitor.recover_expired_locks() == 0

            async with sessions() as db:
                task = await db.scalar(select(Task))
                assert task.retry_count == retries
                if action == "complete":
                    assert task.status == TaskStatus.COMPLETED
                    assert task.worker_id is None
                else:
                    assert task.status == TaskStatus.PROCESSING
                    owner = "old-worker" if action == "renew" else "new-worker"
                    assert task.worker_id == owner
                    assert not await LockManager(db).task_repo.get_expired_locks()
        finally:
            await engine.dispose()

    client.portal.call(recover)
