from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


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
    from app.models.task import Task, TaskStatus

    async def recover():
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Task.__table__.create)

            sessions = async_sessionmaker(engine)
            async with sessions.begin() as db:
                for i, count in enumerate(retries):
                    db.add(
                        Task(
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
                    )

            async with sessions() as db:
                assert await LockManager(db).recover_expired_locks() == requeued

            # The monitor closes its session without committing a second time.
            async with sessions() as db:
                states = await db.execute(
                    select(Task.status, Task.retry_count).order_by(Task.id)
                )
                assert states.all() == expected
                assert await LockManager(db).recover_expired_locks() == 0
        finally:
            await engine.dispose()

    client.portal.call(recover)
