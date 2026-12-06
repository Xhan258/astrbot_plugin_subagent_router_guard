import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import background  # noqa: E402
from background import JobBook, JobScope  # noqa: E402


def test_close_returns_even_if_work_refuses_cancellation():
    async def scenario():
        book = JobBook()
        entered, interrupted, release = (asyncio.Event() for _ in range(3))
        sent = []

        async def work(job):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                interrupted.set()
                await release.wait()
            return "late result"

        async def notify(job):
            sent.append(job.result)

        job = book.start(JobScope("a", "b", "c"), "worker", work, notify, timeout=30)
        await entered.wait()
        close = asyncio.create_task(book.close())
        try:
            await asyncio.wait_for(interrupted.wait(), 0.5)
            done, _ = await asyncio.wait({close}, timeout=0.1)
            assert close in done, "unloading must not wait until stubborn work returns"
            assert not job.task.done()
        finally:
            release.set()
            await asyncio.gather(close, job.task)
        assert job.state == "cancelled" and not job.result
        assert job.notification == "skipped" and sent == []

    with patch.object(background, "SHUTDOWN_GRACE", 0.01):
        asyncio.run(scenario())


def test_owner_can_stop_across_conversations_without_read_access():
    async def scenario(all_jobs):
        book = JobBook()
        owner = JobScope("p:GroupMessage:g", "alice", "old")
        current = JobScope(owner.umo, "alice", "new")
        peer = JobScope(owner.umo, "bob", "new")
        other_group = JobScope("p:GroupMessage:other", "alice", "new")

        async def work(job) -> str:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def notify(job):
            pass

        try:
            first = book.start(owner, "worker", work, notify, timeout=30)
            second = book.start(current, "worker", work, notify, timeout=30)
            assert book.get(current, first.id) is None
            assert first not in book.list(current)
            assert not book.cancel(peer, first.id)
            assert not book.cancel(other_group, first.id)
            if all_jobs:
                assert book.stop(current) == 2
            else:
                assert book.cancel(current, first.id)
                assert second.state == "running"
            await asyncio.gather(first.task, return_exceptions=True)
            assert first.state == "cancelled"
        finally:
            await book.close()

    for all_jobs in (False, True):
        asyncio.run(scenario(all_jobs))


def test_drain_cancels_notification_already_in_progress():
    async def scenario():
        book = JobBook()
        started = asyncio.Event()
        closed = asyncio.Event()

        async def work(job):
            return "done"

        async def notify(job):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        job = book.start(JobScope("a", "b", None), "worker", work, notify, timeout=1)
        await started.wait()
        await book.close()
        assert job.task.done() and closed.is_set()
        assert job.notification == "skipped"

    asyncio.run(scenario())


def test_concurrent_jobs_are_scoped_and_independently_cancelled():
    async def scenario():
        book = JobBook()
        owner = JobScope('platform:GroupMessage:one', 'alice', 'conversation')
        peer = JobScope(owner.umo, 'bob', owner.conversation_id)
        other = JobScope(owner.umo, 'alice', 'another-conversation')
        release = asyncio.Event()
        started = []
        ended = []

        async def work(job):
            started.append(job.id)
            try:
                await release.wait()
                return 'only the owner can read this'
            finally:
                ended.append(job.id)

        async def notify(job):
            pass

        first = book.start(owner, 'worker', work, notify, timeout=2)
        second = book.start(owner, 'worker', work, notify, timeout=2)
        await asyncio.sleep(0)
        assert started == [first.id, second.id]
        assert book.get(peer, first.id) is None
        assert book.get(other, first.id) is None
        assert not book.cancel(peer, first.id)
        assert book.cancel(owner, first.id)
        assert not book.cancel(owner, first.id)
        release.set()
        await asyncio.gather(first.task, second.task)
        assert first.state == 'cancelled'
        assert second.state == 'completed'
        assert second.result == 'only the owner can read this'
        assert set(ended) == {first.id, second.id}
        assert book.list(peer) == []
        await book.close()

    asyncio.run(scenario())


def test_timeout_failure_stop_all_and_unload():
    async def scenario():
        book = JobBook()
        owner = JobScope('platform:FriendMessage:a', 'a', 'cid')
        other = JobScope('platform:FriendMessage:b', 'b', 'cid')
        sent = []

        async def wait_forever(job) -> str:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def fail(job):
            raise ValueError('do not expose private exception')

        async def notify(job):
            sent.append((job.id, job.state))

        expired = book.start(owner, 'worker', wait_forever, notify, timeout=0.01)
        failed = book.start(owner, 'worker', fail, notify, timeout=1)
        running = book.start(owner, 'worker', wait_forever, notify, timeout=2)
        peer = book.start(other, 'worker', wait_forever, notify, timeout=2)
        await asyncio.gather(expired.task, failed.task)
        assert (expired.state, failed.state) == ('timed_out', 'failed')
        assert (expired.id, 'timed_out') in sent
        assert (failed.id, 'failed') in sent
        assert 'private exception' not in failed.result
        assert book.stop(owner) == 1
        await running.task
        assert running.state == 'cancelled'
        assert peer.state == 'running'
        await book.close()
        assert peer.task.done() and peer.state == 'cancelled'
        assert book.closed and not book.list(owner)

    asyncio.run(scenario())
