import asyncio
import unittest

from utilitypack.modules.concurrency.coroutine import consume_coroutines


class CoroutineGeneratorConsumerTest(unittest.TestCase):
    async def _run_collect(self, gen, concurrent_num, keep_order):
        return [r async for r in consume_coroutines(gen, concurrent_num, keep_order)]

    def test_keep_order(self):
        async def coro(value, delay):
            await asyncio.sleep(delay)
            return value

        async def main():
            r = await self._run_collect(
                (coro(i, 0.1 * (5 - i)) for i in range(5)), 3, True
            )
            self.assertEqual(r, [0, 1, 2, 3, 4])

        asyncio.run(main())

    def test_not_keep_order(self):
        async def coro(value, delay):
            await asyncio.sleep(delay)
            return value

        async def main():
            r = await self._run_collect(
                (coro(i, 0.1 * (5 - i)) for i in range(5)), 3, False
            )
            self.assertEqual(sorted(r), [0, 1, 2, 3, 4])
            self.assertNotEqual(r, [0, 1, 2, 3, 4])

        asyncio.run(main())

    def test_async_generator_input(self):
        async def coro(value, delay):
            await asyncio.sleep(delay)
            return value

        async def agen_factory():
            for i in range(5):
                yield coro(i, 0.1 * (5 - i))
                await asyncio.sleep(0.01)

        async def main():
            r = await self._run_collect(agen_factory(), 2, True)
            self.assertEqual(r, [0, 1, 2, 3, 4])

        asyncio.run(main())

    def test_concurrency_limited(self):
        running = 0
        max_running = 0

        async def tracked(i):
            nonlocal running, max_running
            running += 1
            max_running = max(max_running, running)
            await asyncio.sleep(0.05)
            running -= 1
            return i

        async def main():
            r = await self._run_collect((tracked(i) for i in range(6)), 2, True)
            self.assertEqual(r, [0, 1, 2, 3, 4, 5])
            self.assertLessEqual(max_running, 2)

        asyncio.run(main())

    def test_exception_propagation(self):
        async def failing():
            await asyncio.sleep(0.01)
            raise ValueError("boom")

        async def main():
            with self.assertRaises(ValueError) as ctx:
                await self._run_collect((failing() for _ in range(3)), 2, False)
            self.assertEqual(str(ctx.exception), "boom")

        asyncio.run(main())

    def test_early_close(self):
        async def coro(value, delay):
            await asyncio.sleep(delay)
            return value

        async def main():
            agen = consume_coroutines((coro(i, 0.05) for i in range(10)), 3, True)
            first = await agen.__anext__()
            self.assertEqual(first, 0)
            await agen.aclose()

        asyncio.run(main())


if __name__ == "__main__":
    unittest.main()
