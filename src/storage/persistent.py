"""Persistent, framed loopback nodes with transport timing and safe queued cancellation."""
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
import multiprocessing
import struct
import time

COUNT = struct.Struct("!H")
REQUEST = struct.Struct("!iBB")
HEADER = struct.Struct("!IQQQ")


async def serve(address, objects):
    lock = asyncio.Lock()

    async def connection(reader, writer):
        try:
            while True:
                count, = COUNT.unpack(await reader.readexactly(COUNT.size))
                if not 1 <= count <= 32:
                    return
                request = await reader.readexactly(count * REQUEST.size)
                queued = time.monotonic_ns()
                async with lock:
                    start = time.monotonic_ns()
                    for key, delay_ms, absent in REQUEST.iter_unpack(request):
                        if delay_ms:
                            await asyncio.sleep(delay_ms / 1000)
                        payload = None if absent else objects.get(key)
                        writer.write(HEADER.pack(0 if payload is None else len(payload),
                                                 queued, start, time.monotonic_ns()))
                        if payload is not None:
                            writer.write(payload)
                        await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_server(connection, "127.0.0.1", 0)
    address.send(server.sockets[0].getsockname()[1])
    address.close()
    async with server:
        await server.serve_forever()


def start(address, objects):
    asyncio.run(serve(address, objects))


@dataclass(frozen=True)
class Receipt:
    payload: bytes | None
    requested_ns: int
    wire_ns: int | None
    node_queued_ns: int | None
    node_started_ns: int | None
    node_ready_ns: int | None
    received_ns: int
    disposition: str


class Lane:
    def __init__(self, port, reuse):
        self.port = port
        self.reuse = reuse
        self.lock = asyncio.Lock()
        self.socket = None
        self.inflight = 0

    async def close(self):
        if self.socket is not None:
            _, writer = self.socket
            self.socket = None
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def open(self):
        if self.socket is None:
            self.socket = await asyncio.open_connection("127.0.0.1", self.port)
        return self.socket

    async def batch(self, entries, cancel, hard_timeout=2.):
        submitted = time.monotonic_ns()
        self.inflight += 1
        try:
            async with self.lock:
                if cancel.is_set():
                    return [Receipt(None, submitted, None, None, None, None,
                                    time.monotonic_ns(), "cancelled_before_send") for _ in entries]
                sent = None
                try:
                    async with asyncio.timeout(hard_timeout):
                        reader, writer = await self.open()
                        sent = time.monotonic_ns()
                        writer.write(COUNT.pack(len(entries)) + b"".join(
                            REQUEST.pack(*entry) for entry in entries))
                        await writer.drain()
                        result = []
                        for _ in entries:
                            size, queued, start, ready = HEADER.unpack(await reader.readexactly(HEADER.size))
                            data = await reader.readexactly(size) if size else None
                            result.append(Receipt(data, submitted, sent, queued, start, ready,
                                                  time.monotonic_ns(), "received" if data else "missing"))
                        return result
                except (OSError, TimeoutError, asyncio.IncompleteReadError):
                    await self.close()
                    return [Receipt(None, submitted, sent, None, None, None,
                                    time.monotonic_ns(), "transport_error") for _ in entries]
                finally:
                    if not self.reuse:
                        await self.close()
        finally:
            self.inflight -= 1


@asynccontextmanager
async def persistent_nodes(storage, reuse=True, lanes_per_node=2):
    context = multiprocessing.get_context("spawn")
    nodes, lanes = [], []
    try:
        for objects in storage:
            receiver, publisher = context.Pipe(duplex=False)
            process = context.Process(target=start, args=(publisher, objects))
            process.start()
            nodes.append(process)
            publisher.close()
            with receiver:
                if not receiver.poll(30):
                    raise TimeoutError("storage worker did not announce port")
                port = receiver.recv()
            lanes.append([Lane(port, reuse) for _ in range(lanes_per_node)])
        if reuse:
            for group in lanes:
                await asyncio.gather(*(lane.open() for lane in group))
        yield lanes
    finally:
        await asyncio.gather(*(lane.close() for group in lanes for lane in group))
        for process in nodes:
            if process.is_alive():
                process.terminate()
        for process in nodes:
            process.join(4)
            if process.is_alive():
                process.kill()
                process.join()
