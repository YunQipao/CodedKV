"""Independent in-memory node processes communicating over loopback TCP."""
import asyncio
from contextlib import asynccontextmanager, suppress
import multiprocessing
import struct

HEADER = struct.Struct("!I")
REQUEST = struct.Struct("!i")


async def node_server(address, objects, delay, unavailable):
    queue = asyncio.Lock()

    async def get(reader, writer):
        try:
            key, = REQUEST.unpack(await reader.readexactly(REQUEST.size))
            async with queue:
                if delay and key >= 0:
                    await asyncio.sleep(delay)
                payload = None if unavailable and key >= 0 else objects.get(key)
                writer.write(HEADER.pack(len(payload) if payload is not None else 0))
                if payload is not None:
                    writer.write(payload)
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_server(get, "127.0.0.1", 0)
    address.send(server.sockets[0].getsockname()[1])
    address.close()
    async with server:
        await server.serve_forever()


def start_node(address, objects, delay, unavailable):
    asyncio.run(node_server(address, objects, delay, unavailable))


@asynccontextmanager
async def nodes(storage, delays, missing):
    context = multiprocessing.get_context("spawn")
    processes, ports = [], []
    try:
        for index, objects in enumerate(storage):
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=start_node,
                                      args=(writer, objects, delays.get(index, 0), index in missing))
            process.start()
            processes.append(process)
            writer.close()
            with reader:
                if not reader.poll(10):
                    raise TimeoutError("store worker did not publish a port")
                ports.append(reader.recv())
        yield ports
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()


async def read(port, key):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(REQUEST.pack(key))
        await writer.drain()
        size, = HEADER.unpack(await reader.readexactly(HEADER.size))
        return bytearray(await reader.readexactly(size)) if size else None
    finally:
        writer.close()
        with suppress(ConnectionError):
            await writer.wait_closed()


class Slot:
    """Release requires drain acknowledgement even if the owner was cancelled."""

    def __init__(self):
        self.generation = 0
        self.owner = None
        self.cancelled = False
        self.pending = set()
        self.next_transfer = 0

    def reserve(self, owner):
        if self.owner is not None:
            raise ValueError("slot already owned")
        self.generation += 1
        self.owner, self.cancelled = owner, False
        return owner, self.generation

    def begin(self, ticket):
        if ticket != (self.owner, self.generation) or self.cancelled:
            raise ValueError("invalid transfer ticket")
        self.next_transfer += 1
        self.pending.add(self.next_transfer)
        return self.next_transfer

    def cancel(self, ticket):
        if ticket != (self.owner, self.generation):
            raise ValueError("invalid cancellation ticket")
        self.cancelled = True

    def complete(self, ticket, transfer):
        if ticket != (self.owner, self.generation) or transfer not in self.pending:
            return False
        self.pending.remove(transfer)
        return not self.cancelled

    def release(self, ticket):
        if ticket != (self.owner, self.generation) or self.pending:
            raise ValueError("slot awaiting transport drain")
        self.owner = None
