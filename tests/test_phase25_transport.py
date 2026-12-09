import asyncio
import os
from pathlib import Path
import unittest

from src.coding.isal import Codec, VerifiedStripe
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve


class Phase25CodingTests(unittest.TestCase):
    def test_immutable_receipts_are_verified_once_and_reconstruct(self):
        codec = Codec(Path(os.environ["CODEDKV_ISAL"]),6,4)
        source = [bytes((i,0,255))*2037 for i in range(4)]
        manifest, shards = codec.encode("stable",source)
        read = VerifiedStripe(codec,manifest,"stable")
        damaged = bytearray(shards[1].payload)
        damaged[-1] ^= 1
        self.assertFalse(read.accept(1,bytes(damaged)))
        with self.assertRaises(TypeError):
            read.accept(1,shards[1].payload)
        for shard in shards[1:4]:
            self.assertTrue(read.accept(shard.index,bytes(shard.payload)))
        self.assertFalse(read.accept(1,bytes(shards[1].payload)))
        with self.assertRaisesRegex(ValueError,"independent"):
            read.recover()
        self.assertTrue(read.accept(5,bytes(shards[5].payload)))
        recovered = read.recover()
        self.assertEqual([recovered[i] for i in range(4)],source)
        self.assertEqual(len(codec.decode_tables),1)


class Phase25TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_started_reply_drains_while_queued_request_cancels(self):
        async with persistent_nodes([{1:b"data",2:b"other"}],lanes_per_node=1) as group:
            lane=group[0][0]
            first=asyncio.Event()
            queued=asyncio.Event()
            started=asyncio.create_task(lane.batch([(1,35,False)],first))
            for _ in range(100):
                if lane.lock.locked():
                    break
                await asyncio.sleep(.001)
            q=asyncio.create_task(lane.batch([(2,0,False)],queued))
            await asyncio.sleep(.004)
            first.set()
            queued.set()
            self.assertEqual((await started)[0].payload,b"data")
            self.assertEqual((await q)[0].disposition,"cancelled_before_send")
            self.assertEqual((await lane.batch([(2,0,False)],asyncio.Event()))[0].payload,b"other")

    async def test_policy_refuses_beyond_parity_and_keeps_exact_originals(self):
        codec=Codec(Path(os.environ["CODEDKV_ISAL"]),6,4)
        originals=[bytes([i])*1000 for i in range(4)]
        store,objects,_=layout(codec,[originals],"any_k",417)
        async with persistent_nodes(store) as lanes:
            result=await retrieve(lanes,codec,objects[0],"any_k",{}, {0,1},
                                 timeout_ms=80,hedge_ms=2)
            await result.drain()
            self.assertEqual([result.originals[i] for i in range(4)],originals)
            result=await retrieve(lanes,codec,objects[0],"any_k",{}, {0,1,2},
                                 timeout_ms=80,hedge_ms=2)
            await result.drain()
            self.assertLess(len(result.originals),4)

    async def test_admission_read_cancellation_drains_started_rpc(self):
        codec = Codec(Path(os.environ["CODEDKV_ISAL"]), 6, 4)
        originals = [bytes([i])*1000 for i in range(4)]
        store, (obj,), _ = layout(codec, [originals], "query_hole", 417)
        async with persistent_nodes(store) as lanes:
            slow = {p[0]: 45 for p in obj.placements}
            active = asyncio.create_task(retrieve(lanes, codec, obj, "query_hole", slow, set(),
                                                 timeout_ms=200, hedge_ms=5,
                                                 retain_until_admission=True))
            for _ in range(100):
                if any(lane.inflight for group in lanes for lane in group):
                    break
                await asyncio.sleep(.001)
            active.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await active
            self.assertFalse(any(lane.inflight for group in lanes for lane in group))
            read = await retrieve(lanes, codec, obj, "query_hole", {}, set(),
                                  timeout_ms=200, hedge_ms=5)
            await read.drain()
            self.assertEqual([read.originals[i] for i in range(4)], originals)
