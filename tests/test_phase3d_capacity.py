import tempfile,json,unittest
from pathlib import Path
from scripts.phase3d_capacity import load,run

class CapacityIdentityTests(unittest.TestCase):
    def test_blocks_after_the_first_four_are_not_conflated(self):
        rows=[dict(input_length=6*512,output_length=3,timestamp=i,hash_ids=[1,2,3,4,5+i,10+i]) for i in range(2)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            data,_=load(p)
        self.assertEqual(data[0][3][:4],data[1][3][:4])
        self.assertNotEqual(data[0][3][4:],data[1][3][4:])

    def test_two_unavailable_nodes_are_not_cache_eviction(self):
        key=b'x';rows=[(512,4,i,[key]) for i in range(10)]
        placement={key:[0,1,2,3,4,5,0,1]}
        for policy in ('rs64','replica3'):
            result=run(rows,64*128,1,policy,417,1.,set(),placement)
            self.assertEqual(result['offered'],8)
            self.assertEqual(result['read_unavailable_pieces'],0)
            self.assertEqual(result['selective_recompute_tokens_proxy'],0)
            self.assertEqual(result['block_evictions'],0)
            self.assertLessEqual(result['resident_bytes'],result['budget_bytes'])
