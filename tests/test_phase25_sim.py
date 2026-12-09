import unittest

from src.simulator.physical import Observations, Request, Simulator


class Phase25SimTests(unittest.TestCase):
    def run_case(self, absent, method="any_k"):
        model=Simulator(Observations({},(.3,),(.08,),(.12,)),seed=4096)
        request=Request(0,0.,[(i,) for i in range(6)],method,{},set(absent),
                        5.,1.,65536,1)
        model.submit(request)
        model.e.run()
        return request

    def test_parity_budget_and_bytes(self):
        exact = self.run_case([0,1])
        self.assertTrue(exact.result["pred_ok"])
        self.assertEqual(exact.result["decoded"],2)
        beyond = self.run_case([0,1,2])
        self.assertFalse(beyond.result["pred_ok"])
        self.assertEqual(beyond.bytes,3*65536)

    def test_delayed_reads_do_not_issue_parity_after_success(self):
        request=self.run_case([], "delayed")
        self.assertTrue(request.result["pred_ok"])
        self.assertEqual(request.issued,4)
