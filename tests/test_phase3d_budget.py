import multiprocessing
import os
from pathlib import Path
import tempfile
import unittest

from scripts.phase3d_budget import registry

def reserve(folder,peak,start,finish,answer):
    start.wait(10)
    with registry(Path(folder),0) as active:
        admitted=sum(x['peak_mib'] for x in active.values())+peak<=100
        if admitted:active[str(os.getpid())]={'peak_mib':peak}
    answer.put(admitted)
    finish.wait(10)
    with registry(Path(folder),0) as active:active.pop(str(os.getpid()),None)

class BudgetTests(unittest.TestCase):
    def test_atomic_promises_prevent_overcommit_without_device_exclusivity(self):
        context=multiprocessing.get_context('spawn')
        for peak,expected in ((70,1),(30,2)):
            with self.subTest(peak=peak),tempfile.TemporaryDirectory() as folder:
                start,finish=context.Event(),context.Event();answer=context.Queue()
                children=[context.Process(target=reserve,args=(folder,peak,start,finish,answer)) for _ in range(2)]
                try:
                    for child in children:child.start()
                    start.set();accepted=[answer.get(timeout=15) for _ in children]
                    self.assertEqual(sum(accepted),expected)
                    with registry(Path(folder),0) as active:self.assertEqual(len(active),expected)
                finally:
                    finish.set()
                    for child in children:
                        child.join(15)
                        if child.is_alive():child.terminate();child.join()
                self.assertTrue(all(child.exitcode==0 for child in children))
                with registry(Path(folder),0) as active:self.assertFalse(active)
