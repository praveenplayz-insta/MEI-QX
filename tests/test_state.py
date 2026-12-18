import tempfile,unittest
from pathlib import Path
from meiqx.state import TaskStore
class Tests(unittest.TestCase):
 def test_recovery(self):
  with tempfile.TemporaryDirectory() as d:
   s=TaskStore(str(Path(d)/"q.db")); s.enqueue("x","demo",{"a":1}); s.set_status("x","running"); s.recover_interrupted(); self.assertEqual(s.next_queued()["id"],"x"); s.close()
if __name__=="__main__": unittest.main()
