import tempfile,unittest
from pathlib import Path
from meiqx.state import TaskStore
class Tests(unittest.TestCase):
 def test_recovery(self):
  with tempfile.TemporaryDirectory() as d:
   s=TaskStore(str(Path(d)/"q.db")); s.enqueue("x","demo",{"a":1}); s.set_status("x","running"); s.recover_interrupted(); self.assertEqual(s.next_queued()["id"],"x"); s.close()
 def test_summary_counts_tasks_and_recent_items(self):
  with tempfile.TemporaryDirectory() as d:
   s=TaskStore(str(Path(d)/"q.db"))
   s.enqueue("one","coder",{"x":1})
   s.enqueue("two","researcher",{"x":2})
   s.set_status("one","completed",result={"ok":True})
   summary=s.summary(limit=5)
   self.assertEqual(summary["counts"]["queued"],1)
   self.assertEqual(summary["counts"]["completed"],1)
   self.assertEqual(summary["total"],2)
   self.assertEqual(len(summary["recent"]),2)
   s.close()

if __name__=="__main__": unittest.main()
