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

 def test_migrates_existing_database_with_metrics_columns(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/"legacy.db"
   import sqlite3
   db=sqlite3.connect(path)
   db.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, model TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.execute("CREATE TABLE pipeline_runs (id TEXT PRIMARY KEY, workflow TEXT NOT NULL, status TEXT NOT NULL, input_payload TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.execute("CREATE TABLE pipeline_steps (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, step_index INTEGER NOT NULL, name TEXT NOT NULL, model TEXT NOT NULL, status TEXT NOT NULL, input_payload TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.commit(); db.close()
   s=TaskStore(str(path))
   task_columns={row[1] for row in s.db.execute("PRAGMA table_info(tasks)")}
   step_columns={row[1] for row in s.db.execute("PRAGMA table_info(pipeline_steps)")}
   self.assertIn("metrics",task_columns)
   self.assertIn("metrics",step_columns)
   s.close()

 def test_recent_model_metrics_combines_tasks_and_pipeline_stages_by_profile(self):
  with tempfile.TemporaryDirectory() as d:
   s=TaskStore(str(Path(d)/"q.db"))
   fingerprint="profile-a"
   s.enqueue("task","coder",{"_meiqx_user_payload":"x"})
   s.set_status("task","completed",result={"ok":True},metrics={
    "model_profile_fingerprint":fingerprint,"context_tokens":2048,
    "process_tree_peak_rss_mb":1800
   })
   s.create_pipeline("run","coding-review","x")
   s.create_pipeline_step("step","run",0,"coder","coder","x")
   s.set_pipeline_step("step","completed",result={"ok":True},metrics={
    "model_profile_fingerprint":fingerprint,"context_tokens":1024,
    "process_tree_peak_rss_mb":1500
   })
   history=s.recent_model_metrics("coder",fingerprint,10)
   self.assertEqual(len(history),2)
   self.assertEqual({item["context_tokens"] for item in history},{1024,2048})
   self.assertEqual(s.recent_model_metrics("coder","other-profile",10),[])
   s.close()


 def test_benchmark_results_are_saved_and_filtered_by_model(self):
  with tempfile.TemporaryDirectory() as d:
   s=TaskStore(str(Path(d)/"q.db"))
   compatibility={"fingerprint":"compat-a","context_tokens":1024,
                  "runtime":{"quantization":"Q4_K_M"}}
   models=[
    {"model":"coder","model_profile_fingerprint":"profile-a",
     "benchmark_compatibility":compatibility,"rubric_score_percent":90,
     "scored_cases":4,"failed_cases":0},
    {"model":"reviewer","model_profile_fingerprint":"profile-b",
     "benchmark_compatibility":compatibility,"rubric_score_percent":80,
     "scored_cases":4,"failed_cases":0},
   ]
   s.save_benchmark_model_results(
    "run-a",{"sha256":"a"*64,"name":"test-suite"},"device-a",models
   )
   all_rows=s.benchmark_history(limit=10)
   self.assertEqual(len(all_rows),2)
   self.assertEqual({x["model"] for x in all_rows},{"coder","reviewer"})
   self.assertEqual(all_rows[0]["compatibility_fingerprint"],"compat-a")
   self.assertEqual(s.benchmark_history(models=["coder"]),[
    next(x for x in all_rows if x["model"]=="coder")
   ])
   self.assertEqual(s.benchmark_history(models=["missing"]),[])
   s.close()

 def test_benchmark_results_migrate_into_existing_database(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/"legacy.db"
   import sqlite3
   db=sqlite3.connect(path)
   db.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, model TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.execute("CREATE TABLE pipeline_runs (id TEXT PRIMARY KEY, workflow TEXT NOT NULL, status TEXT NOT NULL, input_payload TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.execute("CREATE TABLE pipeline_steps (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, step_index INTEGER NOT NULL, name TEXT NOT NULL, model TEXT NOT NULL, status TEXT NOT NULL, input_payload TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
   db.commit(); db.close()
   s=TaskStore(str(path))
   columns={row[1] for row in s.db.execute("PRAGMA table_info(benchmark_model_results)")}
   self.assertIn("compatibility_fingerprint",columns)
   self.assertEqual(s.benchmark_history(),[])
   s.close()

if __name__=="__main__": unittest.main()
