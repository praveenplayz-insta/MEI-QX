import json, sqlite3, time
from pathlib import Path

class TaskStore:
    def __init__(self,path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path,timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, model TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL, updated REAL NOT NULL)")
        self.db.commit()
    def enqueue(self,task_id,model,payload):
        now=time.time(); self.db.execute("INSERT INTO tasks(id,model,payload,status,created,updated) VALUES(?,?,?,'queued',?,?)",(task_id,model,json.dumps(payload),now,now)); self.db.commit()
    def next_queued(self):
        r=self.db.execute("SELECT id,model,payload FROM tasks WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        return None if not r else {"id":r[0],"model":r[1],"payload":json.loads(r[2])}
    def set_status(self,task_id,status,result=None,error=None):
        self.db.execute("UPDATE tasks SET status=?,result=?,error=?,updated=? WHERE id=?",(status,json.dumps(result) if result is not None else None,error,time.time(),task_id)); self.db.commit()
    def recover_interrupted(self):
        self.db.execute("UPDATE tasks SET status='queued',updated=? WHERE status='running'",(time.time(),)); self.db.commit()
    def close(self): self.db.close()
