"""SQLite persistence for queued tasks and multi-stage workflows."""

import json
import sqlite3
import time
from pathlib import Path


class TaskStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                error TEXT,
                metrics TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL
            )
            """
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                id TEXT PRIMARY KEY,
                workflow TEXT NOT NULL,
                status TEXT NOT NULL,
                input_payload TEXT NOT NULL,
                result TEXT,
                error TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL
            )
            """
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_steps (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                name TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                input_payload TEXT NOT NULL,
                result TEXT,
                error TEXT,
                metrics TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL,
                FOREIGN KEY(run_id) REFERENCES pipeline_runs(id)
            )
            """
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS idx_pipeline_steps_run "
            "ON pipeline_steps(run_id, step_index)"
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS benchmark_model_results (
                run_id TEXT NOT NULL,
                model TEXT NOT NULL,
                model_profile_fingerprint TEXT NOT NULL,
                compatibility_fingerprint TEXT,
                suite_sha256 TEXT NOT NULL,
                suite_name TEXT NOT NULL,
                environment_fingerprint TEXT NOT NULL,
                context_tokens INTEGER,
                quantization TEXT,
                summary TEXT NOT NULL,
                created REAL NOT NULL,
                PRIMARY KEY(run_id, model)
            )
            """
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS idx_benchmark_compatibility "
            "ON benchmark_model_results(compatibility_fingerprint, model, created)"
        )
        self._ensure_column("tasks", "metrics")
        self._ensure_column("pipeline_steps", "metrics")
        self.db.commit()

    def _ensure_column(self, table, column):
        columns = {
            row[1] for row in self.db.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")

    @staticmethod
    def _dump(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    @staticmethod
    def _load(value):
        return json.loads(value) if value is not None else None

    def enqueue(self, task_id, model, payload):
        now = time.time()
        self.db.execute(
            "INSERT INTO tasks(id,model,payload,status,created,updated) "
            "VALUES(?,?,?,'queued',?,?)",
            (task_id, model, self._dump(payload), now, now),
        )
        self.db.commit()

    def next_queued(self):
        row = self.db.execute(
            "SELECT id,model,payload FROM tasks "
            "WHERE status='queued' ORDER BY created LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return {"id": row[0], "model": row[1], "payload": self._load(row[2])}

    def set_status(self, task_id, status, result=None, error=None, metrics=None):
        self.db.execute(
            "UPDATE tasks SET status=?,result=?,error=?,metrics=?,updated=? WHERE id=?",
            (
                status,
                self._dump(result) if result is not None else None,
                error,
                self._dump(metrics) if metrics is not None else None,
                time.time(),
                task_id,
            ),
        )
        self.db.commit()

    def recover_interrupted(self):
        self.db.execute(
            "UPDATE tasks SET status='queued',updated=? WHERE status='running'",
            (time.time(),),
        )
        self.db.commit()

    def summary(self, limit=10):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        counts = {name: 0 for name in ("queued", "running", "completed", "failed")}
        for status, count in self.db.execute(
            "SELECT status, COUNT(*) FROM tasks GROUP BY status"
        ).fetchall():
            counts[status] = count
        rows = self.db.execute(
            "SELECT id, model, status, created, updated, error, metrics "
            "FROM tasks ORDER BY created DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        recent = [
            {
                "id": row[0],
                "model": row[1],
                "status": row[2],
                "created": row[3],
                "updated": row[4],
                "error": row[5],
                "metrics": self._load(row[6]),
            }
            for row in rows
        ]
        return {"counts": counts, "total": sum(counts.values()), "recent": recent}

    def recent_model_metrics(self, model, profile_fingerprint, limit=10):
        """Return recent successful measurements for one exact model profile."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        rows = self.db.execute(
            """
            SELECT metrics, updated FROM (
                SELECT metrics, updated FROM tasks
                WHERE model=? AND status='completed' AND metrics IS NOT NULL
                UNION ALL
                SELECT metrics, updated FROM pipeline_steps
                WHERE model=? AND status='completed' AND metrics IS NOT NULL
            )
            ORDER BY updated DESC LIMIT ?
            """,
            (model, model, limit * 3),
        ).fetchall()
        history = []
        for raw_metrics, _updated in rows:
            metrics = self._load(raw_metrics)
            if (
                isinstance(metrics, dict)
                and metrics.get("model_profile_fingerprint") == profile_fingerprint
            ):
                history.append(metrics)
                if len(history) >= limit:
                    break
        return history

    def create_pipeline(self, run_id, workflow, input_payload):
        now = time.time()
        self.db.execute(
            "INSERT INTO pipeline_runs(id,workflow,status,input_payload,created,updated) "
            "VALUES(?,?, 'running', ?, ?, ?)",
            (run_id, workflow, self._dump(input_payload), now, now),
        )
        self.db.commit()

    def update_pipeline_workflow(self, run_id, workflow):
        self.db.execute(
            "UPDATE pipeline_runs SET workflow=?,updated=? WHERE id=?",
            (workflow, time.time(), run_id),
        )
        self.db.commit()

    def create_pipeline_step(
        self, step_id, run_id, step_index, name, model, input_payload
    ):
        now = time.time()
        self.db.execute(
            "INSERT INTO pipeline_steps"
            "(id,run_id,step_index,name,model,status,input_payload,created,updated) "
            "VALUES(?,?,?,?,?,'running',?,?,?)",
            (
                step_id,
                run_id,
                step_index,
                name,
                model,
                self._dump(input_payload),
                now,
                now,
            ),
        )
        self.db.commit()

    def set_pipeline_step(
        self, step_id, status, result=None, error=None, metrics=None
    ):
        self.db.execute(
            "UPDATE pipeline_steps "
            "SET status=?,result=?,error=?,metrics=?,updated=? WHERE id=?",
            (
                status,
                self._dump(result) if result is not None else None,
                error,
                self._dump(metrics) if metrics is not None else None,
                time.time(),
                step_id,
            ),
        )
        self.db.commit()

    def finish_pipeline(self, run_id, status, result=None, error=None):
        self.db.execute(
            "UPDATE pipeline_runs SET status=?,result=?,error=?,updated=? WHERE id=?",
            (
                status,
                self._dump(result) if result is not None else None,
                error,
                time.time(),
                run_id,
            ),
        )
        self.db.commit()

    def pipeline_detail(self, run_id):
        row = self.db.execute(
            "SELECT id,workflow,status,input_payload,result,error,created,updated "
            "FROM pipeline_runs WHERE id=?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        steps = self.db.execute(
            "SELECT id,step_index,name,model,status,input_payload,result,error,"
            "metrics,created,updated FROM pipeline_steps "
            "WHERE run_id=? ORDER BY step_index",
            (run_id,),
        ).fetchall()
        return {
            "id": row[0],
            "workflow": row[1],
            "status": row[2],
            "input": self._load(row[3]),
            "result": self._load(row[4]),
            "error": row[5],
            "created": row[6],
            "updated": row[7],
            "steps": [
                {
                    "id": item[0],
                    "index": item[1],
                    "name": item[2],
                    "model": item[3],
                    "status": item[4],
                    "input": self._load(item[5]),
                    "result": self._load(item[6]),
                    "error": item[7],
                    "metrics": self._load(item[8]),
                    "created": item[9],
                    "updated": item[10],
                }
                for item in steps
            ],
        }

    def recent_pipelines(self, limit=10):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        rows = self.db.execute(
            "SELECT id,workflow,status,created,updated,error "
            "FROM pipeline_runs ORDER BY created DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": row[0],
                "workflow": row[1],
                "status": row[2],
                "created": row[3],
                "updated": row[4],
                "error": row[5],
            }
            for row in rows
        ]


    def save_benchmark_model_results(self, run_id, suite, environment_fingerprint, models):
        """Persist per-model benchmark summaries for later compatible comparisons."""
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        if not isinstance(suite, dict) or not isinstance(models, list):
            raise ValueError("suite must be an object and models must be an array")
        suite_sha = suite.get("sha256")
        suite_name = suite.get("name")
        if not isinstance(suite_sha, str) or len(suite_sha) != 64:
            raise ValueError("suite.sha256 must be a 64-character hash")
        if not isinstance(suite_name, str) or not suite_name:
            raise ValueError("suite.name must be a non-empty string")
        if not isinstance(environment_fingerprint, str) or not environment_fingerprint:
            raise ValueError("environment_fingerprint must be non-empty")

        now = time.time()
        rows = []
        for item in models:
            if not isinstance(item, dict):
                raise ValueError("each benchmark model result must be an object")
            model = item.get("model")
            profile_fingerprint = item.get("model_profile_fingerprint")
            compatibility = item.get("benchmark_compatibility")
            if not isinstance(model, str) or not model:
                raise ValueError("benchmark model result needs a model ID")
            if not isinstance(profile_fingerprint, str) or not profile_fingerprint:
                raise ValueError("benchmark model result needs a profile fingerprint")
            if compatibility is not None and not isinstance(compatibility, dict):
                raise ValueError("benchmark compatibility must be an object or null")
            rows.append((
                run_id,
                model,
                profile_fingerprint,
                compatibility.get("fingerprint") if compatibility else None,
                suite_sha,
                suite_name,
                environment_fingerprint,
                compatibility.get("context_tokens") if compatibility else None,
                compatibility.get("runtime", {}).get("quantization")
                if compatibility else None,
                self._dump(item),
                now,
            ))

        self.db.executemany(
            """
            INSERT OR REPLACE INTO benchmark_model_results
            (run_id,model,model_profile_fingerprint,compatibility_fingerprint,
             suite_sha256,suite_name,environment_fingerprint,context_tokens,
             quantization,summary,created)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        self.db.commit()

    def benchmark_history(self, models=None, limit=500):
        """Return recent persisted benchmark summaries, optionally for model IDs."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5000:
            raise ValueError("limit must be between 1 and 5000")
        if models is not None:
            if (
                not isinstance(models, list)
                or not all(isinstance(item, str) and item for item in models)
            ):
                raise ValueError("models must be a list of non-empty model IDs or None")
            if not models:
                return []
            placeholders = ",".join("?" for _ in models)
            query = (
                "SELECT run_id,model,model_profile_fingerprint,compatibility_fingerprint,"
                "suite_sha256,suite_name,environment_fingerprint,context_tokens,"
                "quantization,summary,created FROM benchmark_model_results "
                f"WHERE model IN ({placeholders}) ORDER BY created DESC LIMIT ?"
            )
            params = (*models, limit)
        else:
            query = (
                "SELECT run_id,model,model_profile_fingerprint,compatibility_fingerprint,"
                "suite_sha256,suite_name,environment_fingerprint,context_tokens,"
                "quantization,summary,created FROM benchmark_model_results "
                "ORDER BY created DESC LIMIT ?"
            )
            params = (limit,)
        rows = self.db.execute(query, params).fetchall()
        return [
            {
                "run_id": row[0],
                "model": row[1],
                "model_profile_fingerprint": row[2],
                "compatibility_fingerprint": row[3],
                "suite_sha256": row[4],
                "suite_name": row[5],
                "environment_fingerprint": row[6],
                "context_tokens": row[7],
                "quantization": row[8],
                "summary": self._load(row[9]),
                "created": row[10],
            }
            for row in rows
        ]

    def close(self):
        self.db.close()
