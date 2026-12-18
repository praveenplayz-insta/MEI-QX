import json, os, signal, subprocess, uuid
from .locking import scheduler_lock
from .memory import require_memory
from .context import context_memory_requirement, resolve_context_tokens
from .state import TaskStore

class Scheduler:
    def __init__(self,config):
        self.config=config
        self.store=TaskStore(config.get("database","data/meiqx.sqlite3"))
        self.lock_path=config.get("lock_file","data/scheduler.lock")
        self.min_free_mb=int(config.get("min_free_mb",700))
        self.default_timeout=int(config.get("timeout_seconds",600))
        self.models=config.get("models",{})
    def submit(self,model,payload,task_id=None,context_tokens=None):
        if model not in self.models: raise ValueError(f"Unknown model id: {model}")
        task_id=task_id or str(uuid.uuid4())
        if context_tokens is not None and (not isinstance(context_tokens,int) or isinstance(context_tokens,bool) or context_tokens<=0):
            raise ValueError("context_tokens must be a positive integer")
        self.store.enqueue(task_id,model,{"_meiqx_context_tokens":context_tokens,"_meiqx_user_payload":payload})
        return task_id
    def run(self,max_tasks=None):
        done=0
        with scheduler_lock(self.lock_path):
            self.store.recover_interrupted()
            while max_tasks is None or done<max_tasks:
                task=self.store.next_queued()
                if task is None: break
                self.store.set_status(task["id"],"running")
                try: self.store.set_status(task["id"],"completed",result=self._execute(task))
                except Exception as e: self.store.set_status(task["id"],"failed",error=f"{type(e).__name__}: {e}")
                done+=1
        return done
    def _execute(self,task):
        spec=self.models[task["model"]]
        cmd=spec.get("command")
        if not isinstance(cmd,list) or not cmd or not all(isinstance(x,str) for x in cmd):
            raise ValueError("Model command must be a non-empty string array")
        saved=task["payload"]
        if not isinstance(saved,dict) or "_meiqx_user_payload" not in saved:
            raise ValueError("Invalid queued task payload")
        tokens=resolve_context_tokens(spec,saved.get("_meiqx_context_tokens"))
        required=context_memory_requirement(spec,tokens,self.min_free_mb)
        require_memory(required)
        timeout=int(spec.get("timeout_seconds",self.default_timeout))
        request={"task_id":task["id"],"input":saved["_meiqx_user_payload"],"context_tokens":tokens,"model_config":{k:v for k,v in spec.items() if k not in ("command","timeout_seconds","min_free_mb")}}
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,shell=False,start_new_session=(os.name!="nt"))
        try: out,err=p.communicate(json.dumps(request),timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name!="nt":
                try: os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError: pass
            else: p.kill()
            p.communicate()
            raise TimeoutError(f"Worker exceeded {timeout} seconds")
        if p.returncode: raise RuntimeError(f"Worker exited {p.returncode}: {err[-2000:]}")
        try: data=json.loads(out)
        except json.JSONDecodeError as e: raise ValueError("Worker stdout must be one JSON value") from e
        if not isinstance(data,dict) or data.get("ok") is not True or "output" not in data:
            raise ValueError("Worker schema: {ok: true, output: ...}")
        return data["output"]
    def close(self): self.store.close()
