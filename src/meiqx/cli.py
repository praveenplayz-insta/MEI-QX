import argparse,json
from pathlib import Path
from .scheduler import Scheduler

def main():
    p=argparse.ArgumentParser(prog="meiqx")
    p.add_argument("--config",default="meiqx.json")
    s=p.add_subparsers(dest="action",required=True)
    a=s.add_parser("submit")
    a.add_argument("--model",required=True)
    a.add_argument("--input",required=True)
    a.add_argument("--id")
    a.add_argument("--context-tokens",type=int,help="Requested context window; must not exceed model maximum")
    r=s.add_parser("run")
    r.add_argument("--max-tasks",type=int)
    x=p.parse_args()
    scheduler=Scheduler(json.loads(Path(x.config).read_text()))
    try:
        if x.action=="submit":
            print(scheduler.submit(x.model,json.loads(x.input),x.id,x.context_tokens))
        else:
            print(json.dumps({"processed":scheduler.run(x.max_tasks)}))
    finally:
        scheduler.close()

if __name__=="__main__": main()
