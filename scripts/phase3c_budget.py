"""Run a subprocess under a configured free-memory admission budget."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

def snapshot(device):
    rows=subprocess.check_output(["nvidia-smi","-i",str(device),
        "--query-gpu=memory.total,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    total,used,util=map(int,next(csv.reader(rows.splitlines())))
    processes=subprocess.check_output(["nvidia-smi","-i",str(device),
        "--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
    return dict(time=time.time(),total_mib=total,used_mib=used,utilization=util,processes=processes.strip())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--peak-mib",type=int,required=True)
    p.add_argument("--margin-mib",type=int,default=2048)
    p.add_argument("--isolated",action="store_true")
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    before=snapshot(a.device)
    with a.log.open("x") as f:
        f.write(json.dumps(dict(type="admission",peak_mib=a.peak_mib,margin_mib=a.margin_mib,**before))+"\n");f.flush()
        if before["total_mib"]-before["used_mib"]<a.peak_mib+a.margin_mib or (a.isolated and before["processes"]):
            f.write(json.dumps(dict(type="rejected",reason="memory budget or requested isolation"))+"\n")
            raise SystemExit(75)
        cmd=a.command[1:] if a.command[:1]==["--"] else a.command
        child=subprocess.Popen(cmd,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(a.device)})
        while child.poll() is None:
            f.write(json.dumps(dict(type="sample",child_pid=child.pid,**snapshot(a.device)))+"\n");f.flush()
            time.sleep(1)
        f.write(json.dumps(dict(type="exit",code=child.returncode,**snapshot(a.device)))+"\n")
    raise SystemExit(child.returncode)
