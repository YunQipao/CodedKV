"""Project-scoped atomic memory reservations; the GPU is not globally locked."""
import argparse,json,fcntl,os,signal,subprocess,time
from pathlib import Path
from contextlib import contextmanager
from scripts.phase3c_budget import snapshot

@contextmanager
def registry(folder,device):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'gpu-{device}.json'
    with (folder/f'gpu-{device}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data=json.loads(path.read_text()) if path.exists() else {}
        for key in list(data):
            try:os.kill(int(key),0)
            except ProcessLookupError:del data[key]
        try:yield data
        finally:path.write_text(json.dumps(data));fcntl.flock(lock,fcntl.LOCK_UN)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state-dir',type=Path,required=True)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--peak-mib',type=int,required=True)
    p.add_argument('--margin-mib',type=int,default=2048);p.add_argument('--device',type=int,default=0)
    p.add_argument('--isolated',action='store_true');p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();pid=str(os.getpid());child=None
    with a.log.open('x') as f:
        def emit(**row):f.write(json.dumps(row)+'\n');f.flush()
        with registry(a.state_dir,a.device) as active:
            snap=snapshot(a.device);reserved=sum(r['peak_mib'] for r in active.values())
            admitted=(snap['used_mib']+reserved+a.peak_mib+a.margin_mib<=snap['total_mib'] and
                      (not a.isolated or not active and not snap['processes']))
            emit(type='admission',admitted=admitted,existing_reserved_mib=reserved,requested_peak_mib=a.peak_mib,
                 margin_mib=a.margin_mib,policy='conservative observed usage plus live project promises',**snap)
            if not admitted:raise SystemExit(75)
            active[pid]=dict(peak_mib=a.peak_mib,started=time.time())
        try:
            cmd=a.command[1:] if a.command[:1]==['--'] else a.command
            emit(type='command',argv=cmd,wrapper_pid=os.getpid())
            child=subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(a.device)},start_new_session=True)
            def stop(signum,frame):
                if child.poll() is None:os.killpg(child.pid,signum)
            signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
            while child.poll() is None:
                emit(type='sample',child_pid=child.pid,**snapshot(a.device));time.sleep(1)
            emit(type='exit',code=child.returncode,**snapshot(a.device))
        finally:
            with registry(a.state_dir,a.device) as active:active.pop(pid,None)
    raise SystemExit(child.returncode)
