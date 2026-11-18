"""Durable launcher: monitor three declared processes and run postprocessing.
No experimental retries. Six-hour hard timeout per pair; normal expected runtime is much shorter.
"""
from pathlib import Path
import subprocess,sys,json,time,concurrent.futures,os
R=Path(os.environ.get('RUN_DIR', str(Path(__file__).resolve().parents[4]/'outputs/exp2.1/transport_route10_seeds42_43_45')));P=Path(__file__).resolve().parents[4];start=time.time()
def write(path,data):
 tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def run(seed):
 folder=R/f'seed{seed}';cmd=[sys.executable,'-u',str(Path(__file__).resolve().parent/'run_seed.py'),str(seed)];t=time.time()
 receipt={'status':'STARTING','training_seed':seed,'command':cmd,'start_unix':t,'hard_timeout_seconds':21600}
 with (folder/'evaluation.log').open('w') as log:
  process=subprocess.Popen(cmd,cwd=P,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  receipt.update(status='RUNNING',pid=process.pid);write(folder/'receipt.json',receipt)
  while process.poll() is None:
   if time.time()-t>21600:
    receipt['timeout_reached']=True;write(folder/'receipt.json',receipt);process.terminate();break
   receipt.update(last_alive_check_unix=time.time(),elapsed_seconds=time.time()-t,log_bytes=(folder/'evaluation.log').stat().st_size);write(folder/'receipt.json',receipt);time.sleep(30)
  try:ret=process.wait(timeout=30)
  except subprocess.TimeoutExpired:process.kill();ret=process.wait()
 receipt.update(returncode=ret,status='COMPLETE' if ret==0 else 'FAILED',end_unix=time.time(),elapsed_seconds=time.time()-t);write(folder/'receipt.json',receipt)
 print(json.dumps(receipt),flush=True);return receipt
write(R/'run_status.json',{'status':'RUNNING','launcher_pid':os.getpid(),'started_unix':start,'training_seeds':[42,43,45],'expected_episodes':10752})
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,[42,43,45]))
status={'status':'SIMULATIONS_COMPLETE' if all(r['returncode']==0 for r in results) else 'FAILED','elapsed_seconds':time.time()-start,'results':results}
write(R/'run_status.json',status)
if status['status']=='SIMULATIONS_COMPLETE':
 cmd=[sys.executable,str(Path(__file__).resolve().parent/'postprocess.py')]
 with (R/'postprocess.log').open('w') as log:ret=subprocess.run(cmd,cwd=P,stdout=log,stderr=subprocess.STDOUT).returncode
 status.update(status='COMPLETE' if ret==0 else 'POSTPROCESS_FAILED',postprocess_returncode=ret,elapsed_seconds=time.time()-start);write(R/'run_status.json',status)
