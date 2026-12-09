"""Small SSH telemetry sample; separate from the kernel heartbeat that keeps Colab alive."""

VM_TELEMETRY = r'''
import json,pathlib,re,subprocess,shutil,time,os,urllib.request
gpu=None
try:
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
    values=[float(v.strip()) for v in result.stdout.splitlines()[0].split(',')]
    gpu=dict(zip(('used_mib','total_mib','util_pct','temp_c','power_w'),values))
except Exception: pass
mem={line.split(':')[0]:int(line.split()[1]) for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
disk=shutil.disk_usage('/content')
scheduler={}
try:
    names=('num_requests_running','num_requests_waiting','kv_cache_usage_perc','num_preemptions_total',
           'prefix_cache_queries_total','prefix_cache_hits_total')
    pattern=r'^vllm:('+'|'.join(names)+r')(?:\{[^\n]*\})?\s+([\d.eE+-]+)$'
    with urllib.request.urlopen('http://127.0.0.1:8090/metrics',timeout=2) as response:
        for name,value in re.findall(pattern,response.read(262144).decode(errors='replace'),re.M):
            scheduler[name]=scheduler.get(name,0)+float(value)
except Exception: pass
print('VM_TELEMETRY '+json.dumps({'at':time.time(),'gpu':gpu,
    'ram':{'total_gib':mem['MemTotal']/2**20,'used_gib':(mem['MemTotal']-mem['MemAvailable'])/2**20},
    'disk':{'total_gib':disk.total/2**30,'free_gib':disk.free/2**30},
    'scheduler':scheduler,'load':list(os.getloadavg())}))
'''
