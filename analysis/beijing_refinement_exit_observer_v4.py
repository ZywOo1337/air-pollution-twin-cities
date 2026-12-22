"""Observe the actual A/B producer exit using its Windows process handle."""
from pathlib import Path
import argparse, ctypes, hashlib, json, os, time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_refinement_20261118'
SIGNATURE='9b1ae8a9d22497a9b83a1261b13852a3978b394548626fcc2553d65f721b24fb'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def observe(pid):
    assert os.name=='nt'
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.WaitForSingleObject.restype=ctypes.c_ulong
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    kernel.GetExitCodeProcess.restype=ctypes.c_int
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    kernel.CloseHandle.restype=ctypes.c_int
    handle=kernel.OpenProcess(0x100000|0x1000,False,pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    plan=read(OUT/'protocol.json');assert plan['signature']==SIGNATURE
    print('OPENED_ACTUAL_AB_PROCESS_HANDLE',pid,flush=True)
    try:
        ticks=0
        while True:
            result=kernel.WaitForSingleObject(handle,0)
            if result==0:
                break
            assert result==0x102,result
            if ticks%4==0:
                print('AB_ACTUAL_PROCESS_STILL_RUNNING',pid,flush=True)
            ticks+=1;time.sleep(15)
        code=ctypes.c_ulong()
        assert kernel.GetExitCodeProcess(handle,ctypes.byref(code))
        assert code.value==0,('AB producer exited unsuccessfully',code.value)
    finally:
        kernel.CloseHandle(handle)
    training=read(OUT/'training_complete.json')
    assert training['status']=='complete' and training['signature']==SIGNATURE and training['actual_outer_fits']==24
    assert sha(ROOT/'analysis/beijing_refinement_v4.py')==plan['producer_sha256']
    marker={'status':'exited_successfully','signature':SIGNATURE,'exit_code':int(code.value),
        'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':plan['producer_sha256'],
        'training_complete_sha256':sha(OUT/'training_complete.json'),
        'observed_exit_utc':datetime.now(timezone.utc).isoformat(),'observed_producer_PID':pid,
        'observation_method':'Windows OpenProcess SYNCHRONIZE handle signalled, then GetExitCodeProcess=0; not inferred from a completion file',
        'observer_script_sha256':sha(__file__)}
    path=OUT/'training_process_exited.json';temp=path.with_suffix('.json.part')
    temp.write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
    print('AB_SUCCESSFUL_PROCESS_EXIT_OBSERVED',pid,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--producer-pid',required=True,type=int)
    observe(parser.parse_args().producer_pid)
