"""Collect REAL API evidence after you launch the application with the LoRA adapter."""
import argparse,json,statistics,time,sqlite3,urllib.request,urllib.error,platform
from datetime import datetime,timezone
from pathlib import Path

def call(url,method='GET',payload=None):
 data=None if payload is None else json.dumps(payload).encode()
 request=urllib.request.Request(url,data=data,method=method,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(request,timeout=120) as resp:return resp.status,json.loads(resp.read().decode())

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--output',default='results/live_evidence');p.add_argument('--runs',type=int,default=5);p.add_argument('--db',default='results/feedback.sqlite');args=p.parse_args()
 assert args.runs>=3
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 base=args.url.rstrip('/')
 status,health=call(base+'/health')
 req={'source_text':'Sain ka mapaduman ngunyan?','source_lang':'bcl_South','target_lang':'bcl_North'}
 # Real translator must run: no mocks, no fabricated outputs.
 status,response=call(base+'/api/v1/translate','POST',req)
 assert status==200 and isinstance(response.get('translated_text'),str) and response['translated_text'].strip()
 assert response.get('confidence_score', 'MISSING') is None
 timings=[]
 for i in range(args.runs):
  _,res=call(base+'/api/v1/translate','POST',req)
  timings.append(float(res['inference_latency_ms']))
 fb={'source_text':req['source_text'],'translated_text':response['translated_text'],'source_lang':req['source_lang'],'target_lang':req['target_lang'],'issue_type':'demo_feedback_test','suggested_translation':None}
 status,feedback=call(base+'/api/v1/feedback','POST',fb)
 assert status==200 and feedback.get('saved') is True
 # Logs are local; database presence check optional for deployments outside this filesystem.
 db=Path(args.db); evidence={'captured_utc':datetime.now(timezone.utc).isoformat(),'health':health,'translation_request':req,'translation_response':response,'feedback_api_response':feedback,'latency_samples_ms':timings,'latency_mean_ms':statistics.mean(timings),'latency_median_ms':statistics.median(timings),'within_300ms_target':statistics.mean(timings)<=300,'hardware_environment':platform.platform(),'db_file_found':db.exists(),'db_verified':False}
 if db.exists():
  with sqlite3.connect(db) as cx:
   hit=cx.execute('select id,issue_type from feedback where id=?',(feedback['feedback_id'],)).fetchone()
   evidence['db_verified']=hit is not None and hit[1]=='demo_feedback_test'
 path=out/'actual_api_feedback_evidence.json';path.write_text(json.dumps(evidence,indent=2,ensure_ascii=False))
 print('SAVED ACTUAL RUNTIME EVIDENCE:',path)
 print('MEAN ACTUAL INFERENCE LATENCY:',round(evidence['latency_mean_ms'],2),'ms')
 print('SQLite feedback row verified:',evidence['db_verified'])
 print('NEXT: collect screenshots from browser and a 10/25/50-token latency table')
if __name__=='__main__':main()
