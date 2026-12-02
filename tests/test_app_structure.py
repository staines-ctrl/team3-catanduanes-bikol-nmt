"""Code-path test only; mocks the model, so NOT proof of actual translation quality/latency."""
import os,sys,tempfile,importlib
from pathlib import Path
from fastapi.testclient import TestClient

def test_structure():
 with tempfile.TemporaryDirectory() as temp:
  os.environ['FEEDBACK_DB']=str(Path(temp)/'feedback.sqlite')
  sys.modules.pop('main',None)
  main=importlib.import_module('main')
  client=TestClient(main.app)
  assert client.get('/').status_code==200
  assert client.get('/health').status_code==200
  assert client.post('/api/v1/translate',json={'source_text':'x','source_lang':'eng_Latn','target_lang':'bcl_North'}).status_code==422
  assert client.post('/api/v1/translate',json={'source_text':'','source_lang':'bcl_South','target_lang':'bcl_North'}).status_code==422
  # Model is mocked here. We only verify request->response schema and feedback persistence.
  main.MODEL.load=lambda:None
  main.MODEL.translate=lambda text,source,target:'MOCK_OUTPUT_NOT_A_MODEL_TRANSLATION'
  r=client.post('/api/v1/translate',json={'source_text':'Sain ka?','source_lang':'bcl_South','target_lang':'bcl_North'})
  assert r.status_code==200, r.text
  data=r.json(); assert data['translated_text']=='MOCK_OUTPUT_NOT_A_MODEL_TRANSLATION'
  assert data['confidence_score'] is None
  r=client.post('/api/v1/feedback',json={'source_text':'Sain ka?','translated_text':data['translated_text'],'source_lang':'bcl_South','target_lang':'bcl_North','issue_type':'inaccurate'})
  assert r.status_code==200 and r.json()['saved']
  import sqlite3
  with sqlite3.connect(main.DB) as db:
   assert db.execute('SELECT count(*) FROM feedback').fetchone()[0]==1
