import numpy as np
from modelguard import cohort,psi,gate,run
from fastapi.testclient import TestClient
from api import app

def test_reproducible():
    assert np.array_equal(cohort(42,100)[0],cohort(42,100)[0])
def test_psi():
    a=np.arange(100);assert psi(a,a)==0;assert psi(a,a+100)>.2
def test_gate():
    assert gate({'auc':.7,'brier':.2},{'auc':.72,'brier':.19})
    assert not gate({'auc':.7,'brier':.2},{'auc':.72,'brier':.21})
def test_pipeline_api(tmp_path,monkeypatch):
    r=run(tmp_path);assert r['approval_required'];assert r['drift_alert']
    monkeypatch.setenv('MODEL_PATH',str(tmp_path/'champion.joblib'));c=TestClient(app)
    assert c.get('/health').json()['model_available']
    p=c.post('/predict',json={'utilisation':.4,'debt_ratio':.3,'missed_payments':1});assert p.status_code==200;assert 0<=p.json()['illustrative_pd']<=1
    assert c.post('/predict',json={'utilisation':-1,'debt_ratio':.3,'missed_payments':1}).status_code==422
    monkeypatch.setenv('MODEL_PATH',str(tmp_path/'missing'));assert c.post('/predict',json={'utilisation':.4,'debt_ratio':.3,'missed_payments':1}).status_code==503
