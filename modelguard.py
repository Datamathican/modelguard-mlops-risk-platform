import argparse,json
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss

FEATURES=['utilisation','debt_ratio','missed_payments']
def cohort(seed,n,shift=0):
    r=np.random.default_rng(seed)
    x=np.column_stack([r.beta(2,4,n)+shift,r.beta(2,5,n),r.poisson(.5,n)])
    p=1/(1+np.exp(-(-3+3*x[:,0]+2*x[:,1]+.6*x[:,2])))
    return x,r.binomial(1,p)

def psi(reference,current):
    edges=np.unique(np.quantile(reference,np.linspace(0,1,11)))
    edges=np.r_[-np.inf,edges[1:-1],np.inf]
    a=np.maximum(np.histogram(reference,edges)[0]/len(reference),1e-6)
    b=np.maximum(np.histogram(current,edges)[0]/len(current),1e-6)
    return float(np.sum((b-a)*np.log(b/a)))

def metrics(y,p):
    return {'auc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p))}

def gate(champion,challenger):
    return bool(challenger['auc']>=champion['auc']+.005 and challenger['brier']<=champion['brier'])

def run(output,tracking=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    x,y=cohort(42,4000);v,z=cohort(43,1500);t,w=cohort(44,1500,.15)
    models={'champion':LogisticRegression(max_iter=500),'challenger':RandomForestClassifier(n_estimators=100,max_depth=5,random_state=42,n_jobs=1)}
    validation={}; heldout={}
    for name,m in models.items():
        m.fit(x,y);validation[name]=metrics(z,m.predict_proba(v)[:,1]);heldout[name]=metrics(w,m.predict_proba(t)[:,1])
    passed=gate(validation['champion'],validation['challenger']);selected='challenger' if passed else 'champion'
    drift={f:psi(x[:,i],t[:,i]) for i,f in enumerate(FEATURES)}
    report={'validation':validation,'heldout':heldout,'promotion_gate_passed':passed,'selected_candidate':selected,'feature_psi':drift,'drift_alert':any(p>=.2 for p in drift.values()),'approval_required':True,'synthetic':True}
    joblib.dump(models['champion'],out/'champion.joblib')
    joblib.dump(models['challenger'],out/'challenger.joblib')
    if tracking:
        from tracking import register
        report['registry']=register(models,validation,out)
    (out/'metrics.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='outputs');p.add_argument('--mlflow',action='store_true');a=p.parse_args();print(json.dumps(run(a.output,a.mlflow),indent=2))
