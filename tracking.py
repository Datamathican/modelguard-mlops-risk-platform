"""Optional local MLflow registry; never automatically promotes a candidate."""
def register(models,validation,out):
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature
    from modelguard import cohort
    uri='sqlite:///'+str((out/'mlflow.db').resolve())
    mlflow.set_tracking_uri(uri);mlflow.set_registry_uri(uri)
    mlflow.set_experiment('modelguard');client=MlflowClient();versions={}
    x,_=cohort(42,10)
    for role,model in models.items():
        with mlflow.start_run(run_name=role):
            mlflow.log_metrics(validation[role]);mlflow.log_param('role',role)
            info=mlflow.sklearn.log_model(model,artifact_path='model',signature=infer_signature(x,model.predict(x)),input_example=x[:2])
            version=mlflow.register_model(info.model_uri,'modelguard-credit-risk')
            client.set_model_version_tag('modelguard-credit-risk',version.version,'review_status','pending')
            versions[role]=str(version.version)
    return versions
