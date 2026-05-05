"""One-time deployment gate — run before InferenceService goes live."""
import numpy as np
from growt_client import GrowtClient, format_audit_report


def validate_before_serve(
    api_url: str,
    api_key: str,
    features_train_path: str,
    features_deploy_path: str,
    fail_on: tuple[str, ...] = ("RED_FLAG", "BAD_MODEL"),
) -> dict:
    """Run structural audit and raise if model fails."""
    client = GrowtClient(api_url=api_url, api_key=api_key)

    train = np.load(features_train_path).tolist()
    deploy = np.load(features_deploy_path).tolist()

    result = client.audit_transfer(features_train=train, features_deploy=deploy)
    print(format_audit_report(result))

    if result.diagnosis in fail_on:
        raise RuntimeError(f"Growt: model failed pre-serve validation ({result.diagnosis})")

    return {"diagnosis": result.diagnosis, "coverage": result.coverage_pct}
