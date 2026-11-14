"""Frozen-commit risk, cutoff leakage, model contract and Dashboard regression."""
import copy
import json
import time
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.late_risk import LateRiskScorer, LazyRiskScorer, committed_rows, committed_features, FEATURES, aware
from backend.app.main import create_app
from backend.app.replay import DashboardService, DashboardError
from ml.preprocess import ROOT


@pytest.fixture(scope="module")
def scorer():
    return LateRiskScorer()


@pytest.fixture(scope="module")
def historical():
    summary=json.loads((ROOT/"data/simulation/final_validation/summary.json").read_text())
    row=next(r for r in summary["pairs"] if r["case_id"]=="n140_d15_g11004_t7304")
    return json.loads((ROOT/row["path"]).read_text())


def test_features_and_probabilities_match_step1_dataset_and_serialization(scorer,historical):
    import joblib
    data=pd.read_parquet(ROOT/"data/late_risk/phase10_step1/dataset.parquet")
    data=data.loc[data.case_id.eq("n140_d15_g11004_t7304") & data.algorithm.eq("alns")].set_index("task_id")
    rows=committed_rows(historical["scenario"],historical["alns"],scorer)
    bundle=joblib.load(ROOT/"data/late_risk/dashboard_model/model_bundle.joblib")
    by_task={r["task_id"]:r for r in rows}
    for d in historical["alns"]["decisions"]:
        total=sum(next(t["quantity"] for t in historical["scenario"]["tasks"] if t["task_id"]==tid) for tid in d["task_ids"])
        for tid in d["task_ids"]:
            source=next(t for t in historical["scenario"]["tasks"] if t["task_id"]==tid)
            f=committed_features(d,source,total,by_task[tid]["slack_seconds"])
            np.testing.assert_allclose([f[k] for k in FEATURES],data.loc[tid,list(FEATURES)].astype(float).to_numpy(),rtol=0,atol=1e-8)
            row=by_task[tid]
            if row["status"]=="scored":
                expected=float(bundle["models"]["catboost"]["estimator"].predict_proba(pd.DataFrame([f],columns=list(FEATURES)),thread_count=1)[0,1])
                assert row["late_probability"]==expected==scorer.score(f)[0]
            elif row["status"]=="overdue_at_commit":
                assert row["late_probability"] is None
    assert any(r["status"]=="scored" for r in rows)
    assert any(r["status"]=="overdue_at_commit" for r in rows)


def test_outcome_and_future_definition_mutation_do_not_affect_scores(scorer,historical):
    before=committed_rows(historical["scenario"],historical["alns"],scorer)
    modified=copy.deepcopy(historical)
    modified["alns"]["simulation"]["state"]={"actual_pickup_completion":"never read"}
    modified["alns"]["simulation"]["kpi"]={"late":-999}
    for e in modified["alns"]["simulation"]["events"]:
        if e["event"]!="SHIPPER_DEPARTED":
            e.update(time="2099-01-01T00:00:00+00:00",actual_travel_seconds=-123,task_ids=[])
    modified["scenario"]["tasks"].append({"task_id":"future_secret","release_time":"2099-01-01T00:00:00+00:00"})
    assert before==committed_rows(modified["scenario"],modified["alns"],scorer)
    assert "actual_pickup" not in json.dumps(before,default=str)


def test_missing_future_and_outside_support_are_null(scorer,historical):
    run=copy.deepcopy(historical["alns"])
    d=run["decisions"][0];tid=d["task_ids"][0]
    d.pop("predicted_travel_seconds")
    row=next(r for r in committed_rows(historical["scenario"],run,scorer) if r["task_id"]==tid)
    assert row["status"]=="unsupported" and row["late_probability"] is None
    run=copy.deepcopy(historical["alns"])
    run["simulation"]["events"]=[e for e in run["simulation"]["events"] if e.get("trip_id")!=run["decisions"][0]["trip_id"]]
    row=committed_rows(historical["scenario"],run,scorer)[0]
    assert row["status"]=="unsupported" and "future_trip" in row["reason"]
    d=historical["alns"]["decisions"][0];task=next(t for t in historical["scenario"]["tasks"] if t["task_id"]==tid)
    f=committed_features(d,task,d["quantity"],0.)
    for mutation in [{**f,"predicted_slack_seconds":float('nan')},{**f,"trip_predicted_travel_seconds":1e9},{k:v for k,v in f.items() if k!="task_quantity"},{**f,"late_label":1}]:
        assert scorer.score(mutation)[0] is None
    scenario=copy.deepcopy(historical["scenario"])
    next(t for t in scenario["tasks"] if t["task_id"]==tid).pop("deadline")
    row=committed_rows(scenario,historical["alns"],scorer)[0]
    assert row["late_probability"] is None and row["deadline"] is None and row["reason"]=="missing_original_deadline"


@pytest.mark.parametrize("case",["n60_d30_g11001_t7301","n180_d60_g11005_t7305"])
def test_representative_train_and_test_forecasts_match_dataset(scorer,case):
    summary=json.loads((ROOT/"data/simulation/final_validation/summary.json").read_text())
    entry=next(x for x in summary["pairs"] if x["case_id"]==case)
    doc=json.loads((ROOT/entry["path"]).read_text())
    data=pd.read_parquet(ROOT/"data/late_risk/phase10_step1/dataset.parquet")
    for algorithm in ("greedy","alns"):
        reference=data.loc[data.case_id.eq(case)&data.algorithm.eq(algorithm)].set_index("task_id")
        for decision in doc[algorithm]["decisions"]:
            tid=decision["task_ids"][0]
            task=next(t for t in doc["scenario"]["tasks"] if t["task_id"]==tid)
            slack=(aware(task["deadline"])-aware(decision["predicted_pickup_completions"][tid])).total_seconds()
            features=committed_features(decision,task,decision["quantity"],slack)
            np.testing.assert_allclose([features[k] for k in FEATURES],reference.loc[tid,list(FEATURES)].astype(float).to_numpy(),rtol=0,atol=1e-8)


def service_for(historical,scorer):
    svc=DashboardService(object(),repository=SimpleNamespace(row=lambda case:{"artifact_sha256":"test-source"}))
    start,horizon=aware(historical["scenario"]["start_time"]),aware(historical["scenario"]["horizon"])
    def cutoff(at):
        value=start if at is None else aware(at)
        if not start<=value<=horizon:
            raise DashboardError(422,"outside_horizon","Outside horizon")
        return value
    index=SimpleNamespace(scenario=historical["scenario"],run=historical["alns"],time=cutoff)
    svc.jobs["replay"]={"replay_id":"replay","scenario_id":"case","algorithm":"alns_online_v1","status":"ready","error":None}
    svc.cache["replay"]=index
    svc.risk_scorer=SimpleNamespace(get=lambda:scorer)
    return svc,index


def test_cutoff_scrub_immutability_and_lru_cache(scorer,historical):
    svc,index=service_for(historical,scorer)
    try:
        first=historical["alns"]["decisions"][0]["now"]
        with patch("backend.app.replay.committed_rows",wraps=committed_rows) as build:
            assert svc.risk("replay")["tasks"]==[]
            early=svc.risk("replay",first)
            final=svc.risk("replay",historical["scenario"]["horizon"])
            assert svc.risk("replay",first)==early and build.call_count==1
            final_by_task={r["task_id"]:r for r in final["tasks"]}
            assert all(r==final_by_task[r["task_id"]] and r["scored_at"]<=aware(first) for r in early["tasks"])
            early["tasks"].clear()
            assert svc.risk("replay",first)["tasks"]
        svc.cache.pop("replay");svc.jobs["replay"]["status"]="evicted"
        with pytest.raises(DashboardError) as error:svc.risk("replay",first)
        assert error.value.status==409
        assert not svc.cache  # No separate unbounded risk cache survives eviction.
    finally:svc.close()


def test_http_contract_errors_and_lazy_load_once(scorer,historical):
    lazy=LazyRiskScorer()
    with patch("backend.app.late_risk.LateRiskScorer",return_value=scorer) as loader:
        assert lazy.get() is lazy.get() is scorer and loader.call_count==1
    svc,index=service_for(historical,scorer)
    with TestClient(create_app(service=object(),dashboard=svc)) as client:
        url="/dashboard/replays/replay/risk"
        response=client.get(url,params={"at":historical["alns"]["decisions"][0]["now"]})
        assert response.status_code==200 and response.json()["tasks"]
        assert client.get(url,params={"at":"2019-03-04T10:00:00"}).status_code==422
        assert client.get(url,params={"at":"2099-01-01T00:00:00Z"}).status_code==422
        assert client.get("/dashboard/replays/unknown/risk").status_code==404
        svc.risk_scorer=SimpleNamespace(get=lambda:(_ for _ in ()).throw(ValueError("model corrupt")))
        error=client.get(url)
        assert error.status_code==503 and error.json()["detail"]["code"]=="risk_model_unavailable"


def test_fixed_trusted_model_hash_checked_before_deserialization():
    with patch("backend.app.late_risk.sha256",return_value="corrupted"), patch("backend.app.late_risk.joblib.load") as load:
        with pytest.raises(ValueError,match="hash mismatch"):LateRiskScorer()
        load.assert_not_called()
