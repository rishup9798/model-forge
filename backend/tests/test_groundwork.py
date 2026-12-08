"""Groundwork check: datasets, clean ops and pipelines survive a restart; unknown
ids 404; run endpoints answer. Run from backend/: .venv\\Scripts\\python -B -m tests.test_groundwork"""
import io
import tempfile
import warnings
from pathlib import Path

import joblib
import pandas as pd
from fastapi import HTTPException

warnings.filterwarnings("ignore")
import app  # noqa: E402,F401  (the whole app -- routers + startup -- must import cleanly)
from api import data as D, training as T  # noqa: E402
from core import jobs, store  # noqa: E402

store.ROOT = Path(tempfile.mkdtemp())
df = pd.DataFrame({"review": [f" good item {i}" if i % 2 else f"bad item {i} " for i in range(40)],
                   "age": [20 + i % 30 for i in range(40)], "y": ["pos", "neg"] * 20})
ds = store.create(df, "t.csv")

cleaned = D.do_clean({"id": ds, "ops": [{"op": "trim_whitespace", "column": "review"}]})
# the page renders the backend's choices + defaults, never its own copies
from core import config  # noqa: E402
from preprocessing import execute  # noqa: E402
assert cleaned["preprocess_options"] == execute.options()
from api.common import ALLOWED  # noqa: E402
limits = D.upload_limits()
assert limits["max_mb"] == config.MAX_UPLOAD_MB and limits["allowed"] == sorted(ALLOWED)
assert {".csv", ".tsv", ".json", ".xlsx"} <= set(limits["allowed"]) and limits["samples"]
res = D.do_preprocess({"id": ds, "target": "y", "task": "classification",
                       "columns": {"review": [{"op": "encode", "method": "text"}]}})
assert "fitted" not in res and "csv" not in res and res["train_rows"] == 32, res.keys()

# reset undoes every cleaning step and restores the uploaded table
assert cleaned["can_reset"] is True
back = D.reset_clean({"id": ds})
pd.testing.assert_frame_equal(store.load_frame(ds), df)
assert store.clean_ops(ds) == [] and back["can_reset"] is True
D.do_clean({"id": ds, "ops": [{"op": "trim_whitespace", "column": "review"}]})   # clean again for the rest

store._cache.clear()                                       # restart: memory gone, disk remains
assert D.download(ds).body.startswith(b"review")
fitted = joblib.load(io.BytesIO(D.download_pipeline(ds).body))
assert fitted["clean_ops"] == [{"op": "trim_whitespace", "column": "review"}], fitted["clean_ops"]
assert D.chart(ds, "histogram", x="age").status_code == 200

for call in (lambda: D.download("000000000000"), lambda: D.chart("../../x", "histogram", x="age"),
             lambda: T.run_status(ds, "../x"), lambda: T.run_status(ds, "000000000000")):
    try:
        call()
        raise AssertionError("unknown id should 404")
    except HTTPException as e:
        assert e.status_code == 404, e.status_code

r = jobs.start(ds, lambda job: job.progress(step=1), {"kind": "demo"}, time_limit_s=60)
jobs.wait(r)
assert T.run_status(ds, r)["state"] == "done" and T.list_runs(ds)[0]["run_id"] == r
assert T.cancel_run({"id": ds, "run": r}) == {"cancelled": False}   # already finished
# reopening reuses the saved analysis and answers exactly what a fresh analysis answers
import numpy as np  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from api import common, projects  # noqa: E402
ran, real = [], common.profile_dataset
common.profile_dataset = lambda d: ran.append(1) or real(d)


def opened(i):
    return common.SafeJSONResponse(jsonable_encoder(projects.reopen(i))).body


def same_as_fresh(i):
    saved = opened(i)
    (store.ROOT / i / "cache" / "page.json").unlink()
    assert opened(i) == saved, "the saved analysis differs from a fresh one"


odd = store.create(pd.DataFrame({"when": pd.to_datetime(["2024-01-01", None, "2024-03-05"]), "empty": [None] * 3,
                                 "x": [1.5, np.inf, np.nan], "नाम": ["अ", "b", None], 7: [1, 2, 3]}), "odd.csv")
one = store.create(pd.DataFrame({"a": [1]}), "one.csv")
for i in (ds, odd, one):
    opened(i)
    ran.clear()
    opened(i)
    assert ran == [], "a second open must not analyse again"
    same_as_fresh(i)
D.do_clean({"id": ds, "ops": [{"op": "drop_column", "column": "age"}]})
assert b'"age"' not in opened(ds)                          # cleaned: the new table, not the old analysis
same_as_fresh(ds)
D.reset_clean({"id": ds})
assert b'"age"' in opened(ds)                              # reset: the original again
projects.rename(ds, title="New name", ethics="approved")
assert b'"New name"' in opened(ds) and b'"approved"' in opened(ds)   # never part of the saved copy
ran.clear()
common._CODE = "changed"                                   # our code or a package changed
opened(ds)
assert ran == [1]
common.profile_dataset = real

print("groundwork check passed")
