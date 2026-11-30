import os
from pathlib import Path
cfg = dict(l.split(":", 1) for l in Path("~/.cdsapirc").expanduser().read_text().splitlines() if ":" in l)
os.environ["ECMWF_DATASTORES_URL"], os.environ["ECMWF_DATASTORES_KEY"] = cfg["url"].strip(), cfg["key"].strip()
from ecmwf.datastores import Client
c = Client()
j = c.get_jobs(limit=1).json["jobs"][0]
r = c.get_remote(j["jobID"])
print(r.json.get("status"), str(r.json)[:600])
try:
    print(c._get_api_response("get", f"{c.url}/retrieve/v1/jobs/{j['jobID']}?log=true").json() if hasattr(c, "_get_api_response") else "")
except Exception as e:
    print("detail:", str(e)[:800])
