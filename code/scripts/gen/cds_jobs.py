"""List this account's recent CDS jobs (status, created, started) to see whether ERA5 requests are queued or running."""
import os
from pathlib import Path
cfg = dict(l.split(":", 1) for l in Path("~/.cdsapirc").expanduser().read_text().splitlines() if ":" in l)
os.environ["ECMWF_DATASTORES_URL"], os.environ["ECMWF_DATASTORES_KEY"] = cfg["url"].strip(), cfg["key"].strip()
from ecmwf.datastores import Client
c = Client()
for j in c.get_jobs(limit=12).json["jobs"]:
    print(j.get("status"), j.get("created"), j.get("started"), j.get("finished"), j.get("processID"))
