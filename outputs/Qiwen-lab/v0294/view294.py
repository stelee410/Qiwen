from pathlib import Path
import json
from io292 import read
data = {k: read(p+".json") for k,p in dict(curves="neural/scores",courses="formal/courses",evidence="retrieval/receipt",joined="retrieval/join",matched="formal/matched",provenance="provenance").items()}
payload=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
Path("index.html").write_text(Path("lab.html").read_text().replace("__DATA__",payload))
