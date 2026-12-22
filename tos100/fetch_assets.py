from pathlib import Path
import subprocess, json, hashlib
from huggingface_hub import hf_hub_download
commit="21dce3c609067e32a89f71d6a99fb6d69ae7670c"
if not Path("source_memnet").exists():
    subprocess.run(["git","clone","https://github.com/federicoruggeri/Memnet_ToS.git","source_memnet"],check=True)
subprocess.run(["git","-C","source_memnet","checkout",commit],check=True)
for fn in ["tokenizer.json","onnx/model_quint8_avx2.onnx"]:
    hf_hub_download("sentence-transformers/all-MiniLM-L6-v2",fn,local_dir="minilm")
a=json.load(open("audit.json"))
for name,sha in a["sha256"].items():
    if name.startswith(("source_memnet/","minilm/")):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha, f"Asset changed: {name}"
print("All external data/model hashes verified.")
