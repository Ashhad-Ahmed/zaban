"""Optional: fetch the hasyarshad English<->Roman Urdu model (code from GitHub, weights from HuggingFace)."""
import os, subprocess
from huggingface_hub import snapshot_download

d = os.path.join("vendor", "rut")
if not os.path.isdir(d):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/hasyarshad/roman-urdu-translator.git", d], check=True)
snapshot_download("hasyarshad/roman-urdu-translator", local_dir=os.path.join(d, "export"))
print("ready:", d)
