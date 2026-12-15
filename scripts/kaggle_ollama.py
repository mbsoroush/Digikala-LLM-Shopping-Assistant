"""Kaggle cell: run exported requests through Ollama. Needs GPU T4 and internet on."""

import glob
import json
import subprocess
import time
import urllib.request

MODELS = ("gemma3:4b", "gemma4:12b")


def sh(command):
    subprocess.run(command, shell=True, check=True)


sh("apt-get -qq update && apt-get -qq install -y zstd pciutils > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
server = subprocess.Popen(
    ["ollama", "serve"], stdout=open("ollama.log", "w"), stderr=subprocess.STDOUT
)
time.sleep(10)
sh("ollama --version")

source = glob.glob("/kaggle/input/**/qa_requests.jsonl", recursive=True)[0]
requests = [json.loads(line) for line in open(source, encoding="utf-8")]
for model in MODELS:
    sh(f"ollama pull {model}")
    name = model.replace(":", "-")
    with open(f"/kaggle/working/replies_{name}.jsonl", "w", encoding="utf-8") as out:
        for request in requests:
            payload = {**request["payload"], "model": model}
            if model.startswith("gemma4"):
                payload["think"] = False
            call = urllib.request.Request(
                "http://localhost:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            start = time.perf_counter()
            with urllib.request.urlopen(call, timeout=600) as handle:
                response = json.load(handle)
            row = {
                "id": request["id"],
                "latency_s": round(time.perf_counter() - start, 4),
                "response": response,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("done", model)
