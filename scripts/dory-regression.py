"""Manual single-slot Dory2 regression checks. Requires a local Vulkan llama-server."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@contextlib.contextmanager
def server(args, mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_ARG_", "LLAMA_DORY_", "GGML_VK_"))}
    settings = dict(GGML_VK_DORY_STABLE="1", GGML_VK_DORY_PREFILL=args.prefill,
                    GGML_VK_MAX_NODES_PER_SUBMIT="256")
    if mode in ("auto", "aligned"):
        settings["LLAMA_DORY_ALIGNED_CHECKPOINTS"] = "1"
    cmd = [str(args.server.resolve()), "-m", str(args.model.resolve()),
           "--host", "127.0.0.1", "--port", str(port), "-dev", args.device,
           "-ngl", "99", "-np", "1", "-t", "8", "-c", "4096", "-b", str(args.batch),
           "-ub", "512", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "--cache-ram", "0", "--ctx-checkpoints", "0" if mode == "reference" else "2",
           "--override-kv", "dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:per_loop"]
    if mode == "auto":
        settings.update(LLAMA_DORY_SHARE_INPUT="1", LLAMA_DORY_ADAPTIVE="2",
                        LLAMA_DORY_AUTO="1", LLAMA_DORY_ALIGN_KV="1", LLAMA_DORY_STATS="1")
        cmd += ["--spec-dory-loops", "1", "--spec-draft-n-max", "5"]
    save(args.out / f"{mode}-command.json", dict(command=cmd, settings=settings))
    log = args.out / f"{mode}.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, env={**env, **settings}, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError(f"Server not ready. See {log}")

            def post(endpoint, **payload):
                req = urllib.request.Request(url + endpoint, json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as response:
                    return json.load(response)

            yield post
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def run(args, mode, cases):
    with server(args, mode) as post:
        def tokenize(text):
            return post("/tokenize", content=text, add_special=False)["tokens"]

        if mode == "reference":
            prefix = tokenize("\n".join(f"Item {i}: backup completed." for i in range(300)))
            suffix = tokenize("\nExplain how to check a backup on Windows without overwriting files.\n")
            for size in (511, 512, 513, 1023, 1024, 1024, 512, 1024):
                prompt = prefix[:size - len(suffix)] + suffix
                if len(prompt) != size:
                    raise ValueError("Unexpected tokenizer length")
                cases.append((f"boundary-{size}", prompt, 128))
            cases.append(("rejections", tokenize(
                "Domanda: come si forma la neve? Spiegalo a un bambino.\nRisposta:"), 256))
            if args.long:
                history = prefix[:600]
                for turn in range(3):
                    history += tokenize(f"\nUser: Explain backup strategy {turn + 1} in detail.\nAssistant:")
                    if len(history) + 1024 >= 4096:
                        raise ValueError("Long conversation exceeds context")
                    cases.append((f"turn-{turn + 1}", history.copy(), 1024))
                    answer = complete(post, history, 1024, False)
                    save(args.out / f"reference-{len(cases)-1}.json", answer)
                    history.extend(answer["tokens"])
                short = tokenize("Domanda: spiega in modo molto dettagliato come controllare l'integrità di un backup su Windows senza modificare i file originali.\nRisposta:")
                # The last sampled token is not in the live KV state.
                count = 1025 - len(short)
                cases.append(("turn-live-prefix", short, count))
                answer = complete(post, short, count, False)
                save(args.out / f"reference-{len(cases)-1}.json", answer)
                follow = short + answer["tokens"] + tokenize("\nOra riassumi i punti principali in un elenco.")
                cases.append(("turn-live-next", follow, 256))
                save(args.out / f"reference-{len(cases)-1}.json", complete(post, follow, 256, False))
            save(args.out / "cases.json", cases)
        for index, (name, prompt, count) in enumerate(cases):
            if mode == "reference" and name.startswith("turn-"):
                continue
            if mode in ("standard", "aligned") and not name.startswith("turn-"):
                continue
            answer = complete(post, prompt, count, mode != "reference" and name != "rejections")
            save(args.out / f"{mode}-{index}.json", answer)
            timings = answer["timings"]
            print(mode, name, "prompt_n", timings["prompt_n"], "cache_n", timings["cache_n"],
                  "prompt_ms", timings["prompt_ms"], "draft_n", timings.get("draft_n", 0), flush=True)
            if mode == "reference":
                continue
            if name == "turn-live-next" and mode == "aligned" and timings["cache_n"] != 0:
                raise RuntimeError("Reused generated state without a prompt checkpoint")
            ref = json.loads((args.out / f"reference-{index}.json").read_text(encoding="utf-8"))
            for pos, (got, expected) in enumerate(zip(answer["tokens"], ref["tokens"])):
                if got != expected:
                    raise RuntimeError(f"{mode} {name} token {pos}: got {got}, expected {expected}")
            if mode == "auto" and name.startswith("boundary-"):
                if bool(timings.get("draft_n", 0)) != (len(prompt) < 1024):
                    raise RuntimeError(f"Unexpected draft activity for {name}")


def complete(post, tokens, count, cache):
    result = post("/completion", prompt=tokens, temperature=0, seed=42, return_tokens=True,
                  ignore_eos=True, cache_prompt=cache, n_predict=count)
    if len(result["tokens"]) != count:
        raise RuntimeError("Unexpected output length")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="Vulkan0")
    parser.add_argument("--prefill", choices=("0", "1"), default=os.getenv("GGML_VK_DORY_PREFILL", "1"),
                        help="Use optimized RDNA2 prefill (1, default) or V26 dispatch (0)")
    parser.add_argument("--batch", type=int, choices=(512, 1024, 2048), default=2048)
    parser.add_argument("--skip-standard", action="store_true",
                        help="Omit the unaligned checkpoint control from the long suite")
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    if args.prefill not in ("0", "1"):
        parser.error("GGML_VK_DORY_PREFILL must be 0 or 1")
    print("GGML_VK_DORY_PREFILL=" + args.prefill, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    run(args, "reference", cases)
    run(args, "auto", cases)
    text = (args.out / "auto.log").read_text(encoding="utf-8", errors="replace")
    routes = re.findall(r"Dory route: prompt=(\d+) limit=128 cache=1 direct=(\d) watch_replay=(\d)", text)
    expected = [(str(len(p)), str(int(len(p) >= 1024)), str(int(len(p) <= 512)))
                for name, p, _ in cases if name.startswith("boundary-")]
    if routes != expected or "Dory direct prefill:" not in text:
        raise RuntimeError("Routing or fallback eligibility mismatch; see auto.log")
    rejection_log = text.partition("limit=256 cache=0 direct=0 watch_replay=1")[2].split("Dory route:")[0]
    if "Dory direct after" not in rejection_log:
        raise RuntimeError("Fallback not exercised on the rejection prompt; check auto.log and model")
    print("Actual switches after restores:", text.count("Dory direct after"))
    if args.long:
        run(args, "aligned", cases)
        if not args.skip_standard:
            run(args, "standard", cases)


if __name__ == "__main__":
    main()
