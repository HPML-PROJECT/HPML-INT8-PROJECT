#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = ["The capital of France is", "Explain what a GPU is in one sentence:",
           "def fibonacci(n):", "The three primary colors are"]
MODEL = "nytopop/Qwen3-1.7B.w8a8"


def child(mode, out_path):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vllm-evaluation"))
    from vllm_eval import common as C
    llm = C.make_llm(MODEL, max_model_len=2048, enforce_eager=(mode == "eager"))
    res = {"plugin": None, "layers": None}
    try:
        import hpml_v3_plugin
        res["plugin"] = dict(hpml_v3_plugin.STATE)
        from hpml_v3_plugin.patch import count_v3_layers
        res["layers"] = llm.apply_model(count_v3_layers)
    except Exception as e:
        res["plugin_error"] = f"{type(e).__name__}: {e}"
    outs = llm.generate(PROMPTS, C.sampling(32))
    res["texts"] = [o.outputs[0].text for o in outs]
    res["tokens"] = [list(o.outputs[0].token_ids) for o in outs]
    json.dump(res, open(out_path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["eager", "graphs"], choices=["eager", "graphs"])
    ap.add_argument("--child", nargs=2, metavar=("MODE", "OUT"))
    ap.add_argument("--out-dir", default="results/l4/smoke")
    a = ap.parse_args()
    if a.child:
        return child(*a.child)
    os.makedirs(a.out_dir, exist_ok=True)
    ok_all = True
    for mode in a.modes:
        r = {}
        for v3 in ("0", "1"):
            out = os.path.join(a.out_dir, f"smoke_{mode}_v3{v3}.json")
            env = dict(os.environ, HPML_V3=v3, VLLM_DISABLE_COMPILE_CACHE="1", VLLM_ALLOW_INSECURE_SERIALIZATION="1")
            print(f"== {mode}, HPML_V3={v3} ==", flush=True)
            p = subprocess.run([sys.executable, __file__, "--child", mode, out], env=env)
            if p.returncode != 0 or not os.path.exists(out):
                print(f"   FAILED (exit {p.returncode}) - scroll up for the error")
                ok_all = False
                break
            r[v3] = json.load(open(out))
        if len(r) < 2:
            continue
        on = r["1"]
        print(f"   plugin: {on.get('plugin')}  layers: {on.get('layers')}  {on.get('plugin_error', '')}")
        layers = (on.get("layers") or [{}])[0]
        enabled = (on.get("plugin") or {}).get("enabled") and layers.get("v3_layers") == layers.get("decoder_layers") > 0
        same = []
        for i, (t0, t1) in enumerate(zip(r["0"]["tokens"], r["1"]["tokens"])):
            k = next((j for j, (u, v) in enumerate(zip(t0, t1)) if u != v), len(t0))
            same.append(k)
            print(f"   prompt {i}: first {k}/{len(t0)} tokens identical | off: {r['0']['texts'][i][:60]!r}")
            print(f"   {'':9s}{'':32s} on:  {r['1']['texts'][i][:60]!r}")
        good = bool(enabled) and all(len(t) > 0 for t in r["1"]["tokens"])
        print(f"   {mode}: {'PASS' if good else 'FAIL'} (V3 on all layers: {bool(enabled)}; "
              f"first identical tokens per prompt, for reference: {same})")
        ok_all &= good
    print("\nRESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
