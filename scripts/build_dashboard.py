#!/usr/bin/env python3
"""
Build an interactive results dashboard from the team's W&B project.

Reads the public project through the W&B API (no login needed), pulls the run summaries and the logged tables it
needs, and writes one self-contained page with the data inside it: results/dashboard/index.html (open it in any
browser, offline too).

Usage (from the repo root; Python 3 standard library only):
  python scripts/build_dashboard.py            # fetch from W&B and build
  python scripts/build_dashboard.py --offline  # rebuild the page from the data already in index.html
"""
import argparse, datetime, json, os, re, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "dashboard_template.html")
DATA_TAG = '<script id="data" type="application/json">'

GPU_TAGS = {"L4": "L4", "L40S": "L40S", "RTX A6000": "RTX A6000", "A100-SXM4-40GB": "A100"}
ROLES = ("baseline", "optimized", "analysis")
GPU_NAMES = {"NVIDIA L4": "L4", "NVIDIA L40S": "L40S", "NVIDIA RTX A6000": "RTX A6000", "NVIDIA A100-SXM4-40GB": "A100",
             "NVIDIA_L4": "L4", "NVIDIA_A100_SXM4_40GB": "A100"}
KERNEL_VARIANTS = {"V1": "V1 as shipped", "V1c_b256_v8": "V1 fixed", "V3": "V3 (ours)",
                   "F8_V1c": "Fused FP8 as shipped", "F8_V1c_b256_v8": "Fused FP8 fixed"}
ENERGY_VARIANTS = {"V3_r1w8": "V3 (ours)", "AUTH": "Issue author's kernel"}
HEADLINE = [
    ("prefill_8x512", "Prefill 8×512", "tokens/s", "higher", "w8a8/prefill_8x512/tok_s"),
    ("prefill_1x2048", "Prefill 1×2,048", "tokens/s", "higher", "w8a8/prefill_1x2048/tok_s"),
    ("decode_b1", "Decode, batch 1", "ms/token", "lower", "w8a8/decode_b1/tpot_ms"),
    ("decode_b8", "Decode, batch 8", "ms/token", "lower", "w8a8/decode_b8/tpot_ms"),
    ("decode_b64", "Decode, batch 64", "ms/token", "lower", "w8a8/decode_b64/tpot_ms"),
    ("ppl", "WikiText-2 perplexity", "perplexity", "lower", "w8a8/wikitext2_ppl"),
]


class WandbPublic:
    def __init__(self, api, entity, project):
        self.api, self.entity, self.project = api, entity, project

    def query(self, q):
        req = urllib.request.Request(self.api, json.dumps({"query": q}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.load(r)
        if out.get("errors"):
            sys.exit(f"W&B API error: {out['errors'][0].get('message')}")
        return out["data"]["project"]

    def runs(self):
        p = self.query('{ project(name:"%s", entityName:"%s"){ runs(first:500){ edges{ node{ '
                       'name displayName tags state summaryMetrics } } } } }' % (self.project, self.entity))
        if p is None:
            sys.exit(f"project {self.entity}/{self.project} not found or not public")
        return [e["node"] for e in p["runs"]["edges"]]

    def table(self, run_id, path):
        p = self.query('{ project(name:"%s", entityName:"%s"){ run(name:"%s"){ files(names:%s){ edges{ node{ '
                       'name directUrl } } } } } }' % (self.project, self.entity, run_id, json.dumps([path])))
        edges = p["run"]["files"]["edges"]
        if not edges:
            return None
        with urllib.request.urlopen(edges[0]["node"]["directUrl"], timeout=60) as r:
            t = json.load(r)
        return [dict(zip(t["columns"], row)) for row in t["data"]]


def summary(run):
    return json.loads(run.get("summaryMetrics") or "{}")


def logged_tables(run, key_part):
    """(key, file path) of every table in the run summary whose key contains key_part."""
    return [(k, v["path"]) for k, v in summary(run).items()
            if isinstance(v, dict) and v.get("_type") == "table-file" and key_part in k]


def collect(wb, app_url):
    runs = wb.runs()
    by_name = {r["displayName"]: r for r in runs}
    data = {"project": f"{wb.entity}/{wb.project}", "project_url": f"{app_url}/{wb.entity}/{wb.project}",
            "fetched": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "runs": [], "headline": [], "kernels": [], "profiling": [], "energy": []}

    for r in sorted(runs, key=lambda r: r["displayName"]):
        s, tags = summary(r), r["tags"]
        passed, total = s.get("correctness/passed"), s.get("correctness/total")
        data["runs"].append({
            "run": r["displayName"], "url": f"{data['project_url']}/runs/{r['name']}", "state": r["state"],
            "role": next((t for t in tags if t in ROLES), ""),
            "gpu": next((GPU_TAGS[t] for t in tags if t in GPU_TAGS), ""),
            "study": ", ".join(t for t in tags if t not in ROLES and t not in GPU_TAGS),
            "checks": f"{int(passed)}/{int(total)}" if passed is not None and total else ""})

    off, on = summary(by_name["ws9-v3-plugin-off-L4"]), summary(by_name["ws9-v3-plugin-on-L4"])
    for key, label, unit, better, metric in HEADLINE:
        if metric in off and metric in on:
            data["headline"].append({"id": key, "metric": label, "unit": unit, "better": better,
                                     "baseline": off[metric], "optimized": on[metric]})

    for r in runs:
        if r["displayName"].startswith("ws7-8-v1fix-fp8-"):
            for _, path in logged_tables(r, "v1fix_fp8_ratios"):
                for d in wb.table(r["name"], path) or []:
                    for v, label in KERNEL_VARIANTS.items():
                        if d.get(v) is not None:
                            data["kernels"].append({"gpu": GPU_NAMES.get(d["gpu"], d["gpu"]), "l2_mb": d["l2"],
                                                    "cache": d["cache"], "H": d["H"], "T": d["T"],
                                                    "variant": label, "ratio": round(d[v], 4)})
        elif r["displayName"].startswith("ws5-profile-v0v3-"):
            for _, path in logged_tables(r, "ncu_summary"):
                for d in wb.table(r["name"], path) or []:
                    data["profiling"].append({"gpu": GPU_NAMES.get(d["gpu"], d["gpu"]), "cache": d["cache"],
                                              "H": d["H"], "T": d["T"], "variant": d["variant"],
                                              "time_us": d["time_us"], "inst_vs_v0": d["inst_vs_V0"],
                                              "bytes_per_load": d["B_per_ld_inst"], "occupancy": d["occ_ach_%"],
                                              "block": d["block"]})
        elif r["displayName"] == "ws11-energy-L4":
            for _, path in logged_tables(r, "table/energy"):
                for d in wb.table(r["name"], path) or []:
                    data["energy"].append({"variant": ENERGY_VARIANTS.get(d["variant"], d["variant"]),
                                           "H": d["hidden_size"], "T": d["num_tokens"],
                                           "us_per_call": round(d["us_per_call"], 3),
                                           "energy_uj": round(d["energy_uJ_per_call"], 2),
                                           "energy_above_idle_uj": round(d["energy_above_idle_uJ_per_call"], 2)})
    return data


def embedded_data(page_path):
    with open(page_path, encoding="utf-8") as f:
        m = re.search(re.escape(DATA_TAG) + r"(.*?)</script>", f.read(), re.S)
    if not m:
        sys.exit(f"no embedded data in {page_path}")
    return json.loads(m.group(1).replace("<\\/", "</"))


def render(data, out_dir):
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__DATA__*/{}", blob)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {os.path.relpath(out_dir, ROOT)}/index.html: {len(data['runs'])} runs, "
          f"{len(data['kernels'])} kernel ratios, {len(data['profiling'])} profile rows, {len(data['energy'])} energy rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entity", default="ta2828-columbia-university")
    ap.add_argument("--project", default="hpml-int8")
    ap.add_argument("--api", default="https://api.forge.coreweave.com/graphql", help="W&B GraphQL endpoint")
    ap.add_argument("--app-url", default="https://forge.coreweave.com/wandb", help="W&B web address, for run links")
    ap.add_argument("--offline", action="store_true", help="rebuild from the data already in <out>/index.html")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "dashboard"))
    a = ap.parse_args()
    if a.offline:
        data = embedded_data(os.path.join(a.out, "index.html"))
    else:
        data = collect(WandbPublic(a.api, a.entity, a.project), a.app_url)
    render(data, a.out)


if __name__ == "__main__":
    main()
