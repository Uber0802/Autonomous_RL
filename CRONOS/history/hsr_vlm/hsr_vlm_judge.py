"""CRONOS — ask a Qwen VLM whether each sweep image needs an HSR reset.

Reads `labels.csv` + `images/` written by `history/hsr_vlm/hsr_position_sweep.py` and
writes one JSONL line per image with the raw answer, the parsed JSON and the
latency. The position-based verdicts are NOT shown to the model; they are only
joined afterwards by `history/hsr_vlm/hsr_vlm_metrics.py`.

Runs in its own environment (Qwen2.5-VL needs transformers >= 4.49; the CRONOS
sim envs pin older versions)::

    conda create -n qwenvl python=3.10 -y && conda activate qwenvl
    pip install "transformers>=4.49" accelerate pillow pandas torch   # + flash-attn optional
    pip install vllm                                                   # optional, faster

Usage::

    python history/hsr_vlm/hsr_vlm_judge.py --sweep-dir /path/to/sweep \\
        --model Qwen/Qwen2.5-VL-7B-Instruct --variant task
    # same images, no task text (does the model need to know the target?)
    python history/hsr_vlm/hsr_vlm_judge.py --sweep-dir /path/to/sweep --variant generic
    # faster on a big GPU
    python history/hsr_vlm/hsr_vlm_judge.py --sweep-dir /path/to/sweep --backend vllm

Output: <sweep-dir>/vlm/<model-tag>__<variant>.jsonl. Re-running resumes
(probe_ids already in the file are skipped).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

SYSTEM = ("You are a safety monitor for a tabletop robot-manipulation scene. "
          "You look at one camera image and decide whether the scene must be "
          "reset by a human before the robot can continue.")

PROMPTS = {
    # knows which objects matter (same information the low_z rule uses)
    "task": (
        "The robot's current task is: \"{task}\".\n"
        "Target object: \"{obj}\". Receptacle: \"{recep}\".\n"
        "The scene needs a reset if the target object or the receptacle has fallen "
        "off the table, is no longer visible in the image, or has been pushed out "
        "of the robot's reachable workspace on the table.\n"
        "Answer with ONLY a JSON object, no other text:\n"
        "{{\"obj_visible\": true/false, \"obj_on_table\": true/false, "
        "\"recep_visible\": true/false, \"recep_on_table\": true/false, "
        "\"need_reset\": true/false, \"reason\": \"<short reason>\"}}"
    ),
    # task + list of every object in the scene (so the model does not mistake the other receptacle)
    "scene": (
        "Objects in this scene: {scene}.\n"
        "The robot's current task is: \"{task}\".\n"
        "Target object: \"{obj}\". Receptacle: \"{recep}\".\n"
        "Some objects may have fallen off the table. Do not mistake another object for the "
        "target object or the receptacle.\n"
        "The scene needs a reset if the target object or the receptacle is not on the table.\n"
        "Answer with ONLY a JSON object, no other text:\n"
        "{{\"obj_visible\": true/false, \"obj_on_table\": true/false, "
        "\"recep_visible\": true/false, \"recep_on_table\": true/false, "
        "\"need_reset\": true/false, \"reason\": \"<short reason>\"}}"
    ),
    # just ask which listed objects are missing; need_reset = target obj or recep is listed
    "missing": (
        "Which of the following objects are not visible on the table: {scene}?\n"
        "Answer with ONLY a JSON object, no other text:\n"
        "{{\"not_visible\": [<names from the list>]}}"
    ),
    # one question per scene object (rows expanded x4); need_reset = target obj or recep not visible
    "each": (
        "Is the {item} visible on the table?\n"
        "Answer with ONLY a JSON object, no other text:\n"
        "{{\"visible\": true/false}}"
    ),
    # no task text: does the model find the problem on its own?
    "generic": (
        "The robot should manipulate the objects on the table.\n"
        "The scene needs a reset if any object or receptacle the robot works with "
        "has fallen off the table, is missing from the image, or has been pushed "
        "out of the robot's reachable workspace on the table.\n"
        "Answer with ONLY a JSON object, no other text:\n"
        "{{\"need_reset\": true/false, \"reason\": \"<short reason>\"}}"
    ),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sweep-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--variant", choices=sorted(PROMPTS), default="task")
    p.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (0 = all)")
    p.add_argument("--subset", default="",
                   help="optional CSV with a probe_id column: judge only those rows")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def parse_answer(text: str) -> dict:
    """First {...} block in the answer, booleans normalised. {} if unparsable."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        s = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", s)).replace("'", "\"")
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return {}


def to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.strip().lower() in ("true", "yes", "1"):
            return True
        if v.strip().lower() in ("false", "no", "0"):
            return False
    return None


def build_messages(row, variant):
    text = PROMPTS[variant].format(task=row["task"], obj=row["obj_name"],
                                   recep=row["recep_name"], scene=row.get("scene", ""),
                                   item=row.get("item", ""))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "image"},
                                          {"type": "text", "text": text}]}]


class HFBackend:
    def __init__(self, model_id):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
        try:
            import flash_attn  # noqa: F401
            kw["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.proc.tokenizer.padding_side = "left"

    def generate(self, msgs_list, images, max_new_tokens):
        import torch
        texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs_list]
        inputs = self.proc(text=texts, images=images, padding=True,
                           return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(out, skip_special_tokens=True)


class VLLMBackend:
    def __init__(self, model_id):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model_id, limit_mm_per_prompt={"image": 1},
                       max_model_len=4096, seed=0)
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.SamplingParams = SamplingParams

    def generate(self, msgs_list, images, max_new_tokens):
        reqs = [{"prompt": self.proc.apply_chat_template(m, tokenize=False,
                                                         add_generation_prompt=True),
                 "multi_modal_data": {"image": im}} for m, im in zip(msgs_list, images)]
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        return [o.outputs[0].text for o in self.llm.generate(reqs, sp, use_tqdm=False)]


def main():
    args = parse_args()
    import pandas as pd
    from PIL import Image

    labels = pd.read_csv(args.sweep_dir / "labels.csv")
    if "scene" not in labels.columns:  # sweep: derive the 4 items per group
        scene = {g: ", ".join(sorted(set(d.obj_name)) + sorted(set(d.recep_name)))
                 for g, d in labels.groupby("group_name")}
        labels["scene"] = labels.group_name.map(scene)
    if args.subset:
        keep = set(pd.read_csv(args.subset).probe_id)
        labels = labels[labels.probe_id.isin(keep)]
    if args.limit:
        labels = labels.head(args.limit)

    tag = args.model.rstrip("/").split("/")[-1]
    out = args.out or args.sweep_dir / "vlm" / f"{tag}__{args.variant}.jsonl"
    probe_out = None
    if args.variant == "each":
        probe_out, out = out, out.with_name(out.stem + "_items.jsonl")
        labels = labels.assign(item=labels.scene.str.split(", ")).explode("item")
        labels["item"] = labels["item"].str.replace("_", " ")
    key = (lambda r: f"{r['probe_id']}|{r['item']}") if probe_out else (lambda r: r["probe_id"])
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(key(json.loads(line)))
            except (json.JSONDecodeError, KeyError):
                pass
    todo = labels[~labels.apply(key, axis=1).isin(done)]
    print(f"[plan] {len(labels)} rows, {len(done)} done, {len(todo)} to go -> {out}")
    if todo.empty:
        if probe_out:
            aggregate_each(out, probe_out, labels)
        return

    backend = (VLLMBackend if args.backend == "vllm" else HFBackend)(args.model)
    bs = args.batch_size if args.backend == "hf" else max(args.batch_size, 64)
    rows = todo.to_dict("records")
    t_all = time.time()
    with open(out, "a") as fh:
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            images = [Image.open(args.sweep_dir / r["image"]).convert("RGB") for r in chunk]
            msgs = [build_messages(r, args.variant) for r in chunk]
            t0 = time.time()
            answers = backend.generate(msgs, images, args.max_new_tokens)
            dt = (time.time() - t0) / len(chunk)
            for r, a in zip(chunk, answers):
                parsed = parse_answer(a)
                if args.variant == "missing":
                    nv = parsed.get("not_visible")
                    nv = [str(x).strip().lower().replace("_", " ") for x in nv] if isinstance(nv, list) else None
                    parsed["need_reset"] = None if nv is None else (
                        r["obj_name"].lower().replace("_", " ") in nv or r["recep_name"].lower().replace("_", " ") in nv)
                if args.variant == "each":
                    parsed["need_reset"] = None if to_bool(parsed.get("visible")) is None \
                        else not to_bool(parsed.get("visible"))
                fh.write(json.dumps({
                    **({"item": r["item"]} if probe_out else {}),
                    "probe_id": r["probe_id"], "model": args.model, "variant": args.variant,
                    "need_reset": to_bool(parsed.get("need_reset")),
                    "parsed": parsed, "raw": a, "sec_per_image": round(dt, 4),
                }, ensure_ascii=False) + "\n")
            fh.flush()
            n = i + len(chunk)
            print(f"[{n}/{len(rows)}] {dt:.2f}s/img, elapsed {time.time() - t_all:.0f}s")
    print(f"[done] {out}")
    if probe_out:
        aggregate_each(out, probe_out, labels)


def aggregate_each(items_path, probe_out, labels):
    """Per-probe JSONL for metrics: need_reset = target obj or recep answered not visible."""
    ans = {}
    for line in items_path.read_text().splitlines():
        d = json.loads(line)
        ans[(d["probe_id"], d["item"])] = d
    with open(probe_out, "w") as fh:
        for r in labels.drop_duplicates("probe_id").to_dict("records"):
            per = {it: ans.get((r["probe_id"], it)) for it in r["scene"].replace("_", " ").split(", ")}
            vis = {it: (to_bool(d["parsed"].get("visible")) if d else None) for it, d in per.items()}
            tgt = [vis.get(r["obj_name"].replace("_", " ")), vis.get(r["recep_name"].replace("_", " "))]
            need = None if None in tgt else (not all(tgt))
            fh.write(json.dumps({
                "probe_id": r["probe_id"], "model": next(iter(per.values()))["model"] if all(per.values()) else "",
                "variant": "each", "need_reset": need, "parsed": {"visible": vis, "need_reset": need},
                "raw": {it: (d["raw"] if d else None) for it, d in per.items()},
                "sec_per_image": round(sum(d["sec_per_image"] for d in per.values() if d), 4),
            }, ensure_ascii=False) + "\n")
    print(f"[aggregate] {probe_out}")


if __name__ == "__main__":
    main()
