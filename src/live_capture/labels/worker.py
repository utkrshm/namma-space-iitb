"""Batch label inference with vLLM, run as a script in its own Python environment.

Called by `src.labeling.vllm_backend` with the interpreter from `labeling.vllm_python`; it must
not import the `src` package (that environment has vLLM's torch, not the pipeline's).

Input  (requests JSONL, one per frame): {"key": int, "images": [path, ...], "prompt": str,
        "retry_prompt": str}. The last image is the one being labelled; earlier ones are context.
Output (results JSONL, appended, one per frame): {"key": int, "answer": dict | null,
        "raw": str, "retried": bool}. Keys already present in the output are skipped, so an
        interrupted run resumes where it stopped.

Usage: python vllm_worker.py <requests.jsonl> <results.jsonl> <model_dir>
       [--long-side 1024] [--max-new-tokens 1536] [--chunk 256]
"""

import argparse
import json
from pathlib import Path

from PIL import Image


def parse(raw):
    """Accept {"detections":[...]} or a bare JSON list (Qwen answers with a list); return a dict."""
    text = raw.split("</think>")[-1].strip()
    if "```" in text:
        text = text.split("```json")[-1].split("```")[0] if "```json" in text else text.split("```")[1]
    text = text.strip()
    try:
        if text.startswith("["):
            return {"detections": json.loads(text[text.index("[") : text.rindex("]") + 1])}
        result = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except (ValueError, TypeError):
        return None
    return result if isinstance(result, dict) else None


def load(path, long_side):
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((long_side, long_side))
        return image.copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("requests", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("model")
    parser.add_argument("--long-side", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--chunk", type=int, default=256)
    args = parser.parse_args()

    requests = [json.loads(line) for line in args.requests.read_text().splitlines() if line.strip()]
    done = set()
    if args.results.exists():
        done = {
            json.loads(line)["key"]
            for line in args.results.read_text().splitlines()
            if line.strip()
        }
    todo = [r for r in requests if r["key"] not in done]
    print(
        f"vllm worker: {len(requests)} requests, {len(done)} already answered, {len(todo)} to run",
        flush=True,
    )
    if not todo:
        return

    from vllm import LLM, SamplingParams

    max_images = max(len(r["images"]) for r in todo)
    llm = LLM(
        model=args.model,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        limit_mm_per_prompt={"image": max_images},
        max_num_seqs=32,  # vLLM's default (256) runs a 16 GB GPU out of memory in warm-up.
        seed=0,
    )
    # Greedy decoding with the same repetition penalty as the transformers backend.
    params = SamplingParams(temperature=0, max_tokens=args.max_new_tokens, repetition_penalty=1.1)
    template = {"enable_thinking": False}

    def conversation(paths, prompt):
        content = [{"type": "image_pil", "image_pil": load(p, args.long_side)} for p in paths]
        return [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]

    with args.results.open("a") as out:
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start : start + args.chunk]
            outputs = llm.chat(
                [conversation(r["images"], r["prompt"]) for r in chunk],
                params,
                chat_template_kwargs=template,
                use_tqdm=False,
            )
            raws = [o.outputs[0].text.strip() for o in outputs]
            answers = [parse(raw) for raw in raws]

            # Invalid answers get one retry on the labelled image alone (as the transformers path).
            failed = [n for n, answer in enumerate(answers) if answer is None]
            retried = set()
            if failed:
                retry_outputs = llm.chat(
                    [
                        conversation(chunk[n]["images"][-1:], chunk[n]["retry_prompt"])
                        for n in failed
                    ],
                    params,
                    chat_template_kwargs=template,
                    use_tqdm=False,
                )
                for n, o in zip(failed, retry_outputs, strict=True):
                    retried.add(n)
                    raws[n] = raws[n] + "\n--- retry ---\n" + o.outputs[0].text.strip()
                    answers[n] = parse(o.outputs[0].text)

            for n, request in enumerate(chunk):
                out.write(
                    json.dumps(
                        {
                            "key": request["key"],
                            "answer": answers[n],
                            "raw": raws[n],
                            "retried": n in retried,
                        }
                    )
                    + "\n"
                )
            out.flush()
            print(
                f"vllm worker: {start + len(chunk)}/{len(todo)} frames, "
                f"{len(failed)} retried in this chunk",
                flush=True,
            )


if __name__ == "__main__":
    main()
