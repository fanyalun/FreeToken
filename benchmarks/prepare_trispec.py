"""Build matching 64-request panels for Qwen3.6 and Gemma 4 from local test splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
from collections import Counter, defaultdict
from pathlib import Path

from trispec_vision import read_image, vision_config

SEED = 1844


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template([dict(role="user", content=prompt)], add_generation_prompt=True,
                                         tokenize=True, enable_thinking=False, return_dict=False)


def text_groups(task, path):
    import pyarrow.parquet as pq

    data = pq.read_table(path).to_pylist()
    groups = defaultdict(list)
    if task == "cnn":
        data.sort(key=lambda row: len(row["article"].split()))
        for i, row in enumerate(data):
            prompt = "Summarize the following news article in three sentences. Return only the summary.\n\n"
            groups[f"Q{i * 4 // len(data) + 1}"].append((row["id"], prompt + row["article"]))
    else:
        for row in data:
            choices = [x for x in row["options"] if x != "N/A"]
            labels = string.ascii_uppercase[:len(choices)]
            index = row["answer_index"]
            if labels[index] != row["answer"] or choices[index] != row["options"][index]:
                raise ValueError(f"Invalid answer index for question {row['question_id']}")
            options = "\n".join(f"{key}. {value}" for key, value in zip(labels, choices, strict=True))
            prompt = ("Select the best answer. Give a brief explanation, then end with exactly one plain-text "
                      "line in the format Final answer: X where X is the capital letter of your chosen option.\n\n"
                      + row["question"] + "\n\n" + options)
            groups[row["category"]].append((str(row["question_id"]), prompt))
    if len(groups) != (4 if task == "cnn" else 14):
        raise ValueError(f"Unexpected number of groups for {task}")
    return groups


def text_panel(groups, tokenizers, count, limit, excluded=()):
    rng = random.Random(SEED)
    per_group, extra = divmod(count, len(groups))
    larger = set(rng.sample(sorted(groups), extra))
    pools = {g: list(groups[g]) for g in sorted(groups)}
    for pool in pools.values():
        rng.shuffle(pool)
    seen = {r["prompt"] for r in excluded}
    used = {r["id"] for r in excluded}
    selected = []
    for turn in range(per_group + bool(extra)):
        order = [g for g in pools if turn < per_group or g in larger]
        rng.shuffle(order)
        for group in order:
            while pools[group]:
                uid, prompt = pools[group].pop()
                if uid in used or prompt in seen:
                    continue
                ids = {m: encode(t, prompt) for m, t in tokenizers.items()}
                if max(map(len, ids.values())) <= limit:
                    selected.append(dict(id=uid, group=group, prompt=prompt, ids=ids))
                    seen.add(prompt)
                    used.add(uid)
                    break
            else:
                raise ValueError(f"Too few eligible prompts in {group}")
    return selected


def image_rounds(groups):
    rng = random.Random(SEED)
    pools = {g: list(groups[g]) for g in sorted(groups)}
    for pool in pools.values():
        rng.shuffle(pool)
    while True:
        for group in rng.sample(sorted(pools), len(pools)):
            yield group, pools[group]


def next_image(group, pool, image_root, seen):
    while pool:
        row = pool.pop()
        data = read_image(image_root, row["image"])
        digest = hashlib.sha256(data).hexdigest()
        if digest not in seen:
            return row, digest, data
    raise ValueError(f"Too few unique images in {group}")


def image_panel(path, image_root, targets):
    from freetoken.core import SamplingParams
    from freetoken.message import TokenizeMsg
    from freetoken.mm.processor import get_mm_processor
    from freetoken.tokenizer.tokenize import TokenizeManager
    from freetoken.utils import load_tokenizer

    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["topic"]].append(row)
    if len(groups) != 6:
        raise ValueError("Expected six MMSpec topics")
    # Reconstruct the 13 draws per topic held out for the pilot.
    seen = set()
    pilot = image_rounds(groups)
    for _ in range(13 * len(groups)):
        group, pool = next(pilot)
        _, digest, _ = next_image(group, pool, image_root, seen)
        seen.add(digest)

    tokens = {m: TokenizeManager(load_tokenizer(p)) for m, p in targets.items()}
    processors = {m: get_mm_processor(p, vision_config()) for m, p in targets.items()}
    selected = []
    for group, pool in image_rounds(groups):
        # Replace overlong prompts within the same topic.
        while True:
            r, digest, raw = next_image(group, pool, image_root, seen)
            item = dict(id=r["id"], group=group, prompt=r["turns"][0], image=r["image"], sha256=digest,
                        ids={}, expanded={}, hash={}, visual={})
            for model, tok in tokens.items():
                parts = [dict(type="image"), dict(type="text", text=item["prompt"])]
                msg = TokenizeMsg(uid=len(selected), text=[dict(role="user", content=parts)], images=[raw],
                                  sampling_params=SamplingParams(), chat_template_kwargs={"enable_thinking": False})
                text = tok.render_prompt(msg)
                ids = tok.tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).view(-1).int()
                result = processors[model].apply(ids, [raw])
                image, = result.mm_items
                item["ids"][model] = ids.tolist()
                item["expanded"][model] = result.input_ids.tolist()
                item["hash"][model] = image.hash
                item["visual"][model] = image.num_tokens
            if max(map(len, item["expanded"].values())) <= 450:
                seen.add(digest)
                selected.append(item)
                break
        if len(selected) == 64:
            return selected


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q36", required=True, help="Local Qwen3.6 checkpoint")
    parser.add_argument("--g4", required=True, help="Local Gemma 4 checkpoint")
    parser.add_argument("--cnn", type=Path, required=True, help="CNN/DailyMail 3.0.0 test parquet")
    parser.add_argument("--mmlu", type=Path, required=True, help="MMLU-Pro test parquet")
    parser.add_argument("--mmspec", type=Path, required=True, help="MMSpec test JSONL")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    targets = dict(q36=args.q36, g4=args.g4)
    tokenizers = {m: AutoTokenizer.from_pretrained(p, local_files_only=True) for m, p in targets.items()}
    inputs = {m: {} for m in targets}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        with (args.output_dir / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=1)

    for task, path in (("cnn", args.cnn), ("mmlu", args.mmlu), ("mmspec", args.mmspec)):
        if task == "mmspec":
            rows = image_panel(path, args.image_root, targets)
        else:
            groups = text_groups(task, path)
            pilot = text_panel(groups, {"q36": tokenizers["q36"]}, 32, 1728)
            rows = text_panel(groups, tokenizers, 64, 1728 if task == "cnn" else 450, pilot)
        if len({r["id"] for r in rows}) != 64:
            raise ValueError(f"Expected 64 distinct {task} IDs")
        meta = dict(task=task, file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=SEED,
                    thinking=False, allow_truncation=False, quota=dict(Counter(r["group"] for r in rows)))
        save(task + ".json", dict(source=meta, rows=rows))
        for model in targets:
            inputs[model][task] = [r.get("expanded", r["ids"])[model] for r in rows]
        print(task, meta["quota"], flush=True)
    for model in inputs:
        save(model + "-input.json", inputs[model])


if __name__ == "__main__":
    main()
