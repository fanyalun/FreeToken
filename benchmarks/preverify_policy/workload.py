"""Freeze the text and image requests for the Pre-Verify policy benchmark."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import mimetypes
from pathlib import Path
import random
import time
from urllib.parse import quote
from urllib.request import urlopen


MMSPEC_REVISION = "290486861eabd746075ca776adb66175636c1fc0"
MMSPEC_ROOT = (
    f"https://raw.githubusercontent.com/killthefullmoon/MMSpec/{MMSPEC_REVISION}/dataset/MMSpec/test"
)
DATASETS = ("gsm8k", "humaneval", "mmspec")
IMAGE_MAX_TOKENS = 1024
MAX_INPUT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 256
SEED = 1844


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest["version"] != 1 or manifest["split"] not in ("calibration", "evaluation"):
        raise ValueError(f"Unrecognized workload manifest {path}")
    return manifest


def load_workload(path, *, key="samples"):
    """Return jobs with each image path resolved against the manifest."""
    path = Path(path).resolve()
    jobs = read_manifest(path)[key]
    seen = set()
    for job in jobs:
        if not job["prompt"].strip() or job["id"] in seen:
            raise ValueError(f"Empty or duplicate workload entry {job['id']!r}")
        seen.add(job["id"])
        if job.get("image"):
            image = (path.parent / job["image"]).resolve()
            if not image.is_relative_to(path.parent):
                raise ValueError(f"Image must live inside the manifest directory: {image}")
            if sha256(image.read_bytes()) != job["image_sha256"]:
                raise ValueError(f"Image checksum changed: {image}")
            job["image"] = image
    if not jobs:
        raise ValueError(f"No {key} in {path}")
    return jobs


def messages(job, *, http=True):
    content = job["prompt"]
    if job.get("image"):
        if http:
            image = Path(job["image"])
            mime = mimetypes.guess_type(image)[0]
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                raise ValueError(f"Unsupported image MIME type for {image}")
            encoded = base64.b64encode(image.read_bytes()).decode("ascii")
            part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        else:
            part = {"type": "image"}
        content = [part, {"type": "text", "text": content}]
    return [{"role": "user", "content": content}]


def _download(name):
    for attempt in range(3):
        try:
            with urlopen(f"{MMSPEC_ROOT}/{quote(name, safe='/')}", timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def _text_data(gsm8k, humaneval):
    try:
        from pyarrow.parquet import read_table
    except ImportError as error:
        raise RuntimeError("Preparing text datasets requires pyarrow in the workload environment") from error

    def gsm(split, count):
        path = gsm8k / "main" / f"{split}-00000-of-00001.parquet"
        return [
            dict(id=f"gsm8k/{split}/{idx}", dataset="gsm8k", source_id=f"{split}/{idx}", prompt=row["question"])
            for idx, row in enumerate(read_table(path, columns=["question"]).slice(0, count).to_pylist())
        ]

    candidates = read_table(
        humaneval / "openai_humaneval" / "test-00000-of-00001.parquet",
        columns=["task_id", "prompt"],
    ).slice(0, 24).to_pylist()
    code = [
        dict(id=row["task_id"], dataset="humaneval", source_id=row["task_id"],
             prompt=f"Complete the following Python function. Return the completed function in a Python code block.\n\n{row['prompt']}")
        for row in candidates
    ]
    return [gsm("test", 16), code[:16]], [gsm("train", 8), code[16:24]]


def _image_data(out, local, check_prompt):
    image_dir = out / "images"
    image_dir.mkdir(exist_ok=True)

    def fetch(name):
        return (local / name).read_bytes() if local else _download(name)

    rows = defaultdict(list)
    raw_metadata = fetch("mmspec.jsonl")
    for line in raw_metadata.splitlines():
        row = json.loads(line)
        if row["image"] and row["turns"] and row["turns"][0].strip():
            rows[row["topic"]].append(row)
    generator = random.Random(SEED)
    topics = sorted(rows)
    for topic in topics:
        generator.shuffle(rows[topic])
    seen_hashes = set()
    seen_ids = set()

    def take(groups, topic, count):
        for _ in range(count):
            while rows[topic]:
                row = rows[topic].pop()
                filename = row["image"]
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid MMSpec image filename {filename}")
                target = image_dir / filename
                raw = target.read_bytes() if target.exists() else fetch(f"images/{filename}")
                digest = sha256(raw)
                if digest in seen_hashes or row["id"] in seen_ids:
                    continue
                job = dict(id=f"mmspec/{row['id']}", dataset="mmspec", source_id=row["id"],
                           prompt=row["turns"][0], topic=topic, image=target.relative_to(out).as_posix(),
                           image_sha256=digest)
                if not check_prompt(job, raw):
                    continue
                target.write_bytes(raw)
                seen_hashes.add(digest)
                seen_ids.add(row["id"])
                groups.append(job)
                break
            else:
                raise ValueError(f"Insufficient eligible MMSpec images for {topic}")

    evaluation, calibration, warmup = [], [], []
    for idx, topic in enumerate(topics):
        take(evaluation, topic, 16 // len(topics) + (idx < 16 % len(topics)))
        take(calibration, topic, 8 // len(topics) + (idx < 8 % len(topics)))
    take(warmup, "general vqa", 1)
    return evaluation, calibration, warmup[0], sha256(raw_metadata)


def prepare(args):
    from freetoken.core import SamplingParams
    from freetoken.message import TokenizeMsg
    from freetoken.mm.config import MultimodalConfig
    from freetoken.mm.processor import get_mm_processor
    from freetoken.tokenizer.tokenize import TokenizeManager
    from freetoken.utils import load_tokenizer

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{split}.json").exists() for split in ("calibration", "evaluation")):
        raise FileExistsError(f"Select a fresh workload directory instead of {out}")
    model = str(args.model.resolve())
    mm = MultimodalConfig(image_max_tokens=IMAGE_MAX_TOKENS)
    processor = get_mm_processor(model, mm)
    if processor is None:
        raise ValueError("The checkpoint needs a supported vision tower")
    tokenizer = TokenizeManager(load_tokenizer(model), processor)

    def check_prompt(job, raw=None):
        request = TokenizeMsg(uid=0, text=messages(job, http=False),
                              sampling_params=SamplingParams(),
                              chat_template_kwargs={"enable_thinking": False},
                              images=None if raw is None else [raw])
        tokenized, = tokenizer.tokenize([request])
        prompt_tokens = tokenized.input_ids.numel()
        job["prompt_tokens"] = prompt_tokens
        job["image_tokens"] = sum(end - start for item in tokenized.mm_items or []
                                  for start, end in item.offsets)
        return prompt_tokens <= MAX_INPUT_TOKENS

    evaluation, calibration = _text_data(args.gsm8k, args.humaneval)
    for group in (*evaluation, *calibration):
        for item in group:
            if not check_prompt(item):
                raise ValueError(f"Text prompt is too long: {item['id']}")
    images, calibration_images, warm_image, metadata_sha256 = _image_data(
        out, args.mmspec_root, check_prompt,
    )
    warm_text = dict(id="warmup/text", dataset="warmup", source_id="warmup/text",
                     prompt="Explain one way to sum the integers from 1 through 100.")
    check_prompt(warm_text)
    for split, groups, count in (("evaluation", [*evaluation, images], 16),
                                 ("calibration", [*calibration, calibration_images], 8)):
        samples = [sample for trio in zip(*groups, strict=True) for sample in trio]
        counts = Counter(row["dataset"] for row in samples)
        if counts != {dataset: count for dataset in DATASETS}:
            raise ValueError(f"Unexpected {split} input counts: {counts}")
        write_json(out / f"{split}.json", dict(
            version=1, split=split, samples=samples, warmup=[warm_text, warm_image],
            counts=counts, max_input_tokens=MAX_INPUT_TOKENS,
            max_output_tokens=MAX_OUTPUT_TOKENS, image_max_tokens=IMAGE_MAX_TOKENS,
            enable_thinking=False, mmspec_revision=MMSPEC_REVISION,
            mmspec_source=f"https://github.com/killthefullmoon/MMSpec/tree/{MMSPEC_REVISION}/dataset/MMSpec/test",
            mmspec_metadata_sha256=metadata_sha256, seed=SEED,
        ))
        print(f"{split}: {counts}; {out / (split + '.json')}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gsm8k", type=Path, default=repo / "datasets/gsm8k")
    parser.add_argument("--humaneval", type=Path, default=repo / "datasets/humaneval")
    parser.add_argument("--mmspec-root", type=Path, help="Local checkout of the pinned MMSpec test split")
    prepare(parser.parse_args())
