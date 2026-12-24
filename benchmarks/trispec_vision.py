"""CPU preprocessing for MMSpec. GPU vision encoding stays in the timed queue."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


def vision_config():
    from freetoken.mm.config import MultimodalConfig

    return MultimodalConfig(disabled_encoders=frozenset(["audio"]), image_max_tokens=280, encoder_weights="host")


def read_image(root: Path, name: str) -> bytes:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Image path is outside the MMSpec image directory")
    return path.read_bytes()


class VisionInput(ExitStack):
    def __init__(self, llm, panel, image_root, model, prompts):
        super().__init__()
        import torch

        rows = json.loads(panel.read_bytes())["rows"][:len(prompts)]
        self.hashes = [r["hash"][model] for r in rows]
        if len(set(self.hashes)) != len(prompts):
            raise ValueError("MMSpec requires a distinct image for each request")
        self.images = [[read_image(image_root, r["image"])] for r in rows]
        self.tokens = [r["ids"][model] for r in rows]
        self.questions = [
            llm.tokenizer.apply_chat_template([dict(role="user", content=r["prompt"])], add_generation_prompt=True,
                                              tokenize=True, enable_thinking=False, return_dict=False)
            for r in rows
        ]
        self.encodes = []
        cached = {}
        for i, raw in enumerate(self.images):
            if hashlib.sha256(raw[0]).hexdigest() != rows[i]["sha256"]:
                raise ValueError(f"MMSpec image digest mismatch at row {i}")
            ids = torch.tensor(self.tokens[i], dtype=torch.int32, device="cpu")
            value = llm._mm_processor.apply(ids, raw)
            if value.input_ids.tolist() != prompts[i] or len(value.mm_items) != 1:
                raise ValueError(f"Unexpected image expansion at row {i}")
            item = value.mm_items[0]
            if (item.feature is None or item.precomputed_embeddings is not None
                    or item.hash != self.hashes[i] or item.num_tokens != rows[i]["visual"][model]):
                raise ValueError(f"Unexpected image features at row {i}")
            cached[id(raw)] = value

        def prepared(ids, raw):
            value = cached[id(raw)]
            return replace(value, mm_items=[replace(item) for item in value.mm_items])

        encode = llm.engine.model.encode

        def record(item):
            self.encodes.append(item.hash)
            return encode(item)

        self.enter_context(patch.object(llm._mm_processor, "apply", prepared))
        self.enter_context(patch.object(llm.engine.model, "encode", record))
