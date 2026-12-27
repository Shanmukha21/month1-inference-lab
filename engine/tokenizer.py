"""Text to tokens and back: chat formatting and incremental decoding."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


class TextStream:
    """Turns generated tokens into text, holding back anything not yet certain.

    Text is held back while it ends in an incomplete character, or while it could be the
    beginning of a stop string. A stop string itself is never returned.
    """

    def __init__(self, decoder, stop: Sequence[str]) -> None:
        self._decoder = decoder
        self._stop = [s for s in stop if s]
        self._held = ""
        self.stopped = False

    def push(self, token: int) -> str:
        """Add a token and return the text that became certain."""
        if self.stopped:
            return ""
        self._held += self._decoder.step(token) or ""
        hits = [i for s in self._stop if (i := self._held.find(s)) >= 0]
        if hits:
            self.stopped = True
            text, self._held = self._held[: min(hits)], ""
            return text
        keep = max((self._overlap(s) for s in self._stop), default=0)
        cut = len(self._held) - keep
        text, self._held = self._held[:cut], self._held[cut:]
        return text

    def finish(self) -> str:
        """Return text that was held back for a stop string that never completed."""
        text, self._held = self._held, ""
        return text

    def _overlap(self, stop: str) -> int:
        longest = min(len(stop) - 1, len(self._held))
        return next(
            (n for n in range(longest, 0, -1) if self._held.endswith(stop[:n])), 0
        )


class ChatTokenizer:
    """Tokenizer with the ChatML prompt format used by SmolLM2 and similar models."""

    def __init__(self, model_dir: Path) -> None:
        self._tokenizer = Tokenizer.from_file(model_dir / "tokenizer.json").compile()
        self._special = {t.content: i for i, t in self._tokenizer.added_tokens.items()}
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        eos = config.get("eos_token_id")
        ids = eos if isinstance(eos, list) else [eos]
        self.stop_ids = frozenset(i for i in ids if i is not None)
        self.supports_chat = {IM_START, IM_END} <= self._special.keys()
        # The default system prompt is part of the model's own template.
        template_file = model_dir / "tokenizer_config.json"
        self._default_system = ""
        if template_file.exists():
            template = json.loads(template_file.read_text(encoding="utf-8")).get(
                "chat_template", ""
            )
            opening = f"'{IM_START}system\n"
            if isinstance(template, str) and opening in template:
                rest = template.split(opening, 1)[1]
                self._default_system = rest.split(IM_END, 1)[0]

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def _encode_untrusted(self, text: str) -> list[int]:
        """Encode text so that "<|im_end|>" typed by a user stays plain text."""
        return self._tokenizer.encode(
            text, add_special_tokens=False, encode_special_tokens=True
        ).ids

    def encode_chat(self, messages: Sequence[tuple[str, str]]) -> list[int]:
        """Encode (role, content) pairs, ending where the assistant's reply begins."""
        if not self.supports_chat:
            raise ValueError("This model has no chat format; use /v1/completions")
        messages = list(messages)
        if messages[0][0] != "system" and self._default_system:
            messages.insert(0, ("system", self._default_system))
        ids: list[int] = []
        for role, content in messages:
            ids += [
                self._special[IM_START],
                *self._encode_untrusted(f"{role}\n{content}"),
            ]
            ids += [self._special[IM_END], *self._encode_untrusted("\n")]
        return [*ids, self._special[IM_START], *self._encode_untrusted("assistant\n")]

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(ids)

    def stream(self, prompt: Sequence[int], stop: Sequence[str] = ()) -> TextStream:
        # A few prompt tokens are enough context to get leading spaces right.
        context = list(prompt[-8:])
        return TextStream(
            self._tokenizer.decode_stream(context, skip_special_tokens=True), stop
        )
