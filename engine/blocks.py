"""Paged KV-cache bookkeeping with prefix sharing.

The KV cache is split into blocks of 64 token positions. A sequence owns a list of
blocks. Once a block is full its contents never change, so it can be shared: it is filed
under a digest of all tokens up to its end, and a later prompt that starts with the same
tokens reuses it instead of computing it again.

A block is always in exactly one state:
  in use   refs > 0, held by one or more sequences
  cached   refs == 0 but filed under a digest; reusable, and evicted oldest first
  free     holds nothing of value
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np

ROOT_DIGEST = b""


def chain_digest(parent: bytes, tokens: Sequence[int]) -> bytes:
    """Digest of a block's tokens and, through ``parent``, of everything before them."""
    data = np.asarray(tokens, np.int32).tobytes()
    return hashlib.blake2b(parent + data, digest_size=16).digest()


class BlockManager:
    def __init__(
        self, count: int, block_tokens: int, *, prefix_cache: bool = True
    ) -> None:
        self.count = count
        self.block_tokens = block_tokens
        self.prefix_cache = prefix_cache
        self._refs = [0] * count
        self._digest: list[bytes | None] = [None] * count
        self._by_digest: dict[bytes, int] = {}
        self._free = list(range(count - 1, -1, -1))
        self._cached: OrderedDict[int, None] = OrderedDict()  # oldest first

    @property
    def available(self) -> int:
        """Blocks that can be allocated now, counting cached ones that would be evicted."""
        return len(self._free) + len(self._cached)

    @property
    def in_use(self) -> int:
        return self.count - self.available

    def allocate(self) -> int | None:
        if self._free:
            block = self._free.pop()
        elif self._cached:
            block, _ = self._cached.popitem(last=False)
            del self._by_digest[self._digest[block]]
            self._digest[block] = None
        else:
            return None
        self._refs[block] = 1
        return block

    def match(self, tokens: Sequence[int]) -> tuple[list[int], bytes]:
        """Take a reference on the longest cached run of full blocks at the start of tokens.

        At least one token is always left over, because the model has to process a token
        to produce the next one. Returns the blocks and the digest of the last one.
        """
        blocks: list[int] = []
        digest = ROOT_DIGEST
        if not self.prefix_cache:
            return blocks, digest
        size = self.block_tokens
        for start in range(0, len(tokens) - size, size):
            following = chain_digest(digest, tokens[start : start + size])
            block = self._by_digest.get(following)
            if block is None:
                break
            if self._refs[block] == 0:
                del self._cached[block]
            self._refs[block] += 1
            blocks.append(block)
            digest = following
        return blocks, digest

    def file(self, block: int, digest: bytes) -> None:
        """Make a full block findable. A duplicate of a filed block stays private."""
        if self.prefix_cache and digest not in self._by_digest:
            self._by_digest[digest] = block
            self._digest[block] = digest

    def release(self, blocks: Sequence[int]) -> None:
        # Last block first, so a shared prefix outlives the less reusable tail.
        for block in reversed(blocks):
            self._refs[block] -= 1
            if self._refs[block] == 0:
                if self._digest[block] is None:
                    self._free.append(block)
                else:
                    self._cached[block] = None

    def check(self) -> None:
        """Assert internal consistency (used by the tests)."""
        free, cached = set(self._free), set(self._cached)
        assert len(free) == len(self._free)
        assert not free & cached
        for block in range(self.count):
            assert self._refs[block] >= 0
            assert (self._refs[block] == 0) == (block in free or block in cached)
            assert not (block in free and self._digest[block] is not None)
            assert not (block in cached and self._digest[block] is None)
        assert self._by_digest == {
            d: b for b, d in enumerate(self._digest) if d is not None
        }
