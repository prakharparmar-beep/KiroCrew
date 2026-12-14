"""A rested embedding model also gives back its key cache and output buffer pages.

Only a glibc mmap block whose header matches the buffer is advised, and only the
pages after the header. Anything else (a small heap chunk, a block of another
size, two candidates) is left alone. With a real model the vectors after a drop
are byte-identical.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import pathlib
import struct

import pytest

from kiro_crew import embeddings_rest_buffers as bufs
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

if not bufs.supported():  # before the libc bindings below, which only glibc has
    pytest.skip("64-bit Linux on glibc only", allow_module_level=True)

_LIBC = ctypes.CDLL(None)
_LIBC.posix_memalign.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t]
_LIBC.malloc.restype = ctypes.c_void_p
_LIBC.malloc.argtypes = [ctypes.c_size_t]
_LIBC.free.argtypes = [ctypes.c_void_p]
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_SIZE = 40 << 20  # above glibc's largest mmap threshold, as the KV and output buffers are


def _aligned_block(nbytes: int, fill: int) -> int:
    ptr = ctypes.c_void_p()
    assert _LIBC.posix_memalign(ctypes.byref(ptr), 64, nbytes) == 0
    ctypes.memset(ptr.value, fill, nbytes)
    return ptr.value or 0


def _resident_pages(lo: int, hi: int) -> int:
    vec = ctypes.create_string_buffer((hi - lo) // mmap.PAGESIZE)
    assert _LIBC.mincore(lo, hi - lo, vec) == 0
    return sum(b & 1 for b in vec.raw)


@pytest.fixture
def mem_fd():
    fd = os.open("/proc/self/mem", os.O_RDONLY)
    yield fd
    os.close(fd)


def test_a_block_of_the_exact_size_is_found_and_its_pages_go_back_as_zeros(mem_fd):
    ptr = _aligned_block(_SIZE, 0xAB)
    try:
        found = bufs.find_block(mem_fd, _SIZE)
        assert found is not None and found[0] == ptr
        _, lo, hi = found
        assert (
            lo > ptr and hi >= ptr + _SIZE and _resident_pages(lo, hi) == (hi - lo) // mmap.PAGESIZE
        )
        assert bufs._advise([(lo, hi)]) == hi - lo
        assert _resident_pages(lo, hi) == 0
        assert ctypes.string_at(ptr, lo - ptr) == b"\xab" * (lo - ptr)  # the header page stays
        assert ctypes.string_at(lo, 4096) == b"\0" * 4096
    finally:
        _LIBC.free(ptr)  # glibc's header is intact: free() unmaps the block


def test_no_block_or_two_blocks_of_the_size_are_not_a_match(mem_fd):
    assert bufs.find_block(mem_fd, _SIZE + 3 * mmap.PAGESIZE) is None
    a, b = _aligned_block(_SIZE, 1), _aligned_block(_SIZE, 2)
    try:
        assert bufs.find_block(mem_fd, _SIZE) is None
    finally:
        _LIBC.free(a)
        _LIBC.free(b)


def test_a_header_lookalike_in_plain_memory_is_not_a_block(mem_fd):
    with mmap.mmap(-1, _SIZE + 2 * mmap.PAGESIZE) as view:
        # A size word with the mmapped bit set, but no block ends where it says.
        view[48:64] = struct.pack("<QQ", 48, (_SIZE + 123) | 2)
        base = ctypes.addressof(ctypes.c_char.from_buffer(view))
        assert bufs.mmapped_block(mem_fd, base + 64, _SIZE, _SIZE * 2) is None
        assert bufs.find_block(mem_fd, _SIZE) is None


def test_a_small_heap_chunk_is_not_a_block(mem_fd):
    ptr = _LIBC.malloc(4096)
    try:
        assert bufs.mmapped_block(mem_fd, ptr, 0, 1 << 40) is None
    finally:
        _LIBC.free(ptr)


class _Ctx:
    def __init__(self) -> None:
        self.ctx = None
        self.cleared = 0

    def kv_cache_clear(self) -> None:
        self.cleared += 1


class _Llm:
    def __init__(self) -> None:
        self._ctx = _Ctx()


def test_drop_clears_the_kv_cells_first_and_skips_a_moved_block(mem_fd):
    ptr = _aligned_block(_SIZE, 0x5A)
    try:
        llm = _Llm()
        found = bufs.find_block(mem_fd, _SIZE)
        assert found is not None
        _, lo, hi = found
        keys = bufs.key_ranges(ptr, hi, 4, 5 << 20, 5 << 20)
        llm.kiro_crew_kv_block = (*found, keys)  # type: ignore[attr-defined]
        assert bufs.drop_context_buffers(llm) == sum(b - a for a, b in keys)
        assert llm._ctx.cleared == 1
        assert all(_resident_pages(a, b) == 0 for a, b in keys)
        assert _resident_pages(keys[0][1], keys[1][0]) > 0  # the first layer's values stay
        llm.kiro_crew_kv_block = (ptr, lo, hi + mmap.PAGESIZE, keys)  # type: ignore[attr-defined]
        assert bufs.drop_context_buffers(llm) == 0 and llm._ctx.cleared == 1
    finally:
        _LIBC.free(ptr)


def test_key_ranges_are_the_whole_pages_of_each_layers_keys():
    page = mmap.PAGESIZE
    ptr = 10 * page + 64
    ranges = bufs.key_ranges(ptr, ptr + 3 * 8 * page, 3, 4 * page, 4 * page)
    assert ranges == [(11 * page, 14 * page), (19 * page, 22 * page), (27 * page, 30 * page)]


def test_a_model_without_a_runtime_context_is_not_scanned():
    llm = _Llm()
    bufs.locate_kv(llm)
    assert llm.kiro_crew_kv_block is None  # type: ignore[attr-defined]
    assert bufs.drop_context_buffers(llm) == 0


_REAL_MODEL = os.environ.get("KIROCREW_TEST_EMBED_MODEL", "")


@pytest.mark.skipif(not _REAL_MODEL, reason="set KIROCREW_TEST_EMBED_MODEL to a GGUF")
def test_real_model_vectors_are_unchanged_after_the_buffers_go(tmp_path):
    import kiro_crew.embeddings as embeddings_mod
    from kiro_crew.embeddings_model import query_instruction_text

    emb = embeddings_mod.LlamaCppEmbedder(model_path=pathlib.Path(_REAL_MODEL))
    try:
        assert emb.wait_ready(timeout=FALLBACK_TIMEOUT_SECS)
        texts = [query_instruction_text("where did we put the deploy notes"), "a stored note " * 40]
        before = [emb.embed(t) for t in texts]
        llm = emb._llm
        bufs.locate_kv(llm)
        assert llm.kiro_crew_kv_block is not None
        with emb._lock:
            freed = bufs.drop_context_buffers(llm)
        keys = llm.kiro_crew_kv_block[3]
        assert freed >= sum(b - a for a, b in keys) > 0
        assert all(_resident_pages(a, b) == 0 for a, b in keys)
        after = [emb.embed(t) for t in texts]
        assert after == before
    finally:
        emb.close()
