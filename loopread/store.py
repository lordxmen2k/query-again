"""Pages, a pager that counts, and a bulk-loaded B+tree.

A model is one file of fixed pages.  Every byte the model reads is read through
Pager.read, which counts the page.  The tree is bulk loaded from a sorted list
of (key, value) pairs; a value longer than INLINE bytes is kept in a page chain.
"""
from __future__ import annotations

import json
import struct

PAGE = 4096
INLINE = 192
MAGIC = b"LOOPRD01"

# leaf page    : u8 kind=0 | u16 n | u32 next | n * (u16 klen, key, u8 flag, payload)
#                payload flag 0: u16 vlen, val        flag 1: u32 first, u32 npages, u32 nbytes
# internal page: u8 kind=1 | u16 n | 2 pad | n * (u16 klen, max_key_of_child, u32 child)
# chain page   : u32 next | data
HEADER = 7


class Pager:
    """A page-addressed file.  read() is the only way to touch it, and it counts."""

    def __init__(self, path, page=PAGE, cache=0, writable=False):
        self.path = path
        self.page = page
        self.cache = cache
        self._cache = {}
        self._f = open(path, "r+b" if writable else "rb")
        self.reads = 0
        self.hits = 0

    def read(self, pid):
        if self.cache and pid in self._cache:
            self.hits += 1
            return self._cache[pid]
        self._f.seek(int(pid) * self.page)
        data = self._f.read(self.page)
        self.reads += 1
        if len(data) < self.page:
            data = data + b"\x00" * (self.page - len(data))
        if self.cache:
            if len(self._cache) >= self.cache:
                self._cache.clear()
            self._cache[pid] = data
        return data

    def reset(self):
        self.reads = 0
        self.hits = 0

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Alloc:
    """Pages assembled in memory, then written as one file with a header page."""

    def __init__(self, page=PAGE):
        self.page = page
        self.pages = [bytearray(page)]

    def new(self):
        self.pages.append(bytearray(self.page))
        return len(self.pages) - 1

    def write(self, pid, data):
        if len(data) > self.page:
            raise ValueError("page overflow")
        self.pages[pid][:len(data)] = data
        self.pages[pid][len(data):] = bytes(self.page - len(data))

    def to_file(self, path, header):
        js = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if 12 + len(js) > self.page:
            raise ValueError("header too large")
        page0 = bytearray(self.page)
        page0[:8] = MAGIC
        struct.pack_into(">I", page0, 8, len(js))
        page0[12:12 + len(js)] = js
        self.pages[0] = page0
        with open(path, "wb") as f:
            for p in self.pages:
                f.write(bytes(p))


def read_header(pager):
    pg = pager.read(0)
    if bytes(pg[:8]) != MAGIC:
        raise ValueError("not a loopread file")
    n = struct.unpack_from(">I", pg, 8)[0]
    return json.loads(bytes(pg[12:12 + n]).decode("utf-8"))


def _read_chain(pager, first, npages, nbytes):
    parts = []
    pid = first
    for _ in range(int(npages)):
        pg = pager.read(pid)
        nxt = struct.unpack_from(">I", pg, 0)[0]
        parts.append(pg[4:])
        pid = nxt
    return bytes(b"".join(parts)[:int(nbytes)])


def tree_get(pager, root, key):
    """Value stored under key, or None.  Counts every page read on the pager."""
    pid = int(root)
    while True:
        pg = pager.read(pid)
        kind = pg[0]
        n = struct.unpack_from(">H", pg, 1)[0]
        off = HEADER
        if kind == 0:
            for _ in range(n):
                klen = struct.unpack_from(">H", pg, off)[0]
                off += 2
                k = bytes(pg[off:off + klen])
                off += klen
                flag = pg[off]
                off += 1
                if flag == 0:
                    vlen = struct.unpack_from(">H", pg, off)[0]
                    off += 2
                    if k == key:
                        return bytes(pg[off:off + vlen])
                    off += vlen
                else:
                    first, np_, nb = struct.unpack_from(">III", pg, off)
                    off += 12
                    if k == key:
                        return _read_chain(pager, first, np_, nb)
                if k > key:
                    return None
            return None
        elif kind == 1:
            chosen = None
            for _ in range(n):
                klen = struct.unpack_from(">H", pg, off)[0]
                off += 2
                k = bytes(pg[off:off + klen])
                off += klen
                child = struct.unpack_from(">I", pg, off)[0]
                off += 4
                chosen = child
                if key <= k:
                    break
            if chosen is None:
                raise ValueError("empty internal node")
            pid = chosen
        else:
            raise ValueError("bad page kind %d" % kind)


class _TreeBuilder:
    def __init__(self, alloc):
        self.a = alloc
        self.page = alloc.page
        self.cap = alloc.page - HEADER

    def _item(self, key, value):
        if len(value) > INLINE:
            return self._chain_item(key, value)
        return struct.pack(">H", len(key)) + key + b"\x00" + struct.pack(">H", len(value)) + value

    def _chain_item(self, key, value):
        chunk = self.page - 4
        n = max(1, (len(value) + chunk - 1) // chunk)
        pids = [self.a.new() for _ in range(n)]
        for i, pid in enumerate(pids):
            nxt = pids[i + 1] if i + 1 < n else 0
            seg = value[i * chunk:(i + 1) * chunk]
            self.a.write(pid, struct.pack(">I", nxt) + seg)
        return (struct.pack(">H", len(key)) + key + b"\x01"
                + struct.pack(">III", pids[0], n, len(value)))

    def build(self, items):
        """Build from a sorted list of (key, value); return the root page id."""
        items = list(items)
        if not items:
            return 0
        keys = [k for k, _ in items]
        ents = [self._item(k, v) for k, v in items]
        for e in ents:
            if len(e) > self.cap:
                raise ValueError("item larger than a page")
        leaves = []
        i = 0
        while i < len(ents):
            blob = b""
            j = i
            while j < len(ents) and len(blob) + len(ents[j]) <= self.cap:
                blob += ents[j]
                j += 1
            pg = bytearray(self.page)
            pg[0] = 0
            struct.pack_into(">H", pg, 1, j - i)
            struct.pack_into(">I", pg, 3, 0)
            pg[HEADER:HEADER + len(blob)] = blob
            pid = self.a.new()
            self.a.write(pid, pg)
            leaves.append((pid, keys[j - 1]))
            i = j
        level = leaves
        while len(level) > 1:
            nxt = []
            i = 0
            while i < len(level):
                blob = b""
                j = i
                while j < len(level):
                    e = (struct.pack(">H", len(level[j][1])) + level[j][1]
                         + struct.pack(">I", level[j][0]))
                    if blob and len(blob) + len(e) > self.cap:
                        break
                    if not blob and len(e) > self.cap:
                        raise ValueError("separator entry larger than a page")
                    blob += e
                    j += 1
                pg = bytearray(self.page)
                pg[0] = 1
                struct.pack_into(">H", pg, 1, j - i)
                pg[HEADER:HEADER + len(blob)] = blob
                pid = self.a.new()
                self.a.write(pid, pg)
                nxt.append((pid, level[j - 1][1]))
                i = j
            level = nxt
        return level[0][0]
