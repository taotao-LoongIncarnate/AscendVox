"""Read-only, deliberately narrow ELF64 LE profile for dav-2201 Ascend C shared objects."""
import hashlib
import struct


class Invalid(ValueError):
    pass


class Unproven(ValueError):
    pass


def require(ok, detail):
    if not ok:
        raise Invalid(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(data, pos, n):
    require(0 <= pos <= len(data) and 0 <= n <= len(data)-pos, "truncated ELF range")
    return data[pos:pos+n]


def name_at(table, pos):
    end = table.find(b"\0", pos)
    require(0 <= pos <= end <= pos+4096, "invalid string table reference")
    return table[pos:end].decode("ascii")


class Elf:
    """Never map executable memory or invoke nm, readelf, ldd or a dynamic loader."""

    def __init__(self, data, kind, machine):
        self.data = data
        h = struct.unpack("<16sHHIQQQIHHHHHH", bounded(data, 0, 64))
        require(h[0][:7] == b"\x7fELF\x02\x01\x01", "expected ELF64 little endian")
        require(h[1:4] == (kind, machine, 1) and h[8] == 64, "ELF type, target or version mismatch")
        require(h[11] == 64 and 0 < h[13] < h[12] <= 8192, "unsupported ELF section table")
        self.secs = list(struct.iter_unpack("<IIQQQQIIQQ", bounded(data, h[6], 64*h[12])))
        require(self.secs[h[13]][1] == 3, "section name table missing")
        strings = self.raw(h[13])
        self.names = [name_at(strings, s[0]) for s in self.secs]
        # Repeated .group sections in compiler output are legitimate.
        for i, sec in enumerate(self.secs):
            if sec[1] not in (0, 8):
                require(sec[4]+sec[5] <= len(data), "truncated section "+self.names[i])
        if kind in (2, 3):
            require(h[9] == 56 and 0 < h[10] < 1024, "missing load program headers")
            ph = list(struct.iter_unpack("<IIQQQQQQ", bounded(data, h[5], 56*h[10])))
            for section in ([".text", "__aicore_rel_binary", ".aicore_binary"] if kind == 3 else [".text"]):
                sec = self.secs[self.index(section)]
                mask = 5 if section == ".text" else 4
                require(any(s[0] == 1 and s[1] & mask == mask and s[2] <= sec[4] and
                            sec[4]+sec[5] <= s[2]+s[5] <= len(data) and s[5] <= s[6] and
                            sec[4]-s[2] == sec[3]-s[3] for s in ph), "bad load segment "+section)

    def index(self, name):
        count = self.names.count(name)
        if not count:
            raise Unproven("missing ELF section "+name)
        require(count == 1, "duplicate ELF section "+name)
        return self.names.index(name)

    def raw(self, i):
        sec = self.secs[i]
        require(sec[1] != 8, "expected file-backed section")
        return bounded(self.data, sec[4], sec[5])

    def section(self, name, kind=1):
        i = self.index(name)
        require(self.secs[i][1] == kind, "unexpected section type "+name)
        return self.raw(i)

    def functions(self, host=False):
        i = self.index(".dynsym" if host else ".symtab")
        sec = self.secs[i]
        require(sec[1] == (11 if host else 2) and sec[9] == 24 and sec[5] % 24 == 0,
                "bad symbol table")
        require(0 < sec[6] < len(self.secs) and self.secs[sec[6]][1] == 3, "bad symbol strings")
        strings = self.raw(sec[6])
        idx = self.index(".text")
        text = self.secs[idx]
        require(text[1] == 1 and text[2] & 6 == 6 and text[5] > 0, "non-executable .text")
        result = {}
        for pos, info, other, section, addr, size in struct.iter_unpack("<IBBHQQ", self.raw(i)):
            if info & 15 != 2 or info >> 4 == 0 or section == 0:
                continue
            if host and (info != 0x12 or other & 3 != 0 or section != idx):
                continue
            name = name_at(strings, pos)
            require(bool(name) and name not in result, "duplicate or empty function "+name)
            require(info == 0x12 and section == idx, "unsupported global device function "+name)
            off = addr-text[3]
            require(0 <= off and 0 < size <= text[5]-off, "empty or invalid function "+name)
            result[name] = (off, size)
        if not host:
            end = 0
            for offset, size in sorted(result.values()):
                require(offset >= end, "overlapping device entry ranges")
                end = offset+size
        return result


def device(raw, kind):
    elf = Elf(raw, kind, 0x1029)
    functions = elf.functions()
    prefix = ".ascend.meta."
    names = [n[len(prefix):] for n in elf.names if n.startswith(prefix)]
    require(bool(functions) and sorted(names) == sorted(functions), "entry/metadata set mismatch")
    meta = {n: elf.section(prefix+n, 7).hex() for n in functions}
    require(all(meta.values()), "empty entry metadata")
    args = elf.section("__CCE_KernelArgSize")
    require(len(args) == 4*len(functions) and all(v[0] for v in struct.iter_unpack("<I", args)),
            "missing/invalid device argument sizes")
    return dict(functions=functions, metadata=meta, args=args.hex(), global_meta=elf.section(".ascend.meta").hex())


def inspect(so):
    host = Elf(so, 3, 183)
    exports = host.functions(host=True)
    rel = host.section("__aicore_rel_binary")
    exe = host.section(".aicore_binary")
    r, x = device(rel, 1), device(exe, 2)
    # This profile supports identical layouts, not equal instruction bytes after relocation.
    require(r == x, "relocatable and executable device evidence differ")
    global_meta = host.section(".ascend.meta")
    require(global_meta and x["global_meta"] == (global_meta*2).hex(),
            "host/device global metadata mismatch")
    return dict(exports=sorted(exports), host_meta=global_meta.hex(), rel_sha256=sha(rel),
                exe_sha256=sha(exe), **x)
