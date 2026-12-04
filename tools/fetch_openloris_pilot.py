"""Fetch only the RGB members listed in the OpenLORIS pilot manifest."""
import argparse
import csv
import io
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


BASE = "http://vps.continualai.org/data/openloris/"
CHUNK = 4 * 1024 * 1024


class RemoteArchive(io.RawIOBase):
    """Seekable HTTP view used to read the ZIP64 directory and selected blocks."""

    def __init__(self, split):
        self.url = BASE + split + ".zip"
        with urlopen(Request(self.url, method="HEAD"), timeout=45) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
        self.pos = 0
        self.tail = self.block(self.size - 65536, 65536)

    def block(self, start, size):
        end = start + size - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                             "If-Match": self.etag})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=120) as response:
                    if (response.status != 206 or response.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{self.size}"):
                        raise ValueError("Archive server returned an unexpected byte range")
                    data = response.read(size + 1)
                    if len(data) != size:
                        raise IOError("Incomplete range")
                    return data
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, size=-1):
        start = self.pos
        size = self.size - start if size < 0 else min(size, self.size - start)
        self.pos += size
        if start >= self.size - len(self.tail):
            return self.tail[start - (self.size - len(self.tail)):self.pos - (self.size - len(self.tail))]
        offsets = range(start, start + size, CHUNK)
        with ThreadPoolExecutor(max_workers=6) as pool:
            return b"".join(pool.map(lambda p: self.block(p, min(CHUNK, start + size - p)), offsets))


def batches(infos):
    group = []
    end = 0
    for info in sorted(infos, key=lambda i: i.header_offset):
        # ZipFile computes the next local header offset from the complete directory.
        if group and (info.header_offset - end > 32768 or
                      info._end_offset - group[0].header_offset > CHUNK):
            yield group
            group = []
        group.append(info)
        end = info._end_offset
    if group:
        yield group


def download_group(archive, group, root):
    start = group[0].header_offset
    data = archive.block(start, group[-1]._end_offset - start)
    for info in group:
        p = info.header_offset - start
        if data[p:p+4] != b"PK\x03\x04":
            raise ValueError(f"Invalid header for {info.filename}")
        n, extra = struct.unpack_from("<HH", data, p + 26)
        if data[p+30:p+30+n].decode("ascii") != info.filename:
            raise ValueError(f"Local and central filenames differ: {info.filename}")
        body = p + 30 + n + extra
        raw = data[body:body + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(raw, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unsupported ZIP compression")
        if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            raise ValueError(f"Checksum mismatch: {info.filename}")
        out = root / info.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(out.suffix + ".partial")
        part.write_bytes(raw)
        part.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        paths = [r["relative_path"] for r in csv.DictReader(file)]
    pattern = r"(train|test)/illumination/segment[1-9]/(bowl|bottle)_\d+/[\w.-]+\.(jpg|png)"
    if not paths or len(set(paths)) != len(paths) or not all(re.fullmatch(pattern, p) for p in paths):
        raise ValueError("Invalid pilot paths")
    for split in ("train", "test"):
        archive = RemoteArchive(split)
        print(split, "opening central directory", archive.etag, flush=True)
        with zipfile.ZipFile(archive) as z:
            infos = [z.getinfo(p) for p in paths if p.startswith(split + "/")]
        needed = []
        for info in infos:
            out = args.root / info.filename
            if not (out.is_file() and out.stat().st_size == info.file_size
                    and zlib.crc32(out.read_bytes()) == info.CRC):
                needed.append(info)
        groups = list(batches(needed))
        print(split, len(infos), "members;", len(groups), "ranges to fetch", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for number, _ in enumerate(pool.map(lambda g: download_group(archive, g, args.root), groups), 1):
                if number % 25 == 0 or number == len(groups):
                    print(split, number, "/", len(groups), flush=True)


if __name__ == "__main__":
    main()
