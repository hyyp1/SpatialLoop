"""Random-access training rows and ZIP images, including raw split ZIP streams."""
import bisect
import io
import json
import sqlite3
import struct
import zipfile
from zlib import crc32
from pathlib import Path

from torch.utils.data import Dataset


ARCHIVES = {
    'guiact': ['GUIAct_images.zip'], 'guienv': ['GUIEnv_images.zip'],
    'wave_ui': ['Wave-UI_images.zip'], 'androidcontrol': ['AndroidControl_images.zip'],
    'amex': ['amex_images_part_aa', 'amex_images_part_ab', 'amex_images_part_ac'],
    'uground': [f'Uground_images_split.z{i:02d}' for i in range(1, 6)] + ['Uground_images_split.zip'],
}


class JoinedFile(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.handles = [Path(path).open('rb') for path in paths]
        self.starts = [0]
        for path in paths:
            self.starts.append(self.starts[-1] + Path(path).stat().st_size)
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else (self.position if whence == 1 else self.starts[-1]) + offset
        assert position >= 0
        self.position = position
        return position

    def read(self, size=-1):
        remaining = self.starts[-1] - self.position if size < 0 else min(size, self.starts[-1] - self.position)
        result = []
        while remaining > 0:
            part = bisect.bisect_right(self.starts, self.position) - 1
            amount = min(remaining, self.starts[part + 1] - self.position)
            handle = self.handles[part]
            handle.seek(self.position - self.starts[part])
            data = handle.read(amount)
            assert len(data) == amount
            result.append(data)
            self.position += amount
            remaining -= amount
        return b''.join(result)

    def close(self):
        for handle in self.handles:
            handle.close()
        super().close()


class SplitZipFile(zipfile.ZipFile):
    """Read ZIP64 split-volume offsets as absolute offsets in JoinedFile."""
    def _RealGetContents(self):
        stream = self.fp
        stream.seek(max(0, stream.starts[-1] - 65557))
        tail = stream.read()
        position = tail.rfind(zipfile.stringEndArchive)
        assert position >= 0
        end = struct.unpack(zipfile.structEndArchive, tail[position:position + zipfile.sizeEndCentDir])
        self._comment = tail[position + zipfile.sizeEndCentDir:position + zipfile.sizeEndCentDir + end[7]]
        locator = struct.unpack(zipfile.structEndArchive64Locator, tail[position - 20:position])
        assert locator[0] == zipfile.stringEndArchive64Locator
        _, disk, offset, disks = locator
        assert disks == len(stream.handles)
        stream.seek(stream.starts[disk] + offset)
        record = struct.unpack(zipfile.structEndArchive64, stream.read(zipfile.sizeEndCentDir64))
        assert record[0] == zipfile.stringEndArchive64
        _, _, _, _, _, directory_disk, _, total_entries, directory_size, directory_offset = record
        self.start_dir = stream.starts[directory_disk] + directory_offset
        stream.seek(self.start_dir)
        directory = io.BytesIO(stream.read(directory_size))
        for _ in range(total_entries):
            fields = struct.unpack(zipfile.structCentralDir, directory.read(zipfile.sizeCentralDir))
            assert fields[0] == zipfile.stringCentralDir
            raw_name = directory.read(fields[12])
            info = zipfile.ZipInfo(raw_name.decode('utf-8' if fields[5] & 0x800 else 'cp437'))
            info.extra = directory.read(fields[13])
            info.comment = directory.read(fields[14])
            info.header_offset = fields[18]
            (info.create_version, info.create_system, info.extract_version, info.reserved,
             info.flag_bits, info.compress_type, time, date, info.CRC,
             info.compress_size, info.file_size) = fields[1:12]
            info.volume, info.internal_attr, info.external_attr = fields[15:18]
            info._raw_time = time
            info.date_time = ((date >> 9) + 1980, (date >> 5) & 15, date & 31,
                              time >> 11, (time >> 5) & 63, (time & 31) * 2)
            info._decodeExtra(crc32(raw_name))
            info.header_offset += stream.starts[info.volume]
            self.filelist.append(info)
            self.NameToInfo[info.filename] = info
        end_offset = self.start_dir
        for info in sorted(self.filelist, key=lambda value: value.header_offset, reverse=True):
            info._end_offset = end_offset
            end_offset = info.header_offset


class SliceFile(io.RawIOBase):
    def __init__(self, stream, offset, size):
        super().__init__()
        self.stream, self.offset, self.size, self.position = stream, offset, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else (self.position if whence == 1 else self.size) + offset
        assert position >= 0
        self.position = position
        return position

    def read(self, size=-1):
        amount = self.size - self.position if size < 0 else min(size, self.size - self.position)
        if amount <= 0:
            return b''
        self.stream.seek(self.offset + self.position)
        result = self.stream.read(amount)
        self.position += len(result)
        return result

    def close(self):
        self.stream.close()
        super().close()


class ImageZipFile(zipfile.ZipFile):
    def __init__(self, stream):
        self.owned_stream = stream
        super().__init__(stream)

    def close(self):
        super().close()
        self.owned_stream.close()


def open_archive(root, domain):
    stream = JoinedFile([Path(root) / name for name in ARCHIVES[domain]])
    if domain == 'uground':
        outer = SplitZipFile(stream)
        assert len(outer.infolist()) == 1
        info = outer.infolist()[0]
        assert info.filename == 'Uground_images.zip' and info.compress_type == zipfile.ZIP_STORED
        stream.seek(info.header_offset)
        header = struct.unpack(zipfile.structFileHeader, stream.read(zipfile.sizeFileHeader))
        assert header[0] == zipfile.stringFileHeader
        offset = info.header_offset + zipfile.sizeFileHeader + header[10] + header[11]
        archive = ImageZipFile(SliceFile(stream, offset, info.file_size))
        outer.close()
    else:
        archive = ImageZipFile(stream)
    return archive


class ArchiveGroundingDataset(Dataset):
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.metadata = json.loads((self.path.parent / 'metadata.json').read_text())
        self.metadata['source_root'] = self.metadata['source_root'].replace('/workspace/', '/home/huoyupeng/n04/huoyupeng/GUI_grounding/', 1)
        assert (self.path.parent / 'COMPLETE').is_file()
        self.length = self.metadata['counts'][self.path.stem]
        self.connection = None
        self.archives = {}

    def __len__(self):
        return self.length

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        for archive in self.archives.values():
            archive.close()
        self.archives.clear()

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect(f'file:{self.path}?mode=ro', uri=True)
        row = self.connection.execute('SELECT domain, member, instruction, bbox FROM samples WHERE id=?', (index + 1,)).fetchone()
        assert row is not None
        domain, member, instruction, box = row
        if domain not in self.archives:
            self.archives[domain] = open_archive(self.metadata['source_root'], domain)
        return dict(image_bytes=self.archives[domain].read(member), instruction=instruction,
                    bbox=json.loads(box), bbox_normalized=True, domain=domain)
