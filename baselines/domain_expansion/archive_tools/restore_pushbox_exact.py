"""Restore the exact PushBox HDF5 files from the lossless WD archive."""
import argparse,hashlib,json,tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from .hdf_byte_archive import restore_bytes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.archive/'PACK_MANIFEST.json').read_text())
    assert len(manifest['shards'])==470 and manifest['original_hdf5_bytes_verified']
    expected={row['archive']:row for row in manifest['shards']}
    for partition in manifest['partitions']:
        path=a.archive/partition['name']
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==partition['sha256']
        with TemporaryDirectory(dir=a.out.parent) as scratch, tarfile.open(path) as bundle:
            bundle.extractall(scratch,filter='data')
            rows=json.loads((Path(scratch)/'PART_MANIFEST.json').read_text())
            for row in rows:
                assert row==expected.pop(row['archive'])
                source=Path(scratch)/row['archive']
                with source.open('rb') as file:
                    assert hashlib.file_digest(file,'sha256').hexdigest()==row['archive_sha256']
                value,_=restore_bytes(source)
                assert hashlib.sha256(value).hexdigest()==row['original_sha256']
                target=a.out/row['path']
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():
                    with target.open('rb') as stream:
                        assert hashlib.file_digest(stream,'sha256').hexdigest()==row['original_sha256']
                else:
                    temp=target.with_suffix('.restoring')
                    temp.write_bytes(value)
                    temp.replace(target)
    assert not expected
if __name__=='__main__':main()
