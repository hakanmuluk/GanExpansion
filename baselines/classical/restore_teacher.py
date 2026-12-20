"""Restore the exact archived teacher shards on Linux using the lossless codec."""
import argparse,hashlib,json,tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from baselines.domain_expansion.archive_tools.hdf_byte_archive import restore_bytes

def restore(job):
    folder,row,target=job
    data,_=restore_bytes(folder/row['archive_name'])
    assert hashlib.sha256(data).hexdigest()==row['original_sha256']
    dst=target/row['relative_path']
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==row['original_sha256']
    else:
        dst.write_bytes(data)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='Directory containing the prior exact scripted component')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    with TemporaryDirectory() as tmp,tarfile.open(a.archive) as tar:
        folder=Path(tmp);tar.extractall(folder,filter='data')
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['complete'] and len(manifest['shards'])==128
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(restore,[(folder,row,a.out) for row in manifest['shards']]))
        (a.out/'waypoint/dataset.json').write_bytes((folder/'dataset.json').read_bytes())
    print('Restored all 128 exact policy-teacher shards. Verify against the archived target receipt.')
if __name__=='__main__':main()
