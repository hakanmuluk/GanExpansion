"""Reversible storage of ORIGINAL HDF bytes, preserving every dataset/file hash.

Packing needs h5py/numpy/zstandard. Restoration needs numpy and either the
zstandard Python package or the zstd CLI. Source HDF files are never modified.
This is storage code only and never runs in a policy or training data loader.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,zipfile,zlib
import numpy as np

FORMAT='visual_cube_original_hdf_bytes_v1'


def digest(blob):return hashlib.sha256(blob).hexdigest()


def decompress(blob,expected):
    try:
        import zstandard
    except ImportError:
        command=shutil.which('zstd')
        if not command:raise RuntimeError('Install zstandard or provide the zstd CLI to restore this archive')
        raw=subprocess.run([command,'-q','-d','--stdout'],input=blob,capture_output=True,check=True,timeout=600).stdout
    else:raw=zstandard.ZstdDecompressor().decompress(blob,max_output_size=max(expected,1))
    assert len(raw)==expected,('Decoded size mismatch',len(raw),expected)
    return raw


def restore_bytes(path):
    with zipfile.ZipFile(path)as archive:
        assert sorted(archive.namelist())==['images.zst','manifest.json','template.zst']
        manifest=json.loads(archive.read('manifest.json'));assert manifest['format']==FORMAT
        assert 0<manifest['original_bytes']<2_000_000_000 and 0<=manifest['image_payload_bytes']<2_000_000_000
        payload=decompress(archive.read('images.zst'),manifest['image_payload_bytes'])
        restored=bytearray(decompress(archive.read('template.zst'),manifest['original_bytes']))
    arrays={};ranges=[]
    for spec in manifest['datasets']:
        start=spec['payload_offset'];end=start+spec['bytes'];assert 0<=start<=end<=len(payload)
        assert spec['bytes']==int(np.prod(spec['shape'],dtype=np.int64))
        array=np.frombuffer(payload[start:end],np.uint8).reshape(spec['shape'])
        if spec['mode']=='own_xor_base':
            reference=arrays[spec['reference']];assert reference.shape==array.shape;array=np.bitwise_xor(array,reference)
        else:assert spec['mode']=='raw'
        assert spec['name']not in arrays;arrays[spec['name']]=array
        assert 0<=spec['level']<=9
        for chunk in spec['chunks']:
            start=chunk['offset'];end=start+chunk['size'];frame=chunk['frame']
            assert 0<=start<end<=len(restored)and 0<=frame<len(array)
            encoded=zlib.compress(array[frame:frame+1].tobytes(),spec['level'])
            assert len(encoded)==chunk['size'],'zlib runtime does not reproduce the original chunk length'
            assert digest(encoded)==chunk['sha256'],'zlib runtime does not reproduce the original chunk bytes'
            restored[start:end]=encoded;ranges.append((start,end))
    ranges.sort();assert all(a[1]<=b[0]for a,b in zip(ranges,ranges[1:]))
    assert digest(restored)==manifest['original_sha256'],'Restoration is not identical to the original HDF file'
    return restored,manifest


def pack(source,destination):
    import h5py,zstandard
    source=Path(source);destination=Path(destination);assert source!=destination and not destination.exists()
    original=source.read_bytes();template=bytearray(original);arrays={};specs=[];payload=[];offset=0
    with h5py.File(source)as f:
        names=[];f.visititems(lambda name,item:names.append(name)if isinstance(item,h5py.Dataset)and name.split('/')[-1]in['images','own_images']else None)
        names.sort(key=lambda name:(name.split('/')[-1]=='own_images',name))
        for name in names:
            d=f[name]
            # Unsupported HDF filters stay untouched in the compressed template.
            if d.compression!='gzip'or d.shuffle or d.fletcher32 or d.scaleoffset is not None or d.dtype!=np.uint8 or d.chunks!=(1,*d.shape[1:])or d.id.get_num_chunks()!=len(d):continue
            array=d[:];chunks=[]
            for i in range(d.id.get_num_chunks()):
                info=d.id.get_chunk_info(i);frame=info.chunk_offset[0];encoded=zlib.compress(array[frame:frame+1].tobytes(),d.compression_opts)
                if info.filter_mask!=0 or encoded!=original[info.byte_offset:info.byte_offset+info.size]:break
                chunks.append(dict(frame=frame,offset=info.byte_offset,size=info.size,sha256=digest(encoded)))
            else:
                for chunk in chunks:template[chunk['offset']:chunk['offset']+chunk['size']]=bytes(chunk['size'])
                prefix=name.rsplit('/',1)[0]+'/'if'/'in name else'';reference=prefix+'images'
                mode='own_xor_base'if name.split('/')[-1]=='own_images'and reference in arrays else'raw'
                encoded=np.bitwise_xor(array,arrays[reference])if mode=='own_xor_base'else array
                payload.append(encoded.tobytes());specs.append(dict(name=name,shape=list(array.shape),payload_offset=offset,bytes=array.nbytes,mode=mode,reference=reference if mode!='raw'else None,level=d.compression_opts,chunks=chunks));offset+=array.nbytes;arrays[name]=array
    manifest=dict(format=FORMAT,source_name=source.name,original_bytes=len(original),original_sha256=digest(original),image_payload_bytes=offset,datasets=specs,encoder_zlib_runtime=zlib.ZLIB_RUNTIME_VERSION,encoder_zstandard_version=zstandard.__version__)
    compressor=zstandard.ZstdCompressor(compression_params=zstandard.ZstdCompressionParameters.from_level(9,window_log=27))
    destination.parent.mkdir(parents=True,exist_ok=True);temp=destination.with_name(destination.name+'.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED)as archive:
        archive.writestr('manifest.json',json.dumps(manifest,separators=(',',':')))
        archive.writestr('template.zst',compressor.compress(bytes(template)))
        archive.writestr('images.zst',compressor.compress(b''.join(payload)))
    # Prove the complete HDF container, not just the logical image arrays.
    restored,_=restore_bytes(temp);assert restored==original
    temp.replace(destination)
    return dict(source=str(source),archive=str(destination),original_bytes=len(original),archive_bytes=destination.stat().st_size,original_sha256=manifest['original_sha256'],archive_sha256=digest(destination.read_bytes()),original_HDF_bytes_restored_exact=True,image_datasets_encoded=len(specs),ratio=len(original)/destination.stat().st_size)


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['pack','restore','verify']);p.add_argument('source');p.add_argument('--out');a=p.parse_args()
    if a.operation=='pack':
        assert a.out;print(json.dumps(pack(a.source,a.out)),flush=True);return
    restored,manifest=restore_bytes(a.source)
    if a.operation=='restore':
        assert a.out;out=Path(a.out);assert not out.exists();out.parent.mkdir(parents=True,exist_ok=True);temp=out.with_name(out.name+'.partial');temp.write_bytes(restored);temp.replace(out)
    print(json.dumps(dict(passed=True,original_HDF_bytes_restored_exact=True,original_sha256=manifest['original_sha256'],original_bytes=len(restored),restoring_zlib_runtime=zlib.ZLIB_RUNTIME_VERSION)),flush=True)


if __name__=='__main__':main()
