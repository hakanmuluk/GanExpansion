"""Reproduce a target-only input receipt using the existing verified constructors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .inputs import configuration, CONFIG_DIR


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('cube','tworoom'),required=True)
    p.add_argument('--task',required=True)
    for name in ('base','released-skill','target','prior-receipt','out'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('recipe','historical','protocol'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    cfg=configuration(a.domain,a.task)
    with TemporaryDirectory() as tmp:
        receipt=Path(tmp)/'receipt.json'
        if a.domain=='cube' and a.task=='waypoint':
            command=['waypoint_ablations.verify_inputs','--base',a.base,'--reference',a.released_skill,'--target',a.target,'--out',receipt]
        elif a.domain=='cube':
            assert a.recipe
            command=['baselines.domain_expansion.verify_remaining','target','--config',CONFIG_DIR/'cube_{}.json'.format(a.task),
                     '--base',a.base,'--released-skill',a.released_skill,'--target',a.target,'--target-recipe',a.recipe,'--out',receipt]
        else:
            assert a.historical and a.recipe and a.protocol
            command=['baselines.domain_expansion.verify_tworoom','target','--config',CONFIG_DIR/'tworoom_{}.json'.format(a.task),
                     '--base',a.base,'--released-skill',a.released_skill,'--data',a.target,'--historical',a.historical,
                     '--recipe',a.recipe,'--protocol',a.protocol,'--out',receipt]
        subprocess.run([sys.executable,'-m',*map(str,command)],check=True)
        current=json.loads(receipt.read_text())
    previous=json.loads(a.prior_receipt.read_text())
    target,prior=current['target'],previous['target']
    assert target['ordered_training_episodes']==prior['ordered_training_episodes']
    assert target['demonstrations']==prior['demonstrations']==cfg['target_demonstrations']
    actual={row['path']:row['sha256'] for row in target['shards']}
    original={row['path']:row['sha256'] for row in prior['shards']}
    assert actual.keys()==original.keys()
    differences=[name for name in actual if actual[name]!=original[name]]
    current['prior_domain_expansion_shard_match']=dict(matched=len(actual)-len(differences),total=len(actual),
        exact=not differences,different_shards=differences)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(current,indent=2)+'\n')
    print(len(actual)-len(differences),'/',len(actual),'byte-identical prior target shards')


if __name__=='__main__':
    main()
