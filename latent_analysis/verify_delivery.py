"""Verify study counts, paired reference checks, raw SHA manifest, and deliverables."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image
from .plan import sha


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();summary=json.loads((a.report/'summary.json').read_text())
    episodes=read_csv(a.report/'episodes.csv');scenes=read_csv(a.report/'scenes.csv')
    interps=read_csv(a.report/'interpolation_episodes.csv');probes=read_csv(a.report/'fixed_context_probes.csv');repeats=read_csv(a.report/'repeat_controls.csv')
    assert len(episodes)==6256 and len(scenes)==192 and len(interps)==132 and len(repeats)==112
    assert sum(r['domain']=='cube' for r in episodes)==4176
    assert sum(r['domain']=='tworoom' for r in episodes)==2080
    assert sum(r['domain']=='cube' for r in interps)==44
    assert sum(r['domain']=='tworoom' for r in interps)==88
    assert all(r['matched_outcomes']==256 for r in summary['cube']['historical_reproduction'])
    for t in ('waypoint','keepout'):
        r=summary['tworoom'][t]['native_reference'];assert r['successes']==r['historical_successes']
    assert all(r['same_success']=='True' for r in repeats)
    raw=[]
    for line in (a.archive/'inputs/raw_remote_SHA256SUMS').read_text().splitlines():
        digest,relative=line.split(maxsplit=1)
        file=a.archive/relative;assert sha(file)==digest,relative
        raw.append(relative)
    assert len(raw)==782 and len(set(raw))==782
    figures=[]
    for pdf in sorted((a.report/'figures').glob('figure*.pdf')):
        png=pdf.with_suffix('.png');assert pdf.read_bytes().startswith(b'%PDF')
        with Image.open(png) as im:
            assert min(im.info['dpi'])>=300 and min(im.size)>=1000
            figures.append(dict(pdf=pdf.name,png=png.name,dimensions=im.size,dpi=im.info['dpi']))
    assert len(figures)==6 and (a.report/'figures/ALL_FIGURES.pdf').stat().st_size>0
    for file in ('REPORT.md','PAPER_SUBSECTION.md','summary.json','cube_interventions.csv','interpolation_summary.csv'):
        assert (a.report/file).stat().st_size>0
    manifests={k:sha(a.archive/k) for k in ('plan.json','interpolation_cube_plan.json','interpolation_tworoom_plan.json')}
    result=dict(verified=True,initial_rollouts=len(episodes),interpolation_rollouts=len(interps),native_reference_rollouts=512,
                unique_scene_diversity_groups=len(scenes),identical_latent_repeats=len(repeats),fixed_observation_probes=len(probes),
                verified_remote_raw_files=len(raw),figures=figures,plan_sha256=manifests,reference_outcomes_match=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
