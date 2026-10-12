"""Package a completed Cube eval, with video validation and paired-case previews."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def package(root, run, reference=None):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from summarize_cube_eval import summarize, compare
    summarize(run)
    pairing = compare(reference,run) if reference else None
    scenes=json.loads((run/'scenes.json').read_text(encoding='utf-8'))
    initial=json.loads((run/'initial_goal_audit.json').read_text(encoding='utf-8'))
    chosen=[]
    if pairing:
        for key in ['gained','lost']:
            ids=pairing['groups']['all'][key]
            if ids:
                chosen.append(max(ids,key=lambda i:initial[i]['initial_goal_distance_m']))
    for success in [True,False]:
        ids=[s['scene'] for s in scenes if s['success']==success and not initial[s['scene']]['initially_within_4cm']]
        if ids:
            pick=max(ids,key=lambda i:initial[i]['initial_goal_distance_m'])
            if pick not in chosen: chosen.append(pick)
    audits=[]
    for scene in scenes:
        reader=imageio.get_reader(run/scene['video'])
        try:
            count=reader.count_frames()
            assert count==50
            audits.append(dict(scene=scene['scene'],frames=count,dimensions=list(reader.get_data(0).shape)))
        finally:
            reader.close()
    (run/'video_audit.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    preview_rows=[]
    old=json.loads((reference/'scenes.json').read_text(encoding='utf-8')) if reference else None
    for i in chosen:
        if reference:
            dest=run/'reference_videos'/f'rollout_{i}.mp4'
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(reference/old[i]['video'],dest)
            preview_rows.append((i,'before',old[i]['success'],dest))
        preview_rows.append((i,'after',scenes[i]['success'],run/scenes[i]['video']))
    canvas=Image.new('RGB',(1280,345*len(preview_rows)),'white'); draw=ImageDraw.Draw(canvas)
    for j,(i,label,success,path) in enumerate(preview_rows):
        reader=imageio.get_reader(path)
        try:
            for k,t in enumerate([0,15,30,49]):
                canvas.paste(Image.fromarray(reader.get_data(t)).resize((320,320)),(320*k,345*j+25))
                draw.text((320*k+4,345*j+5),f'scene {i} {label} success={success} frame={t}',fill='black')
        finally:
            reader.close()
    canvas.save(run/'paired_frames.jpg')
    (run/'representatives.json').write_text(json.dumps(chosen),encoding='utf-8')
    shutil.copyfile(root/'logs'/f'{run.name}.log',run/'run.log')
    for name in ['audit_cube_scenes.py','summarize_cube_eval.py','package_cube_eval.py']:
        shutil.copyfile(root/name,run/name)
    if reference:
        for name in ['input_provenance.json']:
            shutil.copyfile(reference/name,run/name)
        ref_dir=run/'reference_metadata'; ref_dir.mkdir(exist_ok=True)
        for name in ['result.json','summary.json','eval_config.json','scenes.json','action_audit.json','selection.json']:
            shutil.copyfile(reference/name,ref_dir/name)
    archive=root/f'{run.name}-evidence.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(run.parent))
    print(json.dumps({'archive':archive.name,'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'representatives':chosen}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path)
    args=parser.parse_args()
    package(args.root,args.run,args.reference_run)
