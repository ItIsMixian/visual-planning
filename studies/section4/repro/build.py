from pathlib import Path
from subprocess import run
root=Path(__file__).resolve().parents[1]
def tex(folder,src,job):
    run(["pdflatex","-interaction=nonstopmode","-halt-on-error","-jobname="+job,src+".tex"],cwd=root/folder,check=True)
for name in ["wrapper","review"]:
    if not (root/"paper"/(name+".tex")).exists():
        continue
    tex("paper",name,name)
    run(["bibtex",name],cwd=root/"paper",check=True)
    for _ in range(2):
        tex("paper",name,name)
    if name=="wrapper":
        (root/"paper/bill_preview.pdf").write_bytes((root/"paper/wrapper.pdf").read_bytes())
        tex("paper","body_only","bill_body")
    else:
        tex("paper","internal_body","internal_body")
tex("handoff","log_wrapper","Agent_Log")
