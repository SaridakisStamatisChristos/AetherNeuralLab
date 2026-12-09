"""Recover F1's exact historical literary inputs, including license notices.

Default: copy from installed Debian ConTeXt and base-files packages.
--download: download and extract Debian packages without installing them.
Every input is SHA-256 pinned; mismatches fail closed. No archive required.
"""
import argparse, hashlib, pathlib, shutil, subprocess, tempfile
ROOT=pathlib.Path(__file__).resolve().parent
SOURCES={
 'dequincey.tex':('usr/share/texmf/tex/context/sample/third/dequincey.tex','cd585b7cc0d6081e332becb9155aadce48e1a3513e9fd6d0e7e50f61c133c515'),
 'herbert-en.tex':('usr/share/texmf/tex/context/sample/third/herbert-en.tex','0b6722470f88dd84285005bf30be96fb2eb664244e8870e204e40f0a6cfb7c5c'),
 'pope-en.tex':('usr/share/texmf/tex/context/sample/third/pope-en.tex','1c333d33b0acbae1c5b4fb2d3707969d95c10d12ca837050107189f16f92770a'),
 'shakespeare-en.tex':('usr/share/texmf/tex/context/sample/third/shakespeare-en.tex','67858279f0c5a780f9140269901d315a17ba1a65032701f1094d951544e687b2'),
 'shelley-en.tex':('usr/share/texmf/tex/context/sample/third/shelley-en.tex','44f2403ef76cfe61cb1a700c1a0425dd3ba1d7615321954f0e9940de06d02bf0'),
 'ConTeXt-copyright.txt':('usr/share/doc/context/copyright','76acdb79f748420da56800f3983583c7f46a7ee4e5f27df007d41ae19d76022d'),
 'GPL-2.txt':('usr/share/common-licenses/GPL-2','edaef632cbb643e4e7a221717a6c441a4c1a7c918e6e4d56debc3d8739b233f6'),
}
def acquire(root,output):
    # Verify everything before writing anything.
    verified={}
    for name,(rel,expected) in SOURCES.items():
        p=root/rel
        data=p.read_bytes()
        actual=hashlib.sha256(data).hexdigest()
        if actual!=expected:
            raise ValueError(f"{p}: expected {expected}, got {actual}; use exact historical package")
        verified[name]=data
    output.mkdir(parents=True,exist_ok=True)
    for name,data in verified.items():
        target=output/name
        if target.exists() and target.read_bytes()!=data:
            raise FileExistsError(f"Refusing to overwrite differing source: {target}")
    for name,data in verified.items():
        (output/name).write_bytes(data)
        print(name,hashlib.sha256(data).hexdigest())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=pathlib.Path,default=pathlib.Path('/'))
    p.add_argument('--output',type=pathlib.Path,default=ROOT/'corpus'/'source')
    p.add_argument('--download',action='store_true',help='Use configured Debian bookworm apt repositories; no sudo or installation')
    p.add_argument('--context-version',default='2021.03.05.20230120+dfsg-1+deb12u1')
    args=p.parse_args()
    if not args.download:
        acquire(args.root,args.output)
        return
    with tempfile.TemporaryDirectory() as work:
        work=pathlib.Path(work)
        subprocess.run(['apt-get','download','context='+args.context_version,'base-files'],cwd=work,check=True)
        extracted=work/'root';extracted.mkdir()
        for deb in sorted(work.glob('*.deb')):
            subprocess.run(['dpkg-deb','-x',str(deb),str(extracted)],check=True)
        acquire(extracted,args.output)
if __name__=='__main__':main()
