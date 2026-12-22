from pathlib import Path
import subprocess
repo=Path('../source_memnet')
commit='21dce3c609067e32a89f71d6a99fb6d69ae7670c'
if not repo.exists():
    subprocess.run(['git','clone','https://github.com/federicoruggeri/Memnet_ToS.git',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'checkout','--detach',commit],check=True)
assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==commit
assert not subprocess.check_output(['git','-C',str(repo),'diff','HEAD','--','local_database','prebuilt_folds'])
print('Verified release',commit)
