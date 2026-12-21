import json,subprocess,hashlib

def go():
 name='go1.26.10.linux-amd64.tar.gz'
 data=json.loads(subprocess.check_output(['curl','-fsSL','https://go.dev/dl/?mode=json&include=all']))
 sha=next(f['sha256'] for v in data for f in v['files'] if f['filename']==name)
 subprocess.run(['curl','-fsSL','--retry','2','https://go.dev/dl/'+name,'-o',name],check=True)
 assert hashlib.sha256(open(name,'rb').read()).hexdigest()==sha
 subprocess.run(['tar','xzf',name],check=True)
 subprocess.run(['go','mod','download'],check=True)
if __name__=='__main__':
 go()
