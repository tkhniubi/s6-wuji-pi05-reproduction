#!/usr/bin/env python3
"""Download verified release components with restart support; no joined ZIP copy needed."""
import argparse,bisect,hashlib,io,json,os,shutil,stat,time,urllib.request,zipfile,zlib
from pathlib import Path

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()

class JoinedParts(io.RawIOBase):
 def __init__(self,paths):
  self.files=[p.open('rb') for p in paths];self.offsets=[0];self.pos=0
  for p in paths:self.offsets.append(self.offsets[-1]+p.stat().st_size)
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  new=offset if whence==0 else self.pos+offset if whence==1 else self.offsets[-1]+offset
  if new<0:raise ValueError('Negative seek')
  self.pos=new;return new
 def read(self,n=-1):
  n=max(0,self.offsets[-1]-self.pos) if n<0 else min(n,max(0,self.offsets[-1]-self.pos));chunks=[]
  while n:
   i=bisect.bisect_right(self.offsets,self.pos)-1;f=self.files[i];f.seek(self.pos-self.offsets[i]);size=min(n,self.offsets[i+1]-self.pos);block=f.read(size)
   if len(block)!=size:raise IOError('Short part read')
   chunks.append(block);self.pos+=size;n-=size
  return b''.join(chunks)
 def close(self):
  for f in self.files:f.close()
  super().close()

def download(row,cache,base):
 p=cache/row['name']
 if p.exists() and p.stat().st_size==row['bytes'] and digest(p)==row['sha256']:return p
 if p.exists() and p.stat().st_size>=row['bytes']:p.unlink()
 for attempt in range(5):
  start=p.stat().st_size if p.exists() else 0
  req=urllib.request.Request(base+'/'+row['name'],headers={'User-Agent':'s6-reproduction-downloader','Range':f'bytes={start}-'})
  try:
   with urllib.request.urlopen(req,timeout=60) as r:
    append=start>0 and r.status==206
    with p.open('ab' if append else 'wb') as f:shutil.copyfileobj(r,f,8<<20)
   if p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:
    p.unlink();raise ValueError('Size/SHA256 mismatch')
   print('Verified',p.name,flush=True);return p
  except Exception as exc:
   if attempt==4:raise
   print('Retry',p.name,type(exc).__name__,flush=True);time.sleep(2+attempt*2)

def extract(paths,out):
 with JoinedParts(paths) as joined,zipfile.ZipFile(joined) as z:
  for item in z.infolist():
   path=(out/item.filename).resolve()
   if not path.is_relative_to(out.resolve()) or stat.S_ISLNK(item.external_attr>>16):raise ValueError('Unsafe archive entry')
   if item.is_dir():path.mkdir(parents=True,exist_ok=True);continue
   path.parent.mkdir(parents=True,exist_ok=True)
   if path.exists():
    crc=0
    with path.open('rb') as f:
     for x in iter(lambda:f.read(8<<20),b''):crc=zlib.crc32(x,crc)
    if path.stat().st_size==item.file_size and crc==item.CRC:continue
    raise FileExistsError('Refusing to replace different existing file: '+str(path))
   temp=path.with_name(path.name+'.downloading')
   with z.open(item) as src,temp.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
   os.replace(temp,path)
   mode=(item.external_attr>>16)&0o777
   if mode:os.chmod(path,mode)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--component',action='append');p.add_argument('--keep-parts',action='store_true');a=p.parse_args()
 m=json.loads((Path(__file__).parent/'release_manifest.json').read_text());out=a.output.resolve();cache=out/'.downloads';cache.mkdir(parents=True,exist_ok=True)
 for c in m['components']:
  if a.component and c['component'] not in a.component:continue
  paths=[download(row,cache,m['download_base']) for row in c['parts']]
  h=hashlib.sha256()
  for path in paths:
   with path.open('rb') as f:
    for x in iter(lambda:f.read(8<<20),b''):h.update(x)
  if h.hexdigest()!=c['sha256']:raise ValueError('Joined archive SHA256 mismatch')
  extract(paths,out)
  if not a.keep_parts:
   for path in paths:path.unlink()
  print('Installed',c['component'],flush=True)
 print('Done. See S6_Reproduction/README.md for environment and inference commands.')
if __name__=='__main__':main()
