"""Download public anonymized coding data with verified range requests."""
import concurrent.futures,urllib.request,time,hashlib,shutil
from pathlib import Path
path=Path('private/tokyo')
path.mkdir(exist_ok=True,parents=True)
dest=path/'all_concat_2026Jan15_forSharing.csv'
total=152244340
sha='4b23c2c06a70d51fab5013f8059f11f4a7271b784aa2475407140a4717b31a40'
def get(i):
    a=i*4*1024**2;b=min(total,a+4*1024**2)-1
    output=path/f'part{i:03d}'
    if output.is_file() and output.stat().st_size==b-a+1:return output
    for count in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request('https://osf.io/download/m9fv6/',headers={'Range':f'bytes={a}-{b}'}),timeout=90) as r:
                if r.status!=206 or r.headers.get('content-range','')!=f'bytes {a}-{b}/{total}':raise ValueError('Range unsupported')
                data=r.read()
                assert len(data)==b-a+1
                output.write_bytes(data)
                print(i,flush=True)
                return output
        except ValueError:raise
        except Exception as e:
            print(type(e).__name__,flush=True)
            time.sleep(3*(count+1))
    raise IOError('Incomplete range')
if not dest.exists():
    first=get(0)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        files=list(pool.map(get,range(1,1+(total-1)//(4*1024**2))))
    with dest.open('wb') as z:
        for f in [first]+files:
            with f.open('rb') as h:shutil.copyfileobj(h,z)
with dest.open('rb') as z:assert hashlib.file_digest(z,'sha256').hexdigest()==sha
print('verified',total)
