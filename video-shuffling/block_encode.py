"""Re-encode actual RGB shuffles with the two copies of each frame kept together."""
from pathlib import Path
import hashlib, time
import numpy as np
import torch
from torchvision.models.video import swin3d_t, Swin3D_T_Weights
from ipn import schedule, metadata, read_video, walk, CACHE
from selection import subset, DENSE
from encode import seq, checksum
from bridge import manifest

DST = Path('private/blocks')


def clips():
    root = Path('data')
    d = subset(metadata(root), DENSE)
    d = d[d.split == 'test']
    assert len(d) == 112 and d.person.nunique() == 7
    jobs = []
    def use(key, data):
        if key in set(d.key):
            rows = d.loc[d.key == key]
            data_digest = hashlib.sha256(data).hexdigest()
            for index, frames in read_video(data, rows).items():
                with np.load(CACHE / f'{index:04d}.npz') as c:
                    assert data_digest == c['source']
                    jobs.append((index,frames,c['frames'].item(),c['swin2'][0]))
    # Process one archive at a time to avoid buffering full recordings.
    for i, count in enumerate(DENSE):
        if not count:
            continue
        take = tuple(count if j == i else 0 for j in range(5))
        walk(root, use, take)
        yield from jobs
        jobs.clear()
    m, ids = manifest()
    j = 0
    for task in ('weizmann','d1','d2','d3','d4'):
        for row, frames in seq(task,None):
            index = ids[j]
            assert m[j,0] == row[0]
            j += 1
            if task == 'weizmann' or row[1] == 'test':
                with np.load(Path('private/bridge')/f'{index}.npz') as c:
                    assert c['frames'].item() == m[j-1,6]
                    yield index, frames, c['frames'].item(), c['swin2'][0]
    assert j == 692


@torch.inference_mode()
def run():
    path = Path('weights/swin3d_t-7615ae03.pth')
    assert checksum(path) == '7615ae035996b65eb38dad437ae533d2dfcd36f9f89d28c0f0fa7bfb8e6b3130'
    sw = swin3d_t(weights=None)
    sw.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    sw.eval()
    sw.head = torch.nn.Identity()
    pre = Swin3D_T_Weights.KINETICS400_V1.transforms()
    def embed(z):
        return sw.norm(sw.features(sw.pos_drop(sw.patch_embed(z)))).mean(dim=(2,3)).mean(1)[0].numpy()
    DST.mkdir(parents=True,exist_ok=True)
    t = time.time()
    seen = set()
    for j,(index,frames,digest,expected) in enumerate(clips(),1):
        assert index not in seen and hashlib.sha256(frames.tobytes()).hexdigest() == digest
        seen.add(index)
        order = np.repeat(schedule(index,1)[1:],2,axis=1)
        assert np.array_equal(order[:,::2],order[:,1::2])
        f = DST / f'{index}.npz'
        if f.exists():
            with np.load(f) as z:
                assert z['digest'] == digest and np.array_equal(z['order'],order)
            continue
        inp = pre(torch.from_numpy(frames.copy()).permute(0,3,1,2)).transpose(0,1)
        def apply(p):
            return embed(inp[p].transpose(0,1)[None].contiguous())
        if j in [1,113,206]:
            np.testing.assert_allclose(apply(np.repeat(np.arange(16),2)),expected,atol=3e-5,rtol=2e-4)
        values = np.stack([apply(p) for p in order])
        assert values.shape == (4,768) and np.isfinite(values).all()
        tmp = f.with_suffix('.tmp.npz')
        np.savez(tmp,digest=digest,order=order,values=values)
        tmp.replace(f)
        if j%10 == 0 or j in [1,113,206]:
            print('decoded',j,'elapsed',round(time.time()-t,1),flush=True)
    assert len(seen) == 421
    print('Verified and encoded',len(seen),'clips',round(time.time()-t,1))


if __name__ == '__main__':
    run()
