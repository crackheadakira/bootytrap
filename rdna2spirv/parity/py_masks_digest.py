"""The Python side of `rdna2spirv masks-digest`: lane_masks.analyse over the prelude's instruction list as one block
(per instruction: sorted masks, sorted 0/-1 registers, mask write), and the parked slots."""
import sys, os, json, hashlib, time, inspect
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import rdna2spirv as R
import lane_masks as L
src = inspect.getsource(R.translate)
cut = src.index('    if stage == "gs":')
body = src[:cut].replace('def translate(path):', 'def _prelude(path):', 1)
body += ('    return {"name": info["name"], "stage": stage, "insns": insns, "exec_static_true": g.exec_static_true,\n'
         '            "param_max": g.param_max if stage in ("vs", "ms") else -1, "round_mode": g.round_mode,\n'
         '            "wave64": g.wave64}\n')
exec(compile(body, 'prelude', 'exec'), R.__dict__)
TEXT = bool(os.environ.get('RDNA2SPIRV_DIGEST_TEXT'))
def one(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        p = R._prelude(path)
        blocks = [p["insns"]]
        masks, writes, either = L.analyse(blocks, [[]], include_either=True, wave64=p["wave64"])
        def key(k):
            if isinstance(k, int): return f"s{k}"
            if k == "vcc": return "vcc"
            if k[0] == "lane": return f"lane:{k[1]}:{k[2]}"
            return f"v:{k[1]}"
        per = []
        for ins in p["insns"]:
            m = sorted((key(r), v) for r, v in masks[id(ins)].items())
            e = sorted(key(r) for r in either[id(ins)])
            per.append([[list(x) for x in m], e, id(ins) in writes])
        d = {"name": p["name"], "per": per, "parked": [list(x) for x in L.parked(blocks, masks)]}
    except R.Unsupported as e:
        d = {"name": name, "error": str(e)}
    except Exception as e:
        d = {"name": name, "error": f"EXC {type(e).__name__}"}
    t = json.dumps(d, sort_keys=True)
    return name, t if TEXT else hashlib.sha256(t.encode()).hexdigest()
if __name__ == '__main__':
    d = sys.argv[1]
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.s'))
    out, t = [], time.time()
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(one, files, chunksize=8), 1):
            out.append(r)
            if i % 2000 == 0 or i == len(files):
                print(f'py-masks: {i}/{len(files)} files, {time.time()-t:.1f} s', file=sys.stderr, flush=True)
    out.sort()
    sys.stdout.write(''.join(f'{n}\t{h}\n' for n, h in out))
