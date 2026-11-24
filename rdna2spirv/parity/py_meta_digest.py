"""The Python side of `rdna2spirv meta-digest`: translate() up to its shader_meta.collect call (straight or
branching path), returning what collect returns; SHA-256 of json.dumps(sort_keys=True) or the refusal."""
import sys, os, json, hashlib, time, inspect
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import rdna2spirv as R
src = inspect.getsource(R.translate).replace('def translate(path):', 'def _meta(path):', 1)
assert src.count('g.build_meta = _shader_meta.collect(') == 2
src = src.replace('g.build_meta = _shader_meta.collect(', 'return _shader_meta.collect(')
exec(compile(src, 'meta', 'exec'), R.__dict__)
TEXT = bool(os.environ.get('RDNA2SPIRV_DIGEST_TEXT'))
def one(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        d = R._meta(path)
    except R.Unsupported as e:
        d = {"error": str(e)}
    except Exception as e:
        d = {"error": f"EXC {type(e).__name__}"}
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
                print(f'py-meta: {i}/{len(files)} files, {time.time()-t:.1f} s', file=sys.stderr, flush=True)
    out.sort()
    sys.stdout.write(''.join(f'{n}\t{h}\n' for n, h in out))
