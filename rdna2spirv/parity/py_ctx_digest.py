"""The Python side of `rdna2spirv ctx-digest` (phase 2): translate() up to the end of the stage set-up, then
fit_shared_memory and assemble with an empty body; the SHA-256 of the module text or the refusal.
RDNA2SPIRV_MODULE_DIR=<dir> also writes each module there as <name>.spvasm."""
import sys, os, hashlib, time, inspect
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import rdna2spirv as R
src = inspect.getsource(R.translate)
cut = src.index('    if any(base_op(i["op"]) in BRANCHES and not i.get("enc") for i in insns):')
body = src[:cut].replace('def translate(path):', 'def _setup(path):', 1) + '    return g\n'
exec(compile(body, 'setup', 'exec'), R.__dict__)
OUT = os.environ.get('RDNA2SPIRV_MODULE_DIR')
def one(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        g = R._setup(path)
        g.fit_shared_memory()
        text = R.assemble(g)
    except R.Unsupported as e:
        return name, f"ERR {e}"
    except Exception as e:
        return name, f"ERR EXC {type(e).__name__}"
    if OUT:
        with open(os.path.join(OUT, name + ".spvasm"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return name, hashlib.sha256(text.encode()).hexdigest()
if __name__ == '__main__':
    d = sys.argv[1]
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.s'))
    out, t = [], time.time()
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(one, files, chunksize=8), 1):
            out.append(r)
            if i % 2000 == 0 or i == len(files):
                print(f'py-ctx: {i}/{len(files)} files, {time.time()-t:.1f} s', file=sys.stderr, flush=True)
    out.sort()
    sys.stdout.write(''.join(f'{n}\t{h}\n' for n, h in out))
