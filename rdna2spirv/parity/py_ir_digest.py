"""The Python side of `rdna2spirv ir-digest`: name, SHA-256 of json.dumps(parse_file(path), sort_keys=True) per .s file."""
import sys, os, json, hashlib, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from shader_ir import parse_file
def one(path):
    info = parse_file(path)
    return info['name'], hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
if __name__ == '__main__':
    d = sys.argv[1]
    files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.s'))
    out, t = [], time.time()
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as ex:
        for i, r in enumerate(ex.map(one, files, chunksize=8), 1):
            out.append(r)
            if i % 2000 == 0 or i == len(files):
                print(f'py-digest: {i}/{len(files)} files, {time.time()-t:.1f} s', file=sys.stderr, flush=True)
    out.sort()
    sys.stdout.write(''.join(f'{n}\t{h}\n' for n, h in out))
