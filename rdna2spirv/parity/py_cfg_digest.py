"""The Python side of `rdna2spirv cfg-digest`: a branching program's basic blocks as translate() builds them, then
cfg_structure.split_irreducible, the de-duplicated successors, structure() and depth()."""
import sys, os, json, hashlib, time, inspect
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
import rdna2spirv as R
import cfg_structure as C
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
        insns = R.fold_far_branches(p["insns"])
        d = {"name": p["name"]}
        if not any(R.base_op(i["op"]) in R.BRANCHES for i in insns):
            d["straight"] = True
        else:
            if any(R.base_op(i["op"]) in R.BRANCHES and not i.get("enc") for i in insns):
                raise R.Unsupported("branch without encoding")
            def next_pc(ins):
                return ins["pc"] + len(ins["enc"]) // 2
            def target(ins):
                if "target" in ins:
                    return ins["target"]
                imm = next((x for x in ins["args"] if x["k"] == "imm"), None)
                if imm is None:
                    raise R.Unsupported("branch without offset")
                v = imm["v"] & 0xFFFF
                return next_pc(ins) + 4 * (v - 0x10000 if v & 0x8000 else v)
            leaders = {insns[0]["pc"]}
            for ins in insns:
                if R.base_op(ins["op"]) in R.BRANCHES:
                    leaders.add(target(ins))
                    leaders.add(next_pc(ins))
            pcs = {i["pc"] for i in insns}
            starts = sorted(q for q in leaders if q in pcs)
            if any(q not in starts for q in (target(i) for i in insns if R.base_op(i["op"]) in R.BRANCHES)):
                raise R.Unsupported("branch target outside code")
            index = {q: n for n, q in enumerate(starts)}
            blocks = [[] for _ in starts]
            cur = -1
            for ins in insns:
                if ins["pc"] in index:
                    cur = index[ins["pc"]]
                blocks[cur].append(ins)
            raw_edges = []
            for n, blk in enumerate(blocks):
                last = next((i for i in blk if R.base_op(i["op"]) == "s_endpgm" or R.base_op(i["op"]) in R.BRANCHES), None)
                fall = [n + 1] if n + 1 < len(blocks) else []
                if last is None:
                    raw_edges.append(fall)
                elif R.base_op(last["op"]) == "s_endpgm":
                    raw_edges.append([])
                elif R.base_op(last["op"]) == "s_branch":
                    raw_edges.append([index[target(last)]])
                else:
                    raw_edges.append([index[target(last)]] + fall)
            d["raw_edges"] = raw_edges
            edges, orig = raw_edges, list(range(len(raw_edges)))
            res = C.split_irreducible(raw_edges)
            d["split"] = None if res is None else True
            if res is not None and len(res[0]) > len(blocks):
                edges, orig = res
            d["orig"] = orig
            succ = [list(dict.fromkeys(e)) for e in edges]
            d["succ"] = succ
            tree = C.structure(succ)
            d["tree"] = tree
            if tree is not None:
                d["depth"] = C.depth(tree)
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
                print(f'py-cfg: {i}/{len(files)} files, {time.time()-t:.1f} s', file=sys.stderr, flush=True)
    out.sort()
    sys.stdout.write(''.join(f'{n}\t{h}\n' for n, h in out))
