"""module_cmp.py <rust.txt> <python.txt>: module parity by category. Both translated and equal is the check; a
program Rust translates and Python refuses, or both translate differently, is a failure; Python translating what
Rust refuses as "not ported" is expected while the port is in progress."""
import sys, collections
def load(p):
    return dict(l.rstrip('\n').split('\t', 1) for l in open(p, encoding='utf-8') if l.strip())
rs, py = load(sys.argv[1]), load(sys.argv[2])
cat, examples = collections.Counter(), collections.defaultdict(list)
for n in sorted(set(rs) | set(py)):
    r, p = rs.get(n, 'ERR missing'), py.get(n, 'ERR missing')
    re_, pe = r.startswith('ERR '), p.startswith('ERR ')
    if not re_ and not pe:
        k = 'same' if r == p else 'DIFFERENT'
    elif re_ and pe:
        k = 'both refuse' if r == p else 'both refuse (other reason)'
    elif re_:
        k = 'rust not ported' if 'not ported' in r else 'RUST REFUSES'
    else:
        k = 'PYTHON REFUSES'
    cat[k] += 1
    if len(examples[k]) < 5:
        examples[k].append(f'{n}: rust={r[:100]} | py={p[:100]}')
for k, v in sorted(cat.items()):
    print(f'{k}: {v}')
    if k.isupper() or k in ('DIFFERENT', 'both refuse (other reason)'):
        for e in examples[k]:
            print('   ', e)
bad = sum(v for k, v in cat.items() if k.isupper() or k == 'DIFFERENT')
print(f'failures: {bad}')
sys.exit(1 if bad else 0)
