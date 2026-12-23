"""Read load.py JSON lines from stdin."""
from collections import defaultdict
import json
import math
import statistics
import sys

groups = defaultdict(lambda: defaultdict(list))
for line in sys.stdin:
    row = json.loads(line)
    if row['round']:
        groups[row['clients']][row['round']].append(row)

def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]

for n, rounds in sorted(groups.items()):
    rows = [x for batch in rounds.values() for x in batch]
    valid = [x for x in rows if 'error' not in x]
    print(n, 'clients', len(valid), '/', len(rows))
    if len(valid) != len(rows) or any(len(b) != n for b in rounds.values()):
        print('Failed or incomplete bursts')
        continue
    usage = [x['usage'] for x in rows]
    lengths = [u['prompt_tokens'] for u in usage]
    tokens = sum(u['completion_tokens'] for u in usage)
    ttft = [x['first']-x['start'] for x in rows]
    latency = [x['end']-x['start'] for x in rows]
    elapsed = sum(max(x['end'] for x in b)-min(x['start'] for x in b) for b in rounds.values())
    print('input',min(lengths),max(lengths),'output',tokens,'cached',
          sum(u.get('prompt_tokens_details',{}).get('cached_tokens',0) for u in usage))
    print('output/s %.2f TTFT median/P95 %.3f %.3f latency P95 %.3f' %
          (tokens/elapsed, statistics.median(ttft), p95(ttft), p95(latency)))
    if n <= 4:
        window = sum(max(x['end'] for x in b)-min(x['first'] for x in b) for b in rounds.values())
        print('decode span tok/s %.2f' % ((tokens-len(rows))/window))
