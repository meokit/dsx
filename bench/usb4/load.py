"""Local streaming load test for a four-slot DSX server. Python 3.10+."""
import concurrent.futures as cf
import json
import threading
import time
import urllib.request

URL = 'http://127.0.0.1:18090/v1/chat/completions'
CLOCK = time.monotonic

def request(i, barrier, limit):
    prompt = (f'Trial {i}. Write a detailed technical guide with 20 numbered sections '
              f'on implementing a database with {100+i} concurrent clients. Include examples in Python.')
    body = dict(model='deepseek-v4.1-flash', messages=[dict(role='user', content=prompt)],
                max_tokens=limit, temperature=0, stream=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type':'application/json'})
    barrier.wait(timeout=10)
    start = CLOCK()
    first = usage = None
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                break
            event = json.loads(line[6:])
            if 'error' in event:
                raise RuntimeError(event['error'])
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                if first is None and any(choice['delta'].get(k) for k in ('content','reasoning_content','reasoning')):
                    first = CLOCK()
        else:
            raise RuntimeError('missing DONE')
    if not first or not usage or usage['completion_tokens'] < 2:
        raise RuntimeError('missing output or usage')
    return dict(start=start, first=first, end=CLOCK(), usage=usage)

if __name__ == '__main__':
    with cf.ThreadPoolExecutor(8) as pool:
        for r, n in enumerate([1]+[1,4,4,1]*3+[8,8]):
            barrier = threading.Barrier(n)
            jobs = [pool.submit(request, r*10+j, barrier, 128 if r else 32) for j in range(n)]
            for job in jobs:
                try:
                    result = job.result()
                except Exception as exc:
                    result = dict(error=str(exc))
                print(json.dumps(dict(round=r, clients=n, **result)), flush=True)
