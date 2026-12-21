"""Optional integration probe. Uses an in-memory database and the local model only."""
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Engine,models

model = sys.argv[1] if len(sys.argv)>1 else 'qwen3.5:4b'
assert model in models(), '请先安装支持工具调用的本地千问模型'
e = Engine(':memory:',model)

def until(pred, seconds=180):
    with e.cv:
        if not e.cv.wait_for(pred,seconds):
            raise TimeoutError('等待超时，请检查 Ollama')

def ask(cid,text):
    t0 = time.monotonic()
    e.action('ask',dict(id=cid,text=text))
    until(lambda:not e.fg and (not e.live or e.live[0]=='bg'))
    t = e.state(cid)['turns'][-1]
    print('前台耗时',round(time.monotonic()-t0,3),'s',t['answer'],t['meta'],flush=True)
    assert t['status']=='完成',t
    return t

for topic in ['怎样测试长期记忆检索？','如何选择端侧模型？','怎么比较两种工具路由方案？']:
    e.action('job',dict(text=topic))
for _ in range(500):
    with e.cv:
        if e.live and e.live[0]=='bg':
            break
    time.sleep(.01)
time.sleep(.3)
t = ask(1,'请用计算器算一下 (172+321)*28')
assert '13804' in t['answer'].replace(',','') and any(x['name']=='calculate' and x['ok'] for x in t['meta']['tools'])
e.add_memory('青苔项目代号为 C90。')
chat=e.action('new',{})['chat']
t=ask(chat,'青苔项目的代号是什么？')
assert 'C90' in t['answer'] and t['meta']['memories']
until(lambda:not e.bg and not e.live,900)
jobs = e.state(chat)['jobs']
print('任务、阶段数、打断次数',[(j['id'],len(j['stages']),j['interrupts']) for j in jobs])
assert all(j['status']=='完成' for j in jobs) and sum(j['interrupts'] for j in jobs)>0
