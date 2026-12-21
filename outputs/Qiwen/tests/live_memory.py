"""End-to-end Qwen memory check. No access to the personal database."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Engine,models

model = sys.argv[1] if len(sys.argv)>1 else 'qwen3.5:4b'
assert model in models()
e = Engine(':memory:',model)


def chat(cid,q):
    e.action('ask',dict(id=cid,text=q))
    with e.cv:
        assert e.cv.wait_for(lambda:not e.live and not e.fg and
                             not e.rows('select tid from review_queue limit 1'),180)
    turn = e.state(cid)['turns'][-1]
    print(q,turn['answer'],turn['meta'].get('topic'),flush=True)
    assert turn['status']=='完成'
    return turn


chat(1,'我喜欢用中文交流。青苔项目的代号是 C90。')
proposals = e.state(1)['proposals']
assert not e.search('C90')
print('待确认',[(p['kind'],p['body']) for p in proposals])
p=next(p for p in proposals if 'C90' in p['body'])
e.action('remember',dict(text=p['body'],kind=p['kind'],proposal=p['id']))
e.add_memory('青苔项目的主色是琥珀色。')
other=e.add_memory('白云项目的代号是 X31。')
cid=e.action('new',{})['chat']
first=chat(cid,'青苔项目的代号是什么？')
assert 'C90' in first['answer'] and other not in first['meta']['memories']
follow=chat(cid,'它的配色呢？')
assert '琥珀' in follow['answer'] and follow['meta']['topic']=='接续'
last=chat(cid,'对了，白云项目的代号是什么？')
assert 'X31' in last['answer'] and last['meta']['memories']==[other]
