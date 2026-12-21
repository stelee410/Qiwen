import sqlite3
import unittest
from engine import Engine, Interrupted
from memory import classify, sentences


class LocalMemoryTests(unittest.TestCase):
    def setUp(self):
        self.e = Engine(':memory:','test',False)
        self.m = self.e.memory
        self.addCleanup(self.e.db.close)

    def interact(self,q,chat=1):
        rows,info=self.m.for_chat(q,chat)
        self.m.commit(chat,rows,info)
        return [r['body'] for r in rows]

    def test_upgrade(self):
        # Same memories and index schema as v0.1.
        with self.e.db:
            self.e.db.execute("insert into memories values(7,'我的爸爸爱喝茶。')")
            self.e.db.execute("insert into idx values('过期',7)")
        from memory import Memory
        Memory(self.e)
        Memory(self.e)
        self.assertEqual(self.e.search('我父亲喝什么？')[0]['id'],7)
        self.assertEqual(self.e.search('过期'),[])
        self.assertEqual(len(self.e.state(1)['memories']),1)

    def test_context(self):
        for item in ['青苔项目的代号是 C90。','青苔项目的主色是琥珀色。','白云项目的代号是 X31。','白云项目的主色是大红色。']:
            self.e.add_memory(item)
        self.assertIn('C90',self.interact('青苔项目的代号是什么？')[0])
        self.assertFalse(self.interact('它的配色呢？',2))
        before=self.m.topics[1].copy()
        self.e.search('白云项目')
        self.assertEqual(self.m.topics[1],before)
        matched=self.interact('它的配色呢？')
        self.assertIn('琥珀色',matched[0])
        self.assertTrue(all('青苔' in t for t in matched))
        self.assertEqual(self.m.topics[1]['depth'],2)
        self.assertTrue(all('白云' in t for t in self.interact('白云项目的主色是什么？')))
        self.assertEqual(self.m.topics[1]['depth'],1)
        self.assertFalse(self.interact('对了，今天天气怎么样？'))

    def test_expiry(self):
        self.e.add_memory('青苔项目的代号是 C90。')
        self.interact('青苔项目')
        self.m.topics[1]['time']-=1900
        self.assertFalse(self.interact('然后呢？'))
        self.assertEqual(self.m.topics[1]['depth'],1)

    def test_extract_no_generated_text(self):
        parts=sentences('青苔项目代号 C90。你好吗？')
        actual=classify(parts,'{"items":[{"index":0,"kind":"事实","text":"编造"},{"index":100,"kind":"偏好"}]}')
        self.assertEqual(actual,[('青苔项目代号 C90。','事实')])
        for text in ('请不要记住我的名字。','我的密码是例子。','如果我有一只猫。','你知道吗？'):
            self.assertFalse(sentences(text))

    def test_import_review(self):
        facts=[dict(text='青苔项目代号 C90。',type='fact'),dict(text='青苔项目代号 Ｃ９０'),
               dict(text='不应导入',protected=True),dict(text='失效',superseded=True),
               dict(text='不存在',deleted_at='old'),dict(text='我的密钥是示例'),dict(text='无效',type=[])]
        self.assertEqual(self.m.ingest(facts),{'added':1,'skipped':6})
        self.assertFalse(self.e.search('C90'))
        p=self.e.state(1)['proposals'][0]
        self.e.action('remember',dict(text=p['body'],proposal=p['id']))
        self.assertTrue(self.e.search('C90'))
        self.assertFalse(self.e.state(1)['proposals'])
        self.assertEqual(self.m.ingest(facts)['added'],0)
        with self.assertRaises(ValueError):
            self.m.ingest([dict(text='hi',slot_id=1),dict(text='bye',slot_id=2)])

    def test_replace_and_forget(self):
        i=self.e.add_memory('青苔项目代号 C90')
        self.assertEqual(self.m.similar('青苔项目代号 C91')[0]['id'],i)
        j=self.m.save('青苔项目代号 C91',replace=i)
        self.assertFalse(self.e.search('C90'))
        self.assertTrue(self.e.search('C91'))
        with self.assertRaises(ValueError):
            self.m.save('青苔项目代号 C92',replace=i)
        self.assertTrue(self.e.search('C91'))
        self.m.forget(j)
        self.assertFalse(self.e.search('C91'))

    def test_pinned_preferences(self):
        ids=[self.m.save('我喜欢中文回复 '+str(n),'偏好') for n in range(3)]
        self.assertFalse(self.interact('明天有雨吗？'))
        for i in ids[:2]:
            self.e.action('pin',dict(id=i))
        with self.assertRaises(ValueError):
            self.e.action('pin',dict(id=ids[2]))
        self.assertEqual(len(self.interact('明天有雨吗？')),2)
        self.assertFalse(self.e.search('明天有雨吗？'))

    def test_review_preemption(self):
        self.e.db.execute("insert into turns(chat,question,status) values(1,'我喜欢弹钢琴。','完成')")
        self.m.schedule(1,'我喜欢弹钢琴。')
        self.e.live=('review',1)
        self.e.fg.append(2)
        self.e.infer=lambda *a: ('{}',[],{})
        with self.assertRaises(Interrupted):
            self.e.review(1)
        self.assertEqual(self.e.state(1)['queued'],1)
        self.e.fg.clear()
        self.e.review(1)
        self.assertEqual(len(self.e.state(1)['proposals']),1)
        self.e.action('delete',dict(id=1))
        self.assertFalse(self.e.state(1)['proposals'])

    def test_auto_disabled(self):
        self.m.schedule(9,'我喜欢弹钢琴。')
        self.e.action('auto',dict(enabled=False))
        self.m.schedule(10,'我喜欢弹钢琴。')
        self.assertEqual(self.e.state(1)['queued'],0)

    def test_skill_retention(self):
        self.m.save('钢琴调音步骤清单','技能')
        self.m.save('钢琴调音步骤说明','事实')
        self.e.db.execute('update memory_meta set touched=1')
        self.assertEqual(self.e.search('钢琴调音步骤')[0]['kind'],'技能')
