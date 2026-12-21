import json
import tempfile
import unittest
from pathlib import Path
from engine import Engine, calculate, fingerprint


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name)/'test.sqlite'
        self.e = Engine(self.path,'test',False)

    def tearDown(self):
        self.e.db.close()
        self.dir.cleanup()

    def restart(self):
        self.e.db.close()
        self.e = Engine(self.path,'test',False)

    def test_memory(self):
        i = self.e.add_memory('青苔项目代号 C90')
        self.restart()
        self.assertEqual(self.e.search('青苔项目的代号？')[0]['id'],i)
        self.assertTrue(self.e.search('c90'))
        self.e.action('forget',dict(id=i))
        self.assertFalse(self.e.search('青苔'))
        self.assertFalse(self.e.rows('select * from idx'))

    def test_isolated_chat(self):
        self.e.action('ask',dict(id=1,text='hi'))
        self.assertEqual(self.e.state(self.e.action('new',{})['chat'])['turns'],[])
        self.restart()
        self.assertEqual(self.e.state(1)['turns'][0]['status'],'已中断')

    def test_queue_limit_and_pause(self):
        for i in range(5):
            self.e.action('job',dict(text=str(i)))
        with self.assertRaises(ValueError):
            self.e.action('job',dict(text='six'))
        self.e.action('pause',dict(id=1))
        self.restart()
        self.assertNotIn(1,self.e.bg)
        self.e.action('resume',dict(id=1))
        self.assertEqual(self.e.bg[-1],1)

    def test_restart_with_checkpoint(self):
        self.e.action('job',dict(text='topic'))
        self.e.db.execute("update jobs set stages=?,status='思考中'",(json.dumps(['first']),))
        self.restart()
        self.assertEqual(list(self.e.bg),[1])
        self.e.infer = lambda *a: ('second',[],{'limited':False})
        self.e.live = ('bg',self.e.bg.popleft())
        self.e.background(1)
        self.assertEqual(self.e.state(1)['jobs'][0]['stages'],['first','second'])

    def test_calculator(self):
        self.assertEqual(calculate('(172+321)*28'),'13804')
        for bad in ('__import__("sys")','3**99999','9/0','1<<100','(1,2)'):
            with self.assertRaises((ValueError,ArithmeticError)):
                calculate(bad)

    def test_failed_tool_retry(self):
        seen = []
        def infer(messages,limit,tools=None):
            seen.append([t['function']['name'] for t in tools or []])
            if len(seen)==1:
                return '',[{'function':{'name':'calculate','arguments':{'expression':'3/0'}}}],{}
            if len(seen)==2:
                return '',[{'function':{'name':'clock','arguments':{}}}],{}
            return 'ok',[],{}
        self.e.infer = infer
        tid=self.e.action('ask',dict(id=1,text='今天星期几？'))['id']
        self.e.live=('fg',tid)
        self.e.foreground(tid)
        self.assertNotIn('calculate',seen[1])
        self.assertEqual(self.e.ranking('时间')[0][0],'clock')
        self.assertEqual(self.e.ranking('时间')[1]['calculate'],-2)

    def test_correction(self):
        self.e.db.execute("insert into turns(chat,question,status) values(1,'算一下 5+12','完成')")
        self.e.action('correct',dict(id=1,text='calculate'))
        self.restart()
        self.assertEqual(self.e.one('select * from fixes')['pattern'],fingerprint('算一下 9+13'))
        self.assertNotEqual(fingerprint('算一下 9+13'),fingerprint('今天星期几'))
        self.e.action('reset',{})
        self.assertEqual(self.e.state(1)['fixes'],0)
