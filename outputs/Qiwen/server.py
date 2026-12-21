"""Loopback workbench for local Ollama or an owned single-slot Qwen service."""
import signal
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from engine import Engine, models

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, status=200):
        html = isinstance(data, bytes)
        if not html:
            data = json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',('text/html' if html else 'application/json')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        return (self.headers.get('Host')==self.server.host and
                self.headers.get('Origin','http://'+self.server.host)=='http://'+self.server.host and
                self.headers.get('Sec-Fetch-Site','none') in ('same-origin','none'))

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path=='/' and self.headers.get('Host')==self.server.host:
            return self.send_data((ROOT/'index.html').read_bytes())
        if not self.allowed():
            return self.send_data({'error':'本机来源校验未通过'},403)
        if url.path=='/state':
            try:
                return self.send_data(self.server.engine.state(int(parse_qs(url.query).get('chat',['0'])[0])))
            except ValueError:
                return self.send_data({},400)
        self.send_data({},404)

    def do_POST(self):
        if not self.allowed() or self.headers.get('Content-Type')!='application/json' or not self.path.startswith('/api/'):
            return self.send_data({},403)
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= (1048576 if self.path=='/api/import' else 20000):
                raise ValueError('无效请求')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data,dict):
                raise ValueError('请求格式错误')
            self.send_data(self.server.engine.action(self.path[5:],data))
        except sqlite3.IntegrityError:
            self.send_data({'error':'已保存同样的记忆'},409)
        except (TypeError,ValueError,OverflowError,RecursionError) as e:
            self.send_data({'error':str(e)},400)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=18765)
    p.add_argument('--db',type=Path,default=ROOT/'data'/'personal.sqlite')
    p.add_argument('--model',default=os.environ.get('QIWEN_MODEL','qwen3.5:4b'))
    p.add_argument('--backend',choices=['ollama','local9','local4'],default='ollama')
    p.add_argument('--budget-mib',type=int)
    args = p.parse_args()
    os.umask(0o077)
    runtime = None
    if args.backend in ('local9','local4'):
        from local_runtime import LocalRuntime
        try:
            runtime=LocalRuntime(args.budget_mib,four=args.backend=='local4')
            args.model=runtime.model
            runtime.validate()
        except (OSError,ValueError) as exc:
            sys.exit(str(exc))
    else:
        try:
            available = models()
        except OSError:
            sys.exit('无法连接本机 Ollama，请先启动 Ollama。')
        if args.model not in available:
            sys.exit('请选择已安装的本地 Qwen 模型。当前可用 '+', '.join(available))
    args.db.parent.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock = open(str(args.db)+'.lock','a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('该数据库已在使用中。')
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.host = f'127.0.0.1:{server.server_port}'
        for sig in (signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,signal.default_int_handler)
        server.engine = Engine(args.db,args.model,runtime=runtime)
        print(f'栖问 v0.13 · {args.model}   http://{server.host}/   按 Ctrl+C 退出',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.engine.shutdown()
