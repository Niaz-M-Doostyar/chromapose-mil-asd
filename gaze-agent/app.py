"""Local, single-user research demonstration. No retrieval outside the aggregate registry."""
from pathlib import Path
import json,os,sys,webbrowser
from http.server import BaseHTTPRequestHandler,HTTPServer
from agent import registry,outcome

def start():
    from llm import policy,route
    records=registry()
    models=[policy(s) for s in (615,981)]
    html=Path('app.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,code,content,mime='application/json; charset=UTF-8'):
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.send_header('Content-Length',str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        def do_GET(self):
            if self.headers.get('Host')!=host or self.path!='/':return self.send(404,b'{}')
            self.send(200,html,'text/html; charset=UTF-8')
        def do_POST(self):
            if self.headers.get('Host')!=host or self.headers.get('Origin')!=url or self.headers.get('Content-Type')!='application/json':return self.send(403,b'{}')
            try:
                size=int(self.headers.get('Content-Length',0))
                if size<=0 or size>4096 or self.path!='/ask':raise ValueError
                req=json.loads(self.rfile.read(size))
                if not isinstance(req,dict) or set(req)!=set(['study','question']) or req['study'] not in ('asd','tokyo'):raise ValueError
                q=req['question']
                if not isinstance(q,str) or not 1<=len(q.strip())<=320 or '<|' in q:raise ValueError
            except (ValueError,TypeError):return self.send(400,b'{}')
            try:
                calls=[route(m,t,[req])[0]['call'] for m,t in models]
                result=outcome(req,*calls,records)
                self.send(200,json.dumps(result,ensure_ascii=False).encode())
            except Exception:
                self.send(500,b'{}')
    server=HTTPServer(('127.0.0.1',0),Handler)
    host='127.0.0.1:'+str(server.server_port)
    url='http://'+host
    print(url,flush=True)
    print('Local study session. Stop with Control+C in this window.',flush=True)
    if '--no-open' not in sys.argv:webbrowser.open_new_tab(url+'/')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':start()
