"""Bounded local TCP loading fixture with immutable, identity-bound receipts.

Logical nodes are threads in one process. Delays are injected, not production
measurements. A cancelled owner must drain futures before storage is released.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib,socket,socketserver,struct,threading,time

U64=struct.Struct('!Q')
def read_exact(sock,n):
    out=bytearray()
    while len(out)<n:
        block=sock.recv(min(n-len(out),1024*1024))
        if not block:raise EOFError('truncated TCP receipt')
        out.extend(block)
    return bytes(out)

@dataclass(frozen=True)
class VerifiedLoad:
    identity:str
    payload:bytes
    submitted_ns:int
    received_ns:int
    verified_ns:int
    sha256:str

class LoadFixture:
    def __init__(self,objects,nodes=4):
        self.objects=objects;self.executor=ThreadPoolExecutor(max_workers=nodes)
        self.servers=[];self.threads=[];self.futures=[]
        owner=self
        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                key,delay=struct.unpack('!II',read_exact(self.request,8))
                with self.server.service_lock:
                    time.sleep(delay/1000)
                    value=owner.objects[key][1]
                    self.request.sendall(U64.pack(len(value))+value)
        class Server(socketserver.ThreadingTCPServer):
            daemon_threads=False;block_on_close=True;allow_reuse_address=False
        for _ in range(nodes):
            server=Server(('127.0.0.1',0),Handler);server.service_lock=threading.Lock()
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            self.servers.append(server);self.threads.append(thread)
    def submit(self,key,delay_ms=0,identity=None,digest=None):
        expected,payload=self.objects[key];identity=expected if identity is None else identity
        digest=hashlib.sha256(payload).hexdigest() if digest is None else digest
        submitted=time.monotonic_ns();port=self.servers[key%len(self.servers)].server_address[1]
        def load():
            with socket.create_connection(('127.0.0.1',port),timeout=5) as sock:
                sock.settimeout(5);sock.sendall(struct.pack('!II',key,delay_ms))
                n,=U64.unpack(read_exact(sock,8))
                if n!=len(payload):raise ValueError('invalid receipt size')
                data=read_exact(sock,n);received=time.monotonic_ns()
            actual=hashlib.sha256(data).hexdigest()
            if identity!=expected or actual!=digest:raise ValueError('identity/checksum mismatch')
            return VerifiedLoad(identity,data,submitted,received,time.monotonic_ns(),actual)
        f=self.executor.submit(load);self.futures.append(f);return f
    def close(self):
        # Cancellation of inference does not cancel a running TCP transfer.
        self.executor.shutdown(wait=True,cancel_futures=False)
        for s in self.servers:s.shutdown();s.server_close()
        for t in self.threads:t.join()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
