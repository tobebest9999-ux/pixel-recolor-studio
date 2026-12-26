"""Standalone studio on a free loopback port. No changes to running services."""
import argparse
import sys
import webbrowser
from werkzeug.serving import make_server
from click_app import BACKBONE, create_app

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--no-browser',action='store_true')
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=0)
    args=p.parse_args()
    if not BACKBONE.is_file():
        print('[WARN] DINOv2 backbone not found:', BACKBONE, file=sys.stderr)
        print('[HINT] Run `python download_models.py` once to fetch the verified official weights.', file=sys.stderr)
    server=make_server(args.host,args.port,create_app(studio=True),threaded=True)
    url='http://%s:%d/' % (args.host, server.server_port)
    print('Pixel studio',url,flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
