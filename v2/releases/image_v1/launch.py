"""Start the image-only release on localhost, with all caches confined to D:."""
import argparse
from pathlib import Path
import sys
from support import HERE, V2, runtime, verify_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8505)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise ValueError('Choose a port between 1024 and 65535')
    if Path(sys.prefix).resolve() != (V2/'.venv-gpu').resolve():
        raise RuntimeError('Use v2/.venv-gpu/Scripts/python.exe')
    runtime('app',network=True)
    verify_assets()
    from streamlit.web import cli
    sys.argv = ['streamlit','run',str(HERE/'app.py'),'--server.address','127.0.0.1',
        '--server.port',str(args.port),'--server.headless','true','--browser.gatherUsageStats','false',
        '--server.fileWatcherType','none','--server.maxUploadSize','20','--theme.base','dark',
        '--theme.primaryColor','#26bea5','--theme.backgroundColor','#0b1220',
        '--theme.secondaryBackgroundColor','#121e30','--theme.textColor','#e6edf5']
    print(f'Open http://127.0.0.1:{args.port} | Stop with Ctrl+C',flush=True)
    cli.main()


if __name__=='__main__':
    main()
