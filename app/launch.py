"""Start the labeled interface with the frozen image recognition engine."""
import argparse
import sys
from pathlib import Path
from ui_runtime import HERE, V2, verify, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8506)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise ValueError('Invalid port')
    venv_gpu = V2 / '.venv-gpu'
    if venv_gpu.exists() and Path(sys.prefix).resolve() != venv_gpu.resolve():
        raise RuntimeError('Use the existing GPU environment')
    runtime('app')
    verify()
    from streamlit.web import cli
    sys.argv = ['streamlit', 'run', str(HERE / 'app.py'),
                '--server.address', '127.0.0.1', '--server.port', str(args.port),
                '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
                '--server.fileWatcherType', 'none',
                '--server.maxUploadSize', '20',
                '--theme.base', 'dark', '--theme.primaryColor', '#26bea5',
                '--theme.backgroundColor', '#0b1220',
                '--theme.secondaryBackgroundColor', '#121e30',
                '--theme.textColor', '#e6edf5']
    print(f'Open http://127.0.0.1:{args.port}', flush=True)
    cli.main()


if __name__ == '__main__':
    main()
