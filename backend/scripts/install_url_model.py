"""Install a trusted HARUSPEX Kaggle export from a local ZIP."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haruspex.config import OUTPUT_DIR as OUTPUT


def install_v2(archive, metrics):
    from haruspex.url_ensemble import URLEnsemble

    root = OUTPUT / 'models' / 'phishing'
    files = {
        root / 'v2': ['cnn.pt', 'hybrid.pt', 'byte.pt'],
        OUTPUT / 'plots' / 'phishing' / 'v2': [
            'eda.png', 'correlation.png', 'confusion.png', 'roc.png', 'pr.png', 'learning.png'],
        OUTPUT / 'reports' / 'phishing' / 'v2': [
            'cv.json', 'history.json', 'metrics.json', 'validation.json', 'search.json',
            'audit.json', 'random.json'],
    }
    contents = {folder / name: archive.read(name) for folder, names in files.items() for name in names}
    for path, blob in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    URLEnsemble(root / 'v2', metrics)
    # Replace the active manifest only once all selected weights load successfully.
    pending = root / 'metrics.tmp'
    pending.write_bytes(archive.read('metrics.json'))
    pending.replace(root / 'metrics.json')
    print('Installed V2. Restart FastAPI to reload the model.')


def install(path):
    with ZipFile(path) as archive:
        metrics = json.loads(archive.read('metrics.json'))
        if metrics['labels'] != ['benign', 'defacement', 'malware', 'phishing']:
            raise ValueError('Unexpected class order')
        if metrics['winner'] == 'v2':
            install_v2(archive, metrics)
            return
        if metrics['winner'] not in ('cnn', 'tree'):
            raise ValueError('Unsupported model')
        files = {name: archive.read(name) for name in
                 ['cnn.pt', 'tree.ubj', 'confusion.png', 'roc.png', 'metrics.json']}
    for name, contents in files.items():
        folder = OUTPUT / ('plots' if name.endswith('.png') else 'models') / 'phishing'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(contents)
    print('Installed', metrics['winner'], 'as the active URL classifier. Restart FastAPI.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    install(parser.parse_args().archive)
