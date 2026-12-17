import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from haruspex.api.routes import phishing
from haruspex.url_features import LABELS, WIDTH, encode, normalize

app = FastAPI()
app.include_router(phishing.router, prefix='/api')
client = TestClient(app)


def test_representation():
    assert normalize('HTTPS://EXAMPLE.org/') == normalize('example.org')
    assert normalize('a.shop.example.co.uk/login')[2] == 'example.co.uk'
    assert normalize('https://trusted.example@actual.example/login')[1] == 'actual.example'
    assert normalize('bücher.example')[1] == 'xn--bcher-kva.example'
    assert len(encode('x' * 500)) == WIDTH


@pytest.mark.parametrize('value', ['', 'javascript:alert(1)', 'ftp://example.org', 'http://',
                                   'a b.com', 'example.com:99999', 'a.com/' + 'b' * 4096])
def test_invalid(value):
    assert client.post('/api/phishing', json={'url': value}).status_code == 422


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(phishing, 'MODEL_DIR', tmp_path)
    phishing.load_model.cache_clear()
    assert client.post('/api/phishing', json={'url': 'example.org'}).status_code == 503


def test_shared_notebook_code():
    root = Path(__file__).resolve().parents[3]
    cells = json.loads((root / 'phishing/haruspex.ipynb').read_text())['cells']
    for cell, module in zip(cells[1:3], ['url_features', 'url_net']):
        assert ''.join(cell['source']) == (root / f'backend/haruspex/{module}.py').read_text()


@pytest.mark.skipif(not (phishing.MODEL_DIR / 'metrics.json').exists(), reason='Requires Kaggle bundle')
def test_live_model():
    response = client.post('/api/phishing', json={'url': 'https://example.org/login?token=PRIVATE'})
    assert response.status_code == 200
    assert 'PRIVATE' not in response.text
    result = response.json()
    assert list(result['scores']) == LABELS
    assert sum(result['scores'].values()) == pytest.approx(1)
    assert result['verdict'] == max(result['scores'], key=result['scores'].get)


def test_v2_notebook_matches_runtime():
    root = Path(__file__).resolve().parents[3]
    notebook = json.loads((root / 'phishing/v2/haruspex-v2.ipynb').read_text())
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    for cell, module in zip(cells[:3], ['url_features', 'url_net', 'url_context']):
        assert ''.join(cell['source']) == (root / f'backend/haruspex/{module}.py').read_text()


def test_v2_probability_adjustment(tmp_path):
    import torch
    from haruspex.url_ensemble import URLEnsemble
    from haruspex.url_net import URLNet

    model = URLNet().eval()
    torch.save(model.state_dict(), tmp_path / 'cnn.pt')
    ensemble = URLEnsemble(tmp_path, {'members': ['cnn'], 'bias': 1.4}).eval()
    url, host, _ = normalize('example.org/login')
    with torch.inference_mode():
        raw = model(torch.tensor([list(encode(url))])).softmax(1)[0]
        raw[3] *= 1.4
        expected = raw / raw.sum()
    scores, effects = phishing.classify(ensemble, url, host)
    assert set(effects) == {"Host and authority", "Path"}
    assert scores == pytest.approx(expected.numpy(), abs=1e-6)
