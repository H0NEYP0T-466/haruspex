"""Classify URL strings without resolving or requesting the destination."""
import json
import logging
import re
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, SecretStr

from haruspex.config import MODEL_DIR as MODELS
from haruspex.url_features import LABELS, WIDTH, encode, features, normalize

router = APIRouter()
MODEL_DIR = MODELS / 'phishing'


class URLRequest(BaseModel):
    url: SecretStr


@lru_cache(maxsize=1)
def load_model():
    meta = json.loads((MODEL_DIR / 'metrics.json').read_text())
    if meta['labels'] != LABELS:
        raise ValueError('Incompatible label order')
    if meta['winner'] == 'v2':
        from haruspex.url_ensemble import URLEnsemble
        names = {'cnn': 'CNN', 'byte': 'Byte transformer', 'hybrid': 'CNN–transformer'}
        model = URLEnsemble(MODEL_DIR / 'v2', meta).eval()
        return ' + '.join(names[k] for k in meta['members']), model
    if meta['winner'] == 'cnn':
        import torch

        from haruspex.url_net import URLNet
        net = URLNet()
        net.load_state_dict(torch.load(MODEL_DIR / 'cnn.pt', map_location='cpu', weights_only=True))
        return 'Character CNN with attention', net.eval()
    if meta['winner'] == 'tree':
        from xgboost import XGBClassifier
        tree = XGBClassifier(n_jobs=1)
        tree.load_model(MODEL_DIR / 'tree.ubj')
        return 'XGBoost', tree
    raise ValueError('Unknown classifier')


def classify(model, url, host):
    """Batch the original and component-masked URLs without returning sensitive values."""
    if hasattr(model, 'predict_proba'):
        x = np.array([list(features(url, host).values())], dtype=np.float32)
        return model.predict_proba(x)[0], {}
    import torch
    from haruspex.url_ensemble import URLEnsemble

    parts = re.fullmatch(r'([^/?#]+)(/[^?#]*)?(\?[^#]*)?(#.*)?', url)
    variants = [list(encode(url))]
    labels = []
    for i, label in enumerate(['Host and authority', 'Path', 'Query', 'Fragment'], start=1):
        if not parts or not parts[i]:
            continue
        start, end = parts.span(i)
        start += int(i > 1)
        masked = url[:start] + ('*' * len(url[start:end].encode())) + url[end:]
        encoded = list(encode(masked))
        if encoded != variants[0]:
            labels.append(label)
            variants.append(encoded)
    with torch.inference_mode():
        output = model(torch.tensor(variants))
        scores = output if isinstance(model, URLEnsemble) else output.softmax(1)
        deltas = (scores[0, 3] - scores[1:, 3]).tolist()
        return scores[0].numpy(), dict(zip(labels, deltas))


@router.post('/phishing')
def scan(request: URLRequest):
    try:
        url, host, _ = normalize(request.url.get_secret_value())
    except ValueError:
        raise HTTPException(422, 'Enter a valid HTTP or HTTPS URL up to 4096 characters.') from None
    try:
        name, model = load_model()
        scores, effects = classify(model, url, host)
    except Exception:
        logging.getLogger(__name__).exception('URL classifier unavailable')
        raise HTTPException(503, 'URL model unavailable. Check the phishing model bundle.') from None
    facts = features(url, host)
    flags = [title for key, title in [
        ('numeric address', 'Numeric host address'), ('punycode', 'Internationalized hostname'),
        ('count %', 'Percent signs in URL'), ('contains login', 'Contains “login”'),
        ('contains verify', 'Contains “verify”')
    ] if facts[key]]
    if '@' in url.split('/')[0].split('?')[0].split('#')[0]:
        flags.append('Credentials before hostname')
    if not hasattr(model, 'predict_proba') and len(url.encode()) > WIDTH:
        flags.append('Long URL. Model used the first 128 and last 64 bytes.')
    return dict(model=name, hostname=host, verdict=LABELS[int(scores.argmax())],
                scores=dict(zip(LABELS, map(float, scores))), observations=flags, effects=effects)
