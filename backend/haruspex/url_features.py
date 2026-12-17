"""Offline URL representation shared with the Kaggle notebook."""
import re
import math
import ipaddress
from collections import Counter
from urllib.parse import urlsplit

LABELS = ['benign', 'defacement', 'malware', 'phishing']
WIDTH = 192


def normalize(value):
    raw = value.strip()
    if not raw or len(raw) > 4096 or re.search(r'[\s\x00-\x1f\x7f\\]', raw):
        raise ValueError
    parts = urlsplit(raw if re.match(r'(?i)^https?://', raw) else '//' + raw)
    host = (parts.hostname or '').rstrip('.')
    if not host or parts.port == 0:
        raise ValueError
    try:
        ip = ipaddress.ip_address(host)
        host = f'[{ip}]' if ip.version == 6 else str(ip)
        group = host
    except ValueError:
        host = host.encode('idna').decode().lower()
        labels = host.split('.')
        if (len(labels) < 2 or labels[-1].isdigit() or len(host) > 253
                or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', x) for x in labels)):
            raise ValueError
        depth = 3 if len(labels[-1]) == 2 and len(labels[-2]) <= 3 else 2
        group = '.'.join(labels[-depth:])
    user, sep, _ = parts.netloc.rpartition('@')
    url = user + sep + host + (f':{parts.port}' if parts.port else '')
    url += parts.path if parts.path != '/' else ''
    url += ('?' + parts.query if parts.query else '') + ('#' + parts.fragment if parts.fragment else '')
    return url, host, group


def features(url, host):
    low = url.lower()
    ratios = [n / len(url) for n in Counter(url).values()]
    return {
        'length': len(url), 'host length': len(host), 'host dots': host.count('.'),
        'numeric address': int(host.startswith('[') or host[-1].isdigit() and host.replace('.', '').isdigit()),
        'host digits': sum(c.isdigit() for c in host), 'host hyphens': host.count('-'),
        'punycode': int('xn--' in host), 'suffix length': len(host.split('.')[-1]),
        'longest host label': max(map(len, host.split('.'))),
        'digits': sum(c.isdigit() for c in url), 'uppercase': sum(c.isupper() for c in url),
        'entropy': -sum(p * math.log2(p) for p in ratios),
        'longest component': max(map(len, re.split(r'[/?.=&]', url))),
        **{'count ' + c: url.count(c) for c in './-_%?&=@:#~+'},
        **{'contains ' + term: int(term in low) for term in
           ('login', 'secure', 'verify', 'account', 'update', 'bank', '.php', '.html', '.exe', 'www.', '.com', 'index', 'wp-', 'http')}
    }


def encode(url):
    data = url.encode()
    if len(data) > WIDTH:
        data = data[:128] + data[-64:]
    return data.ljust(WIDTH, b'\0')
