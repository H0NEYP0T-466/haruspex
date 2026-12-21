import { useState } from 'react';
import api, { type URLReport } from '../services/api';
import './PhishingPage.css';

// Historical malicious_phish.csv samples. Keep displayed addresses non-clickable.
const examples = [
  { label: 'Benign', display: 'en[.]wikipedia[.]org/wiki/North_Dakota' },
  { label: 'Phishing', display: 'http://fb[.]com[.]accounts[.]login[.]userid[.]343441[.]fbsbk[.]com/' },
  { label: 'Malware', display: 'fapet[.]ipb[.]ac[.]id/isai/modules/mod_upgrade/bot[.]exe' },
  { label: 'Defacement', display: 'http://www[.]ikenmijnkunst[.]nl/index[.]php/exposities/exposities-2006' },
];

export default function PhishingPage() {
  const [url, setUrl] = useState('');
  const [result, setResult] = useState<URLReport>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  const selected = examples.find(example => example.display === url);

  async function analyze(value: string) {
    if (pending || !value.trim()) return;
    setUrl(value);
    const sample = examples.find(example => example.display === value);
    const input = sample ? sample.display.replaceAll('[.]', '.') : value.trim();
    setPending(true);
    setResult(undefined);
    setError('');
    try {
      setResult(await api.scanURL(input));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to analyze this URL.');
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="url-page">
      <header className="page-header">
        <h2>Phishing website detection</h2>
        <p>Check the URL for signs of phishing, malware or defacement. The scanner never opens the site.</p>
      </header>
      <form onSubmit={event => { event.preventDefault(); void analyze(url); }} className="card">
        <label htmlFor="scan-url">Website URL</label>
        <div className="url-controls">
          <input id="scan-url" required inputMode="url" autoComplete="off" spellCheck={false}
            maxLength={4096} placeholder="https://example.org/account" value={url} disabled={pending}
            onChange={e => { setUrl(e.target.value); setResult(undefined); setError(''); }} />
          <button className="btn btn-primary" disabled={pending || !url.trim()}>
            {pending ? 'Analyzing…' : 'Analyze URL'}
          </button>
        </div>
        <p>Remove passwords, reset tokens and other secrets before submitting.</p>
        <fieldset className="url-examples" disabled={pending}>
          <legend>Try a dataset example</legend>
          <div>
            {examples.map(example => (
              <button key={example.label} type="button" aria-pressed={selected === example}
                onClick={() => void analyze(example.display)}>
                {example.label}
              </button>
            ))}
          </div>
          <p>Choose a label to run the model. Examples use [.] to prevent accidental visits.</p>
        </fieldset>
        {error && <strong role="alert">{error}</strong>}
      </form>
      <div aria-live="polite">
        {result && (
          <section className="card">
            <p>{result.model} · URL classification</p>
            {selected && <p>Dataset label <strong>{selected.label}</strong> · Model prediction below</p>}
            <h3>{result.verdict}</h3>
            <code>{selected ? result.hostname.replaceAll('.', '[.]') : result.hostname}</code>
            <p>{result.verdict === 'benign'
              ? 'A benign prediction cannot confirm that a site is safe. Verify the domain before signing in.'
              : 'Avoid opening this link. Verify the sender through a trusted channel.'}</p>
            <h4>Model scores</h4>
            {Object.entries(result.scores).sort((a,b) => b[1]-a[1]).map(([label, score]) =>
              <div key={label} className="url-score">
                <span>{label}</span>
                <progress aria-label={label} max="1" value={score} />
                <span>{(100 * score).toFixed(1)}%</span>
              </div>
            )}
            {result.effects && Object.keys(result.effects).length > 0 && (
              <>
                <h4>What affected the phishing score?</h4>
                <p>Each value shows the original phishing score minus the score with that part masked.
                  Positive values mean masking lowered the score. This sensitivity check can create unusual URLs.</p>
                <dl className="url-effects">
                  {Object.entries(result.effects).map(([name, change]) =>
                    <div key={name}>
                      <dt>{name}</dt>
                      <dd>{change > 0 ? '+' : ''}{(100 * change).toFixed(1)} percentage points</dd>
                    </div>
                  )}
                </dl>
              </>
            )}
            <h4>URL observations</h4>
            {result.observations.length
              ? <ul>{result.observations.map(item => <li key={item}>{item}</li>)}</ul>
              : <p>No predefined indicators found.</p>}
            <p>These checks describe the URL. They do not explain the model’s decision.</p>
          </section>
        )}
      </div>
    </div>
  );
}
