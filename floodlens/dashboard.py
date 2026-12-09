"""Local dashboard showing actual experiment outputs, never demo metrics."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def summary():
    runs = []
    for directory in sorted((ROOT / 'runs').glob('*')):
        if not directory.is_dir():
            continue
        config = read(directory / 'run.json')
        if not config or config.get('smoke_only'):
            continue
        metrics = []
        try:
            for line in (directory / 'metrics.jsonl').read_text().splitlines():
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # The training process may currently be writing a line.
        except FileNotFoundError:
            pass
        runs.append({'name': directory.name, 'epochs': metrics,
                     'best': min(metrics, key=lambda m: m['val']['loss']) if metrics else None,
                     'planned_epochs': config.get('epochs'), 'transform': config.get('transform', 'linear'),
                     'checkpoint_available': (directory / 'best.pt').is_file()})
    audit = read(ROOT / 'data/audit.json', {})
    return {'samples': audit.get('samples'), 'events': len(audit.get('events', {})),
            'runs': runs, 'evaluation': read(ROOT / 'runs/evaluation-01.json'),
            'db_evaluation': read(ROOT / 'runs/evaluation-db-01.json'),
            'radar_baseline': read(ROOT / 'runs/radar-baseline-02.json'),
            'galleries': [p.parent.name for p in (ROOT / 'runs').glob('*/review.html')]}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/summary':
            body, mime = json.dumps(summary()).encode(), 'application/json'
        elif self.path == '/':
            body, mime = (ROOT / 'floodlens/dashboard.html').read_bytes(), 'text/html; charset=utf-8'
        elif self.path.startswith('/gallery/'):
            name = self.path.removeprefix('/gallery/')
            if name not in summary()['galleries']:
                self.send_error(404); return
            body, mime = (ROOT / 'runs' / name / 'review.html').read_bytes(), 'text/html; charset=utf-8'
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    print(f'FloodLens: http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
