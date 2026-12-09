"""Download planned real products; credentials are prompted locally, never saved."""
import argparse
import getpass
import hashlib
import json
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

TOKEN_URL = 'https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Login:
    def __init__(self, username, password, totp):
        self.username, self.password, self.totp = username, password, totp
        self.tokens, self.expires = {}, 0

    def token(self):
        if time.monotonic() < self.expires:
            return self.tokens['access_token']
        fields = {'client_id': 'cdse-public'}
        if self.tokens.get('refresh_token'):
            fields.update(grant_type='refresh_token', refresh_token=self.tokens['refresh_token'])
        else:
            fields.update(grant_type='password', username=self.username, password=self.password)
            if self.totp:
                fields['totp'] = self.totp
        request = Request(TOKEN_URL, data=urlencode(fields).encode(),
                          headers={'Content-Type': 'application/x-www-form-urlencoded'})
        try:
            with urlopen(request, timeout=30) as response:
                self.tokens = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'Copernicus login failed (HTTP {exc.code}); check credentials/2FA locally.') from None
        self.expires = time.monotonic() + max(1, self.tokens.get('expires_in', 600) - 60)
        return self.tokens['access_token']


def open_download(url, token, offset):
    opener = build_opener(NoRedirect())
    for _ in range(6):
        parsed = urlparse(url)
        if parsed.scheme != 'https':
            raise ValueError('Only HTTPS downloads are allowed')
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        # Do not forward the account bearer token to a signed storage redirect.
        if parsed.hostname and (parsed.hostname == 'dataspace.copernicus.eu' or parsed.hostname.endswith('.dataspace.copernicus.eu')):
            headers['Authorization'] = 'Bearer ' + token
        try:
            return opener.open(Request(url, headers=headers), timeout=120)
        except HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308) and exc.headers.get('Location'):
                from urllib.parse import urljoin
                url = urljoin(url, exc.headers['Location'])
            else:
                raise RuntimeError(f'Download failed (HTTP {exc.code}); rerun to resume.') from None
    raise RuntimeError('Too many download redirects')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/case-study/raw'))
    parser.add_argument('--two-factor', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    login = Login(input('Copernicus account email: ').strip(), getpass.getpass('Copernicus password: '),
                  getpass.getpass('Current 2FA code: ') if args.two_factor else '')
    records = []
    for side in ('before', 'after'):
        feature = plan['selected'][side]
        product = feature['assets']['Product']
        identifier = feature['id']
        if Path(identifier).name != identifier or '/' in identifier or '\\' in identifier:
            raise ValueError('Unsafe product identifier')
        final = args.output / (identifier + '.SAFE.zip')
        partial = final.with_suffix(final.suffix + '.part')
        expected = product.get('file:size')
        if final.exists():
            if expected and final.stat().st_size != expected:
                raise ValueError(f'Existing archive size mismatch: {final.name}')
        else:
            offset = partial.stat().st_size if partial.exists() else 0
            with open_download(product['href'], login.token(), offset) as response:
                resume = offset > 0 and response.status == 206
                if resume and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Server returned unexpected resume offset')
                total = offset if resume else 0
                with partial.open('ab' if resume else 'wb') as stream:
                    last = -1
                    for block in iter(lambda: response.read(1024*1024), b''):
                        stream.write(block); total += len(block)
                        progress = total // (100*1024*1024)
                        if progress != last:
                            print(f'{side}: {total/1e9:.2f} GB / {(expected or 0)/1e9:.2f} GB', flush=True); last = progress
            if expected and partial.stat().st_size != expected:
                raise ValueError('Incomplete archive; rerun to resume')
            if not zipfile.is_zipfile(partial):
                raise ValueError('Downloaded response is not a ZIP product')
            partial.rename(final)
        digest = hashlib.sha256()
        with final.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        records.append({'side': side, 'product_id': identifier, 'archive': str(final.resolve()),
                        'sha256': digest.hexdigest(), 'bytes': final.stat().st_size})
        print(f'Verified {side} product: {final.name}', flush=True)
    (args.output / 'downloads.json').write_text(json.dumps(records, indent=2))
    print('Both products downloaded. Calibration and terrain correction are still required.', flush=True)


if __name__ == '__main__':
    main()
