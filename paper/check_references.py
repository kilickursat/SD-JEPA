"""Compare published DOI metadata to the manuscript. No manuscript or author information is sent."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

def norm(text):
    return re.sub('[^a-z0-9]', '', str(text).casefold())

def main(cache):
    base = Path(__file__).resolve().parent / 'preprint'
    tex = (base / 'main.tex').read_text()
    refs = re.findall(r'\\bibitem\{([^}]+)\} (.+)', (base / 'main.bbl').read_text())
    keys = set(key for group in re.findall(r'\\cite\{([^}]+)\}', tex) for key in group.split(','))
    if len(keys) != len(refs) or keys != {r[0] for r in refs}:
        raise ValueError('Cited keys and bibliography entries do not match')
    print(len(keys), 'matched bibliography keys')
    cache.mkdir(parents=True, exist_ok=True)
    for key,body in refs:
        doi = re.search(r'https://doi.org/([^\}]+)\}', body)
        if not doi:
            print(key, 'see manual check in CITATION_AUDIT.md')
            continue
        doi = doi[1]
        dataset = doi.startswith('10.5281/')
        url = ('https://api.datacite.org/dois/' if dataset else 'https://api.crossref.org/works/') + doi
        f = cache / (key + '.json')
        if not f.exists():
            with urlopen(url, timeout=20) as r:
                doc = json.load(r)
            f.write_text(json.dumps(doc,indent=2))
            time.sleep(.5)
        doc = json.loads(f.read_text())
        if dataset:
            m = doc['data']['attributes']
            fields = [m['titles'][0]['title'],m['doi'],m['creators'][0]['name'].split(',')[0],
                      m['publicationYear'],m['version']]
        else:
            m = doc['message']
            fields = [m['title'][0],m['DOI'],m['author'][0]['family'],m['published']['date-parts'][0][0],
                      m.get('page',m.get('article-number',''))]
        if fields[1].casefold() != doi.casefold():
            raise ValueError('Mismatched DOI for ' + key)
        for value in fields:
            if norm(value) not in norm(body):
                raise ValueError(f'Mismatch for {key} in {value}')
        print(key,doi,'verified')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path,help='Folder for public Crossref and DataCite responses')
    main(parser.parse_args().cache)
