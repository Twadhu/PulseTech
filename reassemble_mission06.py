from pathlib import Path
import hashlib, json, zipfile
root=Path(__file__).resolve().parent
for name, entry in json.loads((root/'MISSION06_REASSEMBLY.json').read_text()).items():
    raw=b''.join((root/p['name']).read_bytes() for p in entry['parts'])
    assert len(raw)==entry['size'] and hashlib.sha256(raw).hexdigest()==entry['sha256'], 'checksum mismatch'
    target=root/name
    if target.exists() and target.read_bytes()!=raw: raise RuntimeError('Existing file differs: '+name)
    target.write_bytes(raw)
    with zipfile.ZipFile(target) as z: assert z.testzip() is None
    print('Verified:',name)
