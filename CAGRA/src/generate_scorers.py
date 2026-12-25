"""Generate the same 96-D shared-header specialization used by the DEEP runners."""
import hashlib
import json
from pathlib import Path
import sys
source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
manifest = {}
for name in ('native_scorer.hpp', 'native_variable_scorer.hpp', 'native_search_scorer.hpp'):
    original = (source / name).read_bytes()
    body = (source / name).read_text(encoding='utf-8')
    # Scorers use the runtime dimension internally. Only the legacy CLI default differs.
    if name == 'native_scorer.hpp':
        default = 'default_dimension = 128;'
        if body.count(default) != 1:
            raise ValueError('Missing or ambiguous default_dimension in native_scorer.hpp')
        body = body.replace(default, 'default_dimension = 96;')
    (output / name).write_text(body, encoding='utf-8')
    manifest[name] = {'source_sha256': hashlib.sha256(original).hexdigest(),
                      'adapted_sha256': hashlib.sha256(body.encode()).hexdigest()}
(output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
