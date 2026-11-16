"""Check CSV predictions/metrics against their original NDJSON serialization."""
import json
import math
from pathlib import Path

TEXT_FIELDS=('sample_id','strategy','prediction','reference','context_hash','prompt_hash','metrics_protocol')
NUMBER_FIELDS=('NativeScore','FactRecall_proxy','UnsupportedRate_proxy','Rep4','max_length','max_new_tokens','prefill_chunk_size')


def verify_csv_ndjson(csv_path,rows):
    path=Path(csv_path).with_suffix('.json')
    if not path.exists():return ['missing_original_ndjson']
    original={};issues=[]
    try:
        for line in path.read_text().splitlines():
            record=json.loads(line)
            if '_headroom_meta' in record:continue
            key=(record.get('sample_id'),record.get('strategy'))
            if key in original:issues.append('duplicate_ndjson_record')
            original[key]=record
    except (ValueError,TypeError):return ['malformed_original_ndjson']
    seen=set()
    for row in rows:
        key=(row.get('sample_id'),row.get('strategy'));seen.add(key)
        record=original.get(key)
        if record is None:issues.append('missing_ndjson_record');continue
        for field in TEXT_FIELDS:
            if str(row.get(field,''))!=str(record.get(field,'')):
                issues.append('csv_ndjson_mismatch:'+field)
        for field in NUMBER_FIELDS:
            try:a=float(row[field]);b=float(record[field])
            except (KeyError,TypeError,ValueError):issues.append('invalid_numeric_field:'+field);continue
            if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12):
                issues.append('csv_ndjson_mismatch:'+field)
    if seen!=set(original):issues.append('csv_ndjson_record_set_mismatch')
    return sorted(set(issues))
