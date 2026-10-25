"""Read-only checks of existing artifacts; standard library only, no training."""
from pathlib import Path
import array, ast, collections, csv, hashlib, io, json, math, struct, sys, zipfile
from datetime import datetime
from zoneinfo import ZoneInfo
root = Path(__file__).resolve().parent

def rows(source):
    return list(csv.DictReader(source))

def read_csv(name):
    with (root/'results'/name).open(newline='') as f:
        return rows(f)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

with zipfile.ZipFile(root.parent/'data/comp-90086-2026.zip') as z:
    assert z.testzip() is None, 'Data archive CRC failure'
    train = rows(io.TextIOWrapper(z.open('house_dataset/train.csv')))
    test = rows(io.TextIOWrapper(z.open('house_dataset/test.csv')))
    sample = rows(io.TextIOWrapper(z.open('house_dataset/sample_solution.csv')))
    for split, table, n in [('train', train, 8000), ('test', test, 3000)]:
        ids = [r['imageid'] for r in table]
        assert len(ids) == len(set(ids)) == n
        actual = {i.filename for i in z.infolist() if i.filename.startswith(f'house_dataset/{split}/') and not i.is_dir()}
        assert actual == {f'house_dataset/{split}/{i}' for i in ids}
    assert [r['imageid'] for r in sample] == [r['imageid'] for r in test]
assert all(math.isfinite(float(r['price'])) and float(r['price']) > 0 for r in train)
folds = read_csv('folds.csv')
assert [(r['imageid'], float(r['price'])) for r in folds] == [(r['imageid'], float(r['price'])) for r in train]
assert collections.Counter(r['fold'] for r in folds) == {str(i):1600 for i in range(5)}
groups = collections.defaultdict(set)
for r in folds:
    groups[r['duplicate_group']].add(r['fold'])
assert len(groups) == 7995 and all(len(v) == 1 for v in groups.values())
provisional_path = root/'results'/'folds_provisional.csv'
provisional_matches = None
if provisional_path.exists():
    provisional_matches = read_csv('folds_provisional.csv') == folds
    assert provisional_matches
inventory = read_csv('image_inventory.csv')
assert [(r['split'], r['imageid']) for r in inventory] == [('train',r['imageid']) for r in train] + [('test',r['imageid']) for r in test]
pairs = read_csv('duplicate_candidates.csv')
assert len(pairs) == 18
for p in pairs:
    for suffix in ['a','b']:
        r = inventory[int(p['index_'+suffix])]
        assert (r['split'],r['imageid']) == (p['split_'+suffix],p['image_'+suffix])
    if p['split_a'] == p['split_b'] == 'train':
        a,b = (folds[int(p['index_'+s])] for s in ['a','b'])
        assert a['duplicate_group'] == b['duplicate_group'] and a['fold'] == b['fold']
feature_info = {}
for split, table in [('train',folds),('test',test)]:
    assert [r['imageid'] for r in read_csv(f'resnet50_{split}_ids.csv')] == [r['imageid'] for r in table]
    p = root/'results'/f'resnet50_{split}.npy'
    with p.open('rb') as f:
        assert f.read(6) == b'\x93NUMPY'
        major, minor = f.read(2)
        size = struct.unpack('<H' if major == 1 else '<I', f.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(f.read(size).decode('latin1'))
        assert header['shape'] == (len(table),2048) and header['descr'] == '<f4' and not header['fortran_order']
        data = array.array('f'); data.frombytes(f.read())
        if sys.byteorder != 'little': data.byteswap()
        assert len(data) == len(table)*2048 and all(math.isfinite(v) for v in data)
    feature_info[split] = {'shape':list(header['shape']), 'dtype':header['descr'], 'finite':True, 'id_order_matches':True}
scores = {}
for name, summary in [('mean_baseline','audit_summary.json'),('ridge','ridge_summary.json')]:
    oof = read_csv(name+'_oof.csv')
    assert [(r['imageid'],r['fold'],r['price']) for r in oof] == [(r['imageid'],r['fold'],r['price']) for r in folds]
    assert all(math.isfinite(float(r['prediction'])) for r in oof)
    mse = math.fsum((float(r['price'])-float(r['prediction']))**2 for r in oof)/len(oof)
    saved = json.loads((root/'results'/summary).read_text())
    assert math.isclose(mse, saved['baseline_oof_mse' if name=='mean_baseline' else 'oof_mse'], abs_tol=1e-7)
    per_fold = read_csv('mean_baseline_folds.csv' if name=='mean_baseline' else 'ridge_fold_results.csv')
    for r in per_fold:
        held = [v for v in oof if v['fold'] == r['fold']]
        fmse = math.fsum((float(v['price'])-float(v['prediction']))**2 for v in held)/len(held)
        assert math.isclose(fmse,float(r['mse']),abs_tol=1e-7)
        if name == 'mean_baseline':
            mean = math.fsum(float(v['price']) for v in folds if v['fold'] != r['fold'])/6400
            assert all(math.isclose(float(v['prediction']),mean,abs_tol=1e-9) for v in held)
    scores[name] = mse
backup_matches = []
backup_path = root.parent/'backups/COMP90086_phase1_results.zip'
backup_status = 'not included; optional historical cross-check skipped'
if backup_path.exists():
    with zipfile.ZipFile(backup_path) as z:
        assert z.testzip() is None
        for info in z.infolist():
            if info.is_dir(): continue
            p = root.parent/info.filename
            if info.filename.startswith('house_project/results/'):
                assert sha(p) == hashlib.sha256(z.read(info)).hexdigest(), info.filename
                backup_matches.append(info.filename)
    backup_status = 'passed'
for p in root.glob('*.py'):
    compile(p.read_text(), str(p), 'exec')
result = {'check_date':datetime.now(ZoneInfo('Australia/Melbourne')).isoformat(),'data_archive_crc':'passed','backup_archive_check':backup_status,'provisional_folds_match':provisional_matches,'train_images':8000,'test_images':3000,'image_decode_check':'not repeated; prior audit records 11000 decoded, 0 corrupt','duplicate_candidates':len(pairs),'exact_pairs':sum(p['exact']=='True' for p in pairs),'cross_split_pairs':sum(p['split_a']!=p['split_b'] for p in pairs),'duplicate_groups':len(groups),'fold_counts':dict(collections.Counter(r['fold'] for r in folds)),'features':feature_info,'recomputed_oof_mse':scores,'improvement_percent':100*(1-scores['ridge']/scores['mean_baseline']),'backup_matching_files':backup_matches,'sample_solution_columns':list(sample[0]),'syntax_check':'passed','full_pipeline_execution':'not run by this read-only audit; see the separate MLP experiment verification','sha256':{str(p.relative_to(root.parent)):sha(p) for p in sorted(root.parent.rglob('*')) if p.is_file() and p.name != 'handover_verification.json' and not any(part.startswith('.venv') or part in {'.git','__pycache__','plot_cache'} for part in p.relative_to(root.parent).parts)}}
print(json.dumps(result,indent=2,ensure_ascii=False))
