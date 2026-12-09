"""Generate an RTC deployment envelope without changing trained tensors."""
import copy
import os
from pathlib import Path
import shutil
import tempfile
import yaml
from .artifacts import load_artifacts, make_contract
from .metadata import digest, write_json


def export_rtc_deployment(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    cfg, contract = load_artifacts(source)
    rtc = cfg['model']['action_dit_config'].get('training_time_rtc', {})
    if rtc.get('enabled') is not True:
        raise ValueError('RTC deployment requires a checkpoint trained with RTC')
    if destination.exists():
        raise FileExistsError(destination)
    cfg = copy.deepcopy(cfg)
    cfg['deployment_derivation'] = {'source_checkpoint_id': cfg['checkpoint_id'],
        'source_content_sha256': cfg['content_sha256'], 'source_contract_hash': contract['contract_hash'],
        'weights_changed': False, 'rtc_mode': 'training_time_hard_prefix'}
    cfg['checkpoint_id'] += '_rtc_backend'
    contract = make_contract(cfg['interface'], cfg['checkpoint_id'], inference_strategies=['standard', 'rtc'])
    cfg['contract_hash'] = contract['contract_hash']
    cfg['content_sha256'] = digest(cfg, ('content_sha256',))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=destination.name+'.tmp-') as tmp:
        root = Path(tmp)
        shutil.copytree(source/'params', root/'params', copy_function=shutil.copy2)
        write_json(root/'policy_contract.json', contract)
        (root/'train_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        load_artifacts(root)
        os.rename(root, destination)
    return destination
