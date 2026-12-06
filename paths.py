"""Portable runtime paths without modifying saved checkpoint/provenance bytes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def relative_path(value):
    path = Path(value)
    if path.is_absolute():
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            pass
    return str(path)


def resolve_path(value, run=None):
    path = Path(value).expanduser()
    if not path.is_absolute():
        return ROOT / path
    if run is not None:
        run = Path(run).resolve()
        for name in ('relocation.json', 'run_paths.json'):
            metadata = run / name
            if not metadata.is_file():
                continue
            saved = json.loads(metadata.read_text())
            for key, destination in (
                ('source_run_root', run),
                ('source_data_root', ROOT / saved.get('local_data_root', 'data/complete_HMC_QU')),
                ('source_project_root', ROOT),
            ):
                original = saved.get(key)
                if not original:
                    continue
                try:
                    suffix = path.relative_to(original)
                except ValueError:
                    continue
                # Original pipeline code lived in a folder containing a space.
                if key == 'source_project_root' and suffix.parts[:1] == ('complete pipeline',):
                    suffix = Path(*suffix.parts[1:])
                return destination / suffix
    return path


def stored_config(config):
    result = dict(config)
    for key in ('data_root', 'split_csv', 'output_root'):
        result[key] = relative_path(result[key])
    return result


def stored_catalog(catalog):
    return {view: {sid: dict(item, video=relative_path(item['video']),
                             annotation=relative_path(item['annotation']))
                   for sid, item in subjects.items()} for view, subjects in catalog.items()}


def load_catalog(run):
    run = Path(run)
    saved = json.loads((run / 'input_catalog.json').read_text())
    result = {}
    for view, subjects in saved.items():
        # A recorded source frame 0 unambiguously identifies zero-based legacy labels.
        inferred_base = 0 if any(item.get('source_start') == 0 for item in subjects.values()) else 1
        result[view] = {sid: dict(item, video=str(resolve_path(item['video'], run)),
            annotation=str(resolve_path(item['annotation'], run)),
            source_index_base=item.get('source_index_base', inferred_base)) for sid, item in subjects.items()}
    return result


def run_path_metadata(output, config):
    return dict(format='complete_pipeline_clean_v1', source_project_root=str(ROOT),
                source_run_root=str(Path(output).resolve()), source_data_root=config['data_root'],
                local_data_root=relative_path(config['data_root']))
