"""Repository tests: no confidential information and no data in the versioned files.

Always run (they only need the git checkout).
"""
import getpass
import os
import re
import subprocess

import pytest

# Patterns that must never appear in a versioned file. The user name and the home directory of the
# person running the tests are read at runtime, so that no personal value is written in this file.
FORBIDDEN = {
    'absolute home path': re.compile(r'/(?:home|homefs|storage/homefs|Users)/[A-Za-z0-9_.-]+/'),
    'home directory': re.compile(re.escape(os.path.expanduser('~'))),
    'user name': re.compile(r'\b' + re.escape(getpass.getuser()) + r'\b'),
    'Hugging Face token': re.compile(r'hf_[A-Za-z0-9]{20,}'),
    'e-mail address': re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),
}
# e-mail-like strings that are not personal addresses
ALLOWED_EMAILS = set()

# Folders whose content is local only: only their .gitkeep may be versioned
LOCAL_ONLY = ('data/', 'generated_data/', 'manuscript/', 'logs/')


def tracked_files(repo_root):
    out = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
                         cwd=repo_root, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def test_no_confidential_information(repo_root):
    hits = []
    for rel in tracked_files(repo_root):
        path = repo_root / rel
        if not path.is_file() or path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            continue
        text = path.read_text(errors='ignore')
        for label, pattern in FORBIDDEN.items():
            for m in pattern.finditer(text):
                if label == 'e-mail address' and m.group(0) in ALLOWED_EMAILS:
                    continue
                hits.append(f'{rel}: {label}: {m.group(0)}')
    assert not hits, 'confidential information in versioned files:\n' + '\n'.join(hits)


def test_local_only_folders_are_not_versioned(repo_root):
    leaked = [f for f in tracked_files(repo_root)
              if f.startswith(LOCAL_ONLY) and not f.endswith('.gitkeep')]
    assert not leaked, 'data or manuscript files would be versioned:\n' + '\n'.join(leaked)


@pytest.mark.parametrize('rel', ['data/.gitkeep', 'generated_data/.gitkeep', 'manuscript/.gitkeep', 'logs/.gitkeep'])
def test_folder_structure_kept(repo_root, rel):
    assert (repo_root / rel).exists()


def test_no_data_document_or_binary_files_versioned(repo_root):
    """No data table, figure, document or model file is versioned (they are produced by the pipeline)."""
    bad = [f for f in tracked_files(repo_root)
           if f.lower().endswith(('.csv', '.tsv', '.xlsx', '.png', '.pdf', '.docx', '.npy', '.pkl', '.safetensors'))]
    assert not bad, bad


def test_personal_settings_empty_in_config(repo_root):
    """The SLURM account, e-mail and Hugging Face token of config.yml stay empty in the repository."""
    yaml = pytest.importorskip('yaml')
    cfg = yaml.safe_load((repo_root / 'config.yml').read_text())
    assert cfg['slurm'] == {'account': '', 'mail_user': ''}
    assert cfg['huggingface'] == {'token': ''}
