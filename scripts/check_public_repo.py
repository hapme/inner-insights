"""Audit staged Git content before making a source-only public commit.

Optionally supply an ignored JSON array of private strings via --deny-file.
Only offending filenames are printed, never private terms or credentials.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(['git',*args])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deny-file',type=Path)
    args=parser.parse_args()
    denied=json.loads(args.deny_file.read_text(encoding='utf-8')) if args.deny_file else []
    denied=[term.casefold() for term in denied if len(term)>=4]
    paths=[name.decode('utf-8') for name in git('ls-files','-z').split(b'\0') if name]
    failures=[]
    private_roots={'data','backups','output','logs','tmp','.venv'}
    private_extensions={'.pdf','.epub','.dump','.sqlite','.azw3'}
    for name in paths:
        path=Path(name)
        content=git('show',':'+name)
        text=content.decode('utf-8',errors='replace').casefold()
        if (path.parts[0] in private_roots or path.suffix.lower() in private_extensions
                or (path.name.startswith('.env') and path.name!='.env.example')
                or any(term in text or term in name.casefold() for term in denied)):
            failures.append(name)
    if failures:
        print('Public repository audit failed for: '+', '.join(failures))
        return 1
    print(f'Public repository audit passed: {len(paths)} staged source files; no forbidden data or supplied private strings.')
    return 0


if __name__=='__main__':sys.exit(main())
