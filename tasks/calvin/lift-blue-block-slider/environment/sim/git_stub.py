"""Stub for GitPython, which is not installed in this image. calvin_env asks it only for its own commit hash, which
it writes to a log line when the environment is built (calvin_env.utils.utils.get_git_commit_hash); this stub
answers with the pinned calvin_env commit and reports no modified files."""
COMMIT = "797142c588c21e76717268b7b430958dbd13bf48"


class _Commit:
    hexsha = COMMIT


class _Head:
    object = _Commit()


class _Index:
    def diff(self, other):
        return []


class Repo:
    def __init__(self, *args, **kwargs):
        self.head = _Head()
        self.index = _Index()
