"""pytest/스크립트가 repo 루트에서 `import pokerprobe` 하도록 경로 추가."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
