"""Pre-compiled regular expressions shared across agents/dsh-impr modules."""

from __future__ import annotations

import re

# Rust identifiers, lifetimes, declarations, and comments
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
IDENT_WORD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
NON_STATIC_LIFETIME_RE = re.compile(r"'(?!static\b|_+\b)[A-Za-z_]\w*")
LIFETIME_ERROR_CODE_RE = re.compile(r"\b(?:E0491|E0195|E0106|E0495|E0621|E0312|E0759|E0803)\b")
RUST_PUB_ITEM_RE = re.compile(
    r"\bpub(?:\s*\([^)]*\))?\s+(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|type|const|static|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
RUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
RUST_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
SUSPECT_RPITIT_LINE_RE = re.compile(r"^-\s+([^\s:]+):(\d+)\s+\[suspect\]\s+\[(trait|fn)\]\s+(\S+)")
RS_TOML_FILE_REF_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:rs|toml))(?!::)")

# Cargo manifests, lockfiles, and compiler/libtest outputs
CARGO_PACKAGE_NAME_RE = re.compile(r'''\[package\][^\[]*?name\s*=\s*["']([^"']+)["']''', re.DOTALL)
CARGO_PACKAGE_SECTION_RE = re.compile(r"(?ms)^\[package\](.*?)(?:^\[|\Z)")
CARGO_NAME_FIELD_RE = re.compile(r'(?m)^name\s*=\s*["\']([^"\']+)["\']')
CARGO_PROC_MACRO_RE = re.compile(r"(?m)^\s*proc[-_]macro\s*=\s*true\b")
CARGO_LOCK_VERSION_RE = re.compile(r"(?m)^\s*version\s*=\s*(\d+)\s*$")
CARGO_PROGRESS_LINE_RE = re.compile(
    r"^\s*(?:Compiling|Checking|Downloading|Downloaded|Updating|Fresh|Locking)\s+"
)
LIBTEST_FAILED_TEST_RE = re.compile(r"^test (.+?) \.\.\. FAILED\s*$", re.MULTILINE)
LIBTEST_RESULT_SUMMARY_RE = re.compile(
    r"^test result: (?:ok|FAILED)\.\s+(\d+) passed;\s+(\d+) failed",
    re.MULTILINE,
)
LIBTEST_RUNNING_TESTS_RE = re.compile(r"^running (\d+) tests?\b", re.MULTILINE)
CARGO_TOOL_OUTPUT_BLOCK_RE = re.compile(r"(?m)^\[cargo_(?:check|test)[^\n]*\]:\s*\n(\{.*)")

# Unified diff headers
DIFF_GIT_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
DIFF_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
