"""Privacy tests for the public repository's own source.

1. The public self-test's leak-detection patterns (PRIVATE_TEXT in test_interface_gate_spec.py) must
   be exactly the approved generic patterns listed below. Any other pattern, in any regex form, fails,
   so personal identifiers (names, usernames, account names) can never be written into the public
   source as patterns. Removing an approved pattern also fails, so the checks cannot be weakened.
   To change PRIVATE_TEXT, change APPROVED_PRIVATE_TEXT here in the same reviewed edit.
2. Optional out-of-band scan: set VG_PRIVATE_TERMS to a comma-separated list of private terms
   (names, usernames) in your local shell. Every text file in the repository is then checked for
   those terms, case-insensitively. The terms themselves are never stored in the repository.
   Without the variable, this scan is skipped.

Standard library only."""
import os
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import test_interface_gate_spec as spec_test           # noqa: E402

# The only patterns PRIVATE_TEXT may contain: generic paths and emails, plus project vocabulary.
APPROVED_PRIVATE_TEXT = frozenset({
    # planning metadata and decision labels (project vocabulary)
    r"(?i)workstreams", r"(?i)handoffs", r"(?i)bible", r"v0\.\d", "§", r"\bFZ-\d", r"\bPV-\d",
    r"(?i)claude", r"(?i)planning", r"(?i)\bstage [abc]\b", r"\bD1c\b", r"\bA3\b",
    # generic personal data: local drive paths, home folders, email addresses
    r"[A-Za-z]:\\", r"/Users/", r"/home/", r"@[A-Za-z0-9-]+\.",
})
# Literal words the approved patterns may spell out: project vocabulary only, never personal identifiers.
PROJECT_VOCABULARY = {"workstreams", "handoffs", "bible", "claude", "planning", "stage", "fz", "pv", "v0", "d1c", "a3"}
GENERIC_PATH_WORDS = {"users", "home"}
LITERAL_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]+")

# Fictional placeholders only, written in several regex forms: none of these may ever be accepted.
UNAPPROVED_EXAMPLES = [r"(?i)placeholder-person",
                       r"(?i)\b(?:placeholder-person|placeholder-account)\b",
                       r"(?i)placeholder[-_]account",
                       r"placeholder\.person",
                       r"(?i)(placeholder-person)"]

TEXT_SUFFIXES = {".py", ".json", ".csv", ".md", ".txt", ".gitignore", ".gitattributes", ".example", ".gitkeep"}
SKIP_DIRS = {".git", "__pycache__", ".venv"}


def private_text_violations(patterns):
    """Return the patterns that are not on the approved list (in their original order)."""
    return [p for p in patterns if p not in APPROVED_PRIVATE_TEXT]


def missing_approved_patterns(patterns):
    """Return the approved patterns that are absent from `patterns` (sorted)."""
    return sorted(APPROVED_PRIVATE_TEXT - set(patterns))


def public_text_files():
    for p in sorted(REPO.rglob("*")):
        if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(REPO).parts) \
                and (p.suffix in TEXT_SUFFIXES or p.name in TEXT_SUFFIXES or p.name == "requirements.txt"):
            yield p


class PublicPrivacyTest(unittest.TestCase):

    def test_self_test_private_text_patterns_contain_no_personal_identifier_lists(self):
        self.assertEqual(private_text_violations(spec_test.PRIVATE_TEXT), [],
                         "PRIVATE_TEXT holds patterns that are not approved (personal identifiers must not be stored here)")

    def test_adding_an_unapproved_identifier_pattern_is_detected_in_any_regex_form(self):
        for extra in UNAPPROVED_EXAMPLES:
            with self.subTest(pattern=extra):
                self.assertEqual(private_text_violations(spec_test.PRIVATE_TEXT + [extra]), [extra])

    def test_self_test_keeps_every_approved_pattern(self):
        self.assertEqual(missing_approved_patterns(spec_test.PRIVATE_TEXT), [])
        self.assertEqual(missing_approved_patterns(spec_test.PRIVATE_TEXT[1:]), [spec_test.PRIVATE_TEXT[0]])

    def test_approved_patterns_spell_out_only_project_vocabulary(self):
        for pattern in APPROVED_PRIVATE_TEXT:
            core = re.sub(r"\(\?[a-z]+\)|\\[a-zA-Z]|\[[^\]]*\]", " ", pattern)   # drop flags, \b \d, [...]
            words = {w.lower() for w in LITERAL_WORD.findall(core)}
            self.assertEqual(sorted(words - PROJECT_VOCABULARY - GENERIC_PATH_WORDS), [], f"approved pattern {pattern!r}")

    def test_self_test_keeps_generic_privacy_checks(self):
        must_flag = {"drive-letter path": "C:\\data\\x.csv", "/Users/ path": "/Users/someone/x",
                     "/home/ path": "/home/someone/x", "email address": "someone@example.org",
                     "planning metadata": "see the project bible", "frozen-decision label": "FZ-3"}
        for what, sample in must_flag.items():
            self.assertTrue(any(re.search(p, sample) for p in spec_test.PRIVATE_TEXT), f"{what} is no longer flagged")

    def test_public_files_contain_no_locally_supplied_private_terms(self):
        terms = [t.strip() for t in os.environ.get("VG_PRIVATE_TERMS", "").split(",") if t.strip()]
        if not terms:
            self.skipTest("VG_PRIVATE_TERMS is not set; out-of-band private-term scan not run")
        hits = []
        for p in public_text_files():
            text = p.read_bytes().decode("utf-8", errors="replace").casefold()
            hits += [f"{p.relative_to(REPO).as_posix()}: term #{i + 1}" for i, t in enumerate(terms) if t.casefold() in text]
        self.assertEqual(hits, [], "private terms found in public files")


if __name__ == "__main__":
    unittest.main()
