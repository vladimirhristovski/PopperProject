import hashlib
import os
import threading

from popper_upgrade.answers.items import TABLES, default_items_dir, load_items
from popper_upgrade.answers.prompts import ROTATION_PERIOD, build_question

ACCURACY_PERCENT = 90
FAULT_ENV = "POPPER_FAULT"
ONE_LETTER_FAULT = "answers_one_letter"

_lock = threading.Lock()
_oracles = {}


def _oracle(items_dir):
    key = str(items_dir)
    with _lock:
        if key not in _oracles:
            try:
                items = load_items(items_dir)
            except FileNotFoundError:
                _oracles[key] = {}
            else:
                _oracles[key] = {
                    question["prompt"]: question["correct"]
                    for table in TABLES
                    for rotation in range(ROTATION_PERIOD)
                    for question in (build_question(table, item, rotation) for item in items[table])
                }
        return _oracles[key]


def stub_choice(served_model_id, prompt, letters, items_dir=None):
    letters = list(letters)
    if os.environ.get(FAULT_ENV) == ONE_LETTER_FAULT:
        return letters[0]
    digest = int(hashlib.sha256(f"{served_model_id}\n{prompt}".encode()).hexdigest()[:12], 16)
    correct = _oracle(items_dir or default_items_dir()).get(prompt)
    if correct in letters:
        if digest % 100 < ACCURACY_PERCENT:
            return correct
        others = [letter for letter in letters if letter != correct]
        return others[(digest // 100) % len(others)]
    return letters[(digest // 100) % len(letters)]
