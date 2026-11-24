"""Regenerate the test snapshots from the upstream Python stack.

    python tools/make_fixtures.py models/laya-multilingual

Writes test/*.rb.expected from Hugging Face `tokenizers`, laya-coreml's prompt
construction and tools/reference.py, so the Spinel port is checked against
the original implementation rather than against itself.
"""

import json
import sys
from pathlib import Path

from laya_coreml.prompt import PromptMixin
from laya_coreml.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from reference import Reference  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "test/fixtures"


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def main(model_dir):
    model_dir = Path(model_dir)
    tok = Tokenizer(model_dir / "tokenizer")

    strings = json.loads((FIX / "tokenizer_strings.json").read_text())
    lines = [" ".join(str(i) for i in tok(s)["input_ids"]) for s in strings]
    (ROOT / "test/tokenizer_test.rb.expected").write_text("\n".join(lines) + "\n")

    cases = json.loads((FIX / "cases.json").read_text())

    class Prep(PromptMixin):
        pass

    prep = Prep()
    prep.tok = tok
    prep.cfg = json.loads((model_dir / "rl_agent_config.json").read_text())
    lines = []
    for case in cases:
        items, _ = prep.prepare(case["state"], case["questions"])
        for qid, item in zip(case["questions"], items):
            lines.append("%s qtype=%d markers=%s" % (qid, item["qtype"], " ".join(map(str, item["markers"]))))
            lines.append(" ".join(map(str, item["ids"])))
    (ROOT / "test/prompt_test.rb.expected").write_text("\n".join(lines) + "\n")

    ref = Reference(model_dir)
    lines = []
    for case in cases:
        result = ref.predict(case["state"], case["questions"])
        for answer in result["answers"].values():
            logits = answer.pop("raw_logits")
            answer.pop("raw_act")
            answer["logits"] = [round(v, 5) for v in logits]
        lines.append(dumps(result))
    (ROOT / "test/agent_test.rb.expected").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
