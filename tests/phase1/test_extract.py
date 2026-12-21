from scripts.extract_attention import build_context_token_mask, build_prompt


class CharacterTokenizer:
    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(map(chr, ids))


def test_middle_truncation_and_mask():
    sample = {"dataset": "qmsum", "context": "abcdefghij", "input": "What was discussed?"}
    original, start, end = build_prompt(sample)
    # Reserve five characters of context, plus one special token.
    max_length = len(original) - (end - start) + 5 + 1
    prompt, start, end = build_prompt(sample, CharacterTokenizer(), max_length, "middle")
    assert prompt[start:end] == "abhij"
    assert sample["input"] in prompt[end:]
    offsets = [(0, 0), (0, start), (start - 1, start + 1), (start + 1, end), (end, len(prompt))]
    assert build_context_token_mask(offsets, start, end).tolist() == [False, False, True, True, False]
