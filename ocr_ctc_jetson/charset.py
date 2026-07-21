# -*- coding: utf-8 -*-

CHARACTERS = "0123456789-+.:"
BLANK_INDEX = 0

CHAR_TO_INDEX = {
    character: index + 1
    for index, character in enumerate(CHARACTERS)
}
INDEX_TO_CHAR = {
    index + 1: character
    for index, character in enumerate(CHARACTERS)
}


def num_classes():
    return len(CHARACTERS) + 1


def encode_text(text):
    output = []
    for character in str(text).strip():
        if character not in CHAR_TO_INDEX:
            raise ValueError(
                "Unsupported character {!r}. Allowed: {}".format(
                    character,
                    CHARACTERS,
                )
            )
        output.append(CHAR_TO_INDEX[character])
    return output


def decode_indices(indices):
    output = []
    previous = None

    for value in indices:
        value = int(value)
        if value != BLANK_INDEX and value != previous:
            output.append(INDEX_TO_CHAR[value])
        previous = value

    return "".join(output)
