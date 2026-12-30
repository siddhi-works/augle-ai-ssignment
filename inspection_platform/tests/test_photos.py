"""Size, private data and damage of an uploaded file."""

import pytest

from assure.photos import LARGEST, BadPhotoError, read_photo
from tests.samples import chunk, exif, jpeg, png, segment


def test_the_size_is_the_one_of_the_upright_photo() -> None:
    assert (read_photo(png(120, 90)).width, read_photo(png(120, 90)).height) == (120, 90)
    for order in "<>":
        for turned in range(1, 9):
            photo = read_photo(jpeg(120, 90, exif(turned, order)))
            assert (photo.width, photo.height) == ((90, 120) if turned >= 5 else (120, 90))


def test_place_device_and_comments_are_removed_but_not_how_it_is_turned() -> None:
    private = exif(6) + segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0GPS") + segment(0xFE, b"GPS comment")
    photo = read_photo(
        jpeg(120, 90, private + segment(0xE2, b"ICC_PROFILE\0colours"), after=b"GPS hidden behind the end")
    )
    assert b"GPS" not in photo.content
    assert b"ICC_PROFILE" in photo.content
    assert photo.changes
    again = read_photo(photo.content)
    assert (again.width, again.height, again.content) == (90, 120, photo.content)
    assert b"GPS" not in read_photo(png(extra=chunk(b"tEXt", b"GPS") + chunk(b"eXIf", b"GPS"))).content


def test_a_photo_without_private_data_stays_byte_for_byte() -> None:
    for data in (png(), jpeg()):
        photo = read_photo(data)
        assert (photo.content, photo.changes) == (data, None)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"GIF89a" + b"\0" * 50,
        b"<svg onload=alert(1)>",
        png()[:-20],
        png().replace(b"IDAT", b"IDAX"),
        jpeg()[:-2],
        jpeg()[:30],
        b"\xff\xd8\xff",
        png(20, 80),
        jpeg(12_001, 80),
        jpeg(12_000, 12_000),
        b"\xff\xd8\xff" + b"\0" * LARGEST,
    ],
)
def test_other_files_are_refused_with_a_sentence(data: bytes) -> None:
    with pytest.raises(BadPhotoError, match=r"\.$"):
        read_photo(data)


def test_every_cut_of_a_file_is_an_answer_and_never_a_crash() -> None:
    for data in (png(), jpeg(before=exif(6))):
        for end in range(len(data)):
            with pytest.raises(BadPhotoError):
                read_photo(data[:end])
