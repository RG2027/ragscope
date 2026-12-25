from ragscope.evidence import DocumentIndex
from ragscope.types import Document

TEXT = """# Tea

Green tea steeps for 2 minutes.
Use water at 80 degrees. A pot holds 1.5 litres.

Serve it at once. Never add milk. Keep the box closed. It is good for 9 months.
"""
INDEX = DocumentIndex([Document("tea.md", TEXT)])


def test_quote_ignores_markup_and_line_breaks_but_not_words():
    place = INDEX.quote("steeps for 2 minutes. **Use** water")
    assert (place.source, place.start, place.end) == ("tea.md", 3, 9)
    assert INDEX.quote("steeps for 2 min") is None  # not a whole word
    assert INDEX.quote("...") is None


def test_search_finds_other_forms_of_the_words_in_the_shortest_passage():
    assert INDEX.search("Steep the green tea for 2 minutes.").text == "Green tea steeps for 2 minutes."
    two = INDEX.search("Green tea steeps for 2 minutes at 80 degrees.")
    assert two.text == "Green tea steeps for 2 minutes. Use water at 80 degrees."


def test_a_different_number_is_a_different_fact():
    assert INDEX.search("Use water at 80 degrees.") is not None
    assert INDEX.search("Use water at 9 degrees.") is None  # the number exists, but far away
    assert not INDEX.lacks("Use water at 9 degrees.")
    assert INDEX.lacks("Use water at 95 degrees.")  # this number is nowhere


def test_numbers_with_a_decimal_point_stay_whole():
    assert INDEX.search("A pot holds 1.5 litres.") is not None
    assert INDEX.unknown("A pot holds 15 litres of beer.") == ["15", "of", "beer"]


def test_passage_does_not_run_into_the_next_section():
    """`can` is only in the next section, but a text from two sections is not a useful quote."""
    text = """## Business customers

Offices get a business account. Business customers pay by invoice within 14 days.

## Deleting your account

You can delete your account under Settings.
"""
    found = DocumentIndex([Document("a.md", text)]).search(
        "Business customers can pay by invoice within 14 days."
    )
    assert found.text == "Business customers pay by invoice within 14 days."
