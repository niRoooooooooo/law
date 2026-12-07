"""
Drafting Agent ("Create agreement").

Agreements are produced from FIXED, reviewed Jinja2 text templates filled
by code (app/drafting/templates/). The model never writes the agreement:
AI is used only for the optional "Improve wording" button on a user's own
custom condition (app/drafting/improve.py), and its output is checked by
code before it is offered.

This package is independent of the review flow (Agents 1-3).
"""
