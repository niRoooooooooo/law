"""
Number, money and date formatting in the style of the sample agreements.

- Money in sentences: "BDT 7,000.00/- (BDT Seven Thousand only)"
- Amount in words uses the Bangladeshi system (Thousand, Lakh, Crore):
  1,50,000 -> "One Lakh Fifty Thousand"; paisa are added when present.
- Rent chart cells: "50,000 BDT" (or "9.50 BDT" with paisa).
- Dates: "01st April 2025" in sentences, "01-04-2025" in the term and
  witness sentences.
"""

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

_ONES = [
    "", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
    "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen",
    "Sixteen", "Seventeen", "Eighteen", "Nineteen",
]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy",
         "Eighty", "Ninety"]

CRORE = 10_000_000
LAKH = 100_000

MAX_AMOUNT = Decimal("999999999999.99")   # just under 1,00,000 crore

_MONTHS = ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"]


def _below_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    # "Forty Two" (no hyphen), as written on Bangladeshi deeds and cheques
    return _TENS[tens] + (f" {_ONES[ones]}" if ones else "")


def _below_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_ONES[hundreds]} Hundred")
    if rest:
        parts.append(_below_hundred(rest))
    return " ".join(parts)


def number_to_words(n: int) -> str:
    """Whole number in words, Bangladeshi system ("Two Crore Fifty Lakh")."""
    if n < 0:
        raise ValueError("Negative numbers are not supported.")
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, CRORE)
    if crore:
        # Above 99 crore the crore count itself is spoken in words
        parts.append(f"{number_to_words(crore)} Crore")
    lakh, n = divmod(n, LAKH)
    if lakh:
        parts.append(f"{_below_hundred(lakh)} Lakh")
    thousand, n = divmod(n, 1000)
    if thousand:
        parts.append(f"{_below_hundred(thousand)} Thousand")
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def _to_decimal(value) -> Decimal:
    amount = value if isinstance(value, Decimal) else Decimal(str(value))
    amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if amount < 0 or amount > MAX_AMOUNT:
        raise ValueError("Amount out of range.")
    return amount


def amount_in_words(value) -> str:
    """'Seven Thousand' / 'Seven Thousand and Fifty Paisa' (no 'only')."""
    amount = _to_decimal(value)
    taka = int(amount)
    paisa = int((amount - taka) * 100)
    words = number_to_words(taka) if taka or not paisa else ""
    if paisa:
        paisa_words = f"{_below_hundred(paisa)} Paisa"
        words = f"{words} and {paisa_words}" if words else paisa_words
    return words


def group_digits(n: int) -> str:
    """Bangladeshi digit grouping: 150000 -> '1,50,000'."""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def format_number(value, decimals: bool = True) -> str:
    """'7,000.00' (decimals=True) or '7,000' / '9.50' (decimals only if paisa)."""
    amount = _to_decimal(value)
    taka = int(amount)
    paisa = int((amount - taka) * 100)
    text = group_digits(taka)
    if decimals or paisa:
        text += f".{paisa:02d}"
    return text


def money(value) -> str:
    """'BDT 7,000.00/- (BDT Seven Thousand only)'."""
    return f"BDT {format_number(value)}/- (BDT {amount_in_words(value)} only)"


def chart_money(value) -> str:
    """Rent chart cell: '50,000 BDT' / '9.50 BDT'."""
    return f"{format_number(value, decimals=False)} BDT"


def count_words(n: int) -> str:
    """'Twelve (12)' as used for terms; '(01)' style for single digits."""
    return f"{number_to_words(n)} ({n:02d})"


def ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def ordinal_day(day: int) -> str:
    """01st, 02nd, 03rd, 04th, 11th, 21st ... (two digits, as in the samples)."""
    return f"{day:02d}{ordinal_suffix(day)}"


def date_long(value: date) -> str:
    """'01st April 2025'."""
    return f"{ordinal_day(value.day)} {_MONTHS[value.month - 1]} {value.year}"


def date_short(value: date) -> str:
    """'01-04-2025'."""
    return value.strftime("%d-%m-%Y")


def page_label(n: int) -> str:
    """'Page/02'."""
    return f"Page/{n:02d}"
