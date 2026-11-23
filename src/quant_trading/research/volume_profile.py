"""Deterministic volume profiles expressed in integer price ticks."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

PROFILE_METHOD = "ohlcv_uniform_range_v1"
AREA_METHOD = "value_area_expansion_v1"


@dataclass(frozen=True)
class VolumeProfile:
    histogram: dict[int, int]
    poc: int
    vah: int
    val: int
    volume: int
    included_volume: int

    @property
    def coverage(self):
        return Fraction(self.included_volume, self.volume)


def price_ticks(price, tick="0.25"):
    value = Decimal(str(price)) / Decimal(str(tick))
    if not value.is_finite() or value != value.to_integral_value():
        raise ValueError(f"Unaligned price: {price}")
    return int(value)


def uniform_histogram(bars, tick="0.25"):
    """Allocate integer remainder to the lowest ticks first."""
    histogram = Counter()
    for low, high, volume in bars[["low", "high", "volume"]].itertuples(index=False, name=None):
        lower, upper = price_ticks(low, tick), price_ticks(high, tick)
        if upper < lower or volume < 0 or int(volume) != volume:
            raise ValueError("Invalid OHLCV range or volume")
        share, remainder = divmod(int(volume), upper - lower + 1)
        for level in range(lower, upper + 1):
            histogram[level] += share + int(level - lower < remainder)
    return dict(histogram)


def expand_value_area(histogram, fraction=Fraction(7, 10)):
    """Expand from POC using adjacent tick volumes, lower tick first on ties."""
    total = sum(histogram.values())
    if total <= 0 or any(value < 0 or int(value) != value for value in histogram.values()):
        raise ValueError("A volume profile requires positive total and non-negative integer volumes")
    if not 0 < fraction <= 1:
        raise ValueError("Value-area fraction must be in (0, 1]")
    bottom, top = min(histogram), max(histogram)
    poc = min(histogram, key=lambda level: (-histogram[level], abs(2 * level - top - bottom), level))
    low = high = poc
    included = histogram[poc]
    while included < fraction * total:
        below = histogram.get(low - 1, 0) if low > bottom else -1
        above = histogram.get(high + 1, 0) if high < top else -1
        if below >= above:
            low -= 1
            included += below
        else:
            high += 1
            included += above
    return VolumeProfile(dict(sorted(histogram.items())), poc, high, low, total, included)


def build_profile(bars, *, tick="0.25", histogram_method=uniform_histogram):
    """Use a replaceable histogram builder and the common value-area algorithm."""
    return expand_value_area(histogram_method(bars, tick))
