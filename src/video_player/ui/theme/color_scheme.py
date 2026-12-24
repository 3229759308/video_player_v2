"""Material Design 3 color tokens and Creeper-Qt curated theme packs (Light & Dark)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ColorScheme:
    """Complete Material Design 3 semantic color roles (inspired by creeper5820/creeper-qt)."""

    is_dark: bool
    primary: str
    on_primary: str
    primary_container: str
    on_primary_container: str
    secondary: str
    on_secondary: str
    secondary_container: str
    on_secondary_container: str
    tertiary: str
    on_tertiary: str
    tertiary_container: str
    on_tertiary_container: str
    background: str
    on_background: str
    surface: str
    surface_container_lowest: str
    surface_container_low: str
    surface_container: str
    surface_container_high: str
    surface_container_highest: str
    on_surface: str
    on_surface_variant: str
    outline: str
    outline_variant: str
    error: str
    on_error: str
    error_container: str
    on_error_container: str
    canvas_bg: str


@dataclass(frozen=True, slots=True)
class ThemePack:
    """Pair of Light & Dark MD3 color schemes for one curated Creeper-Qt palette."""

    pack_id: str
    display_name: str
    light: ColorScheme
    dark: ColorScheme


BLUE_MIKU_THEME = ThemePack(
    pack_id="blue_miku",
    display_name="Blue Miku 初音青",
    light=ColorScheme(
        is_dark=False,
        primary="#006A64",
        on_primary="#FFFFFF",
        primary_container="#93F2E8",
        on_primary_container="#00201E",
        secondary="#4A6360",
        on_secondary="#FFFFFF",
        secondary_container="#CCE8E4",
        on_secondary_container="#051F1D",
        tertiary="#46617A",
        on_tertiary="#FFFFFF",
        tertiary_container="#CDE5FF",
        on_tertiary_container="#001D32",
        background="#F4FBF9",
        on_background="#161D1C",
        surface="#F4FBF9",
        surface_container_lowest="#FFFFFF",
        surface_container_low="#EEF5F3",
        surface_container="#E8EFED",
        surface_container_high="#E3EAE8",
        surface_container_highest="#DDE4E2",
        on_surface="#161D1C",
        on_surface_variant="#3F4947",
        outline="#6F7977",
        outline_variant="#BEC9C6",
        error="#BA1A1A",
        on_error="#FFFFFF",
        error_container="#FFDAD6",
        on_error_container="#410002",
        canvas_bg="#141B1A",
    ),
    dark=ColorScheme(
        is_dark=True,
        primary="#5DD9D0",
        on_primary="#003734",
        primary_container="#00504B",
        on_primary_container="#93F2E8",
        secondary="#B0CCC8",
        on_secondary="#1C3532",
        secondary_container="#324B48",
        on_secondary_container="#CCE8E4",
        tertiary="#AEC9E6",
        on_tertiary="#16324A",
        tertiary_container="#2E4961",
        on_tertiary_container="#CDE5FF",
        background="#0E1514",
        on_background="#DDE4E2",
        surface="#0E1514",
        surface_container_lowest="#09100F",
        surface_container_low="#161D1C",
        surface_container="#1A2120",
        surface_container_high="#252B2A",
        surface_container_highest="#303635",
        on_surface="#DDE4E2",
        on_surface_variant="#BEC9C6",
        outline="#899391",
        outline_variant="#3F4947",
        error="#FFB4AB",
        on_error="#690005",
        error_container="#93000A",
        on_error_container="#FFDAD6",
        canvas_bg="#090E0E",
    ),
)

GREEN_THEME = ThemePack(
    pack_id="green",
    display_name="Forest Sage 翠绿",
    light=ColorScheme(
        is_dark=False,
        primary="#2E6A44",
        on_primary="#FFFFFF",
        primary_container="#B1F1C1",
        on_primary_container="#00210E",
        secondary="#4F6353",
        on_secondary="#FFFFFF",
        secondary_container="#D2E8D4",
        on_secondary_container="#0D1F13",
        tertiary="#3B6470",
        on_tertiary="#FFFFFF",
        tertiary_container="#BFE9F7",
        on_tertiary_container="#001F27",
        background="#F6FBF4",
        on_background="#181D18",
        surface="#F6FBF4",
        surface_container_lowest="#FFFFFF",
        surface_container_low="#F0F5EE",
        surface_container="#EAEFE8",
        surface_container_high="#E4EAE3",
        surface_container_highest="#DFE4DD",
        on_surface="#181D18",
        on_surface_variant="#414941",
        outline="#717971",
        outline_variant="#C1C9BF",
        error="#BA1A1A",
        on_error="#FFFFFF",
        error_container="#FFDAD6",
        on_error_container="#410002",
        canvas_bg="#141A15",
    ),
    dark=ColorScheme(
        is_dark=True,
        primary="#95D5A6",
        on_primary="#00391B",
        primary_container="#12512E",
        on_primary_container="#B1F1C1",
        secondary="#B6CCB8",
        on_secondary="#223527",
        secondary_container="#384B3C",
        on_secondary_container="#D2E8D4",
        tertiary="#A3CDDB",
        on_tertiary="#033640",
        tertiary_container="#214C57",
        on_tertiary_container="#BFE9F7",
        background="#101511",
        on_background="#DFE4DD",
        surface="#101511",
        surface_container_lowest="#0B0F0C",
        surface_container_low="#181D18",
        surface_container="#1C211C",
        surface_container_high="#262B26",
        surface_container_highest="#313631",
        on_surface="#DFE4DD",
        on_surface_variant="#C1C9BF",
        outline="#8B938A",
        outline_variant="#414941",
        error="#FFB4AB",
        on_error="#690005",
        error_container="#93000A",
        on_error_container="#FFDAD6",
        canvas_bg="#0A0E0B",
    ),
)

GOLDEN_HARVEST_THEME = ThemePack(
    pack_id="golden_harvest",
    display_name="Golden Harvest 琥珀金",
    light=ColorScheme(
        is_dark=False,
        primary="#795900",
        on_primary="#FFFFFF",
        primary_container="#FFDF9E",
        on_primary_container="#261A00",
        secondary="#6B5C3F",
        on_secondary="#FFFFFF",
        secondary_container="#F5E0BB",
        on_secondary_container="#241A04",
        tertiary="#4A6547",
        on_tertiary="#FFFFFF",
        tertiary_container="#CCEBC5",
        on_tertiary_container="#072109",
        background="#FFF8F0",
        on_background="#1F1B13",
        surface="#FFF8F0",
        surface_container_lowest="#FFFFFF",
        surface_container_low="#FAF2E7",
        surface_container="#F4ECE1",
        surface_container_high="#EFE7DC",
        surface_container_highest="#E9E1D6",
        on_surface="#1F1B13",
        on_surface_variant="#4D4639",
        outline="#7E7667",
        outline_variant="#D0C5B4",
        error="#BA1A1A",
        on_error="#FFFFFF",
        error_container="#FFDAD6",
        on_error_container="#410002",
        canvas_bg="#1B1711",
    ),
    dark=ColorScheme(
        is_dark=True,
        primary="#F2BF48",
        on_primary="#402D00",
        primary_container="#5B4200",
        on_primary_container="#FFDF9E",
        secondary="#D8C4A0",
        on_secondary="#3B2F15",
        secondary_container="#52452A",
        on_secondary_container="#F5E0BB",
        tertiary="#B0CFAA",
        on_tertiary="#1C361C",
        tertiary_container="#334D31",
        on_tertiary_container="#CCEBC5",
        background="#17130B",
        on_background="#E9E1D6",
        surface="#17130B",
        surface_container_lowest="#110E07",
        surface_container_low="#1F1B13",
        surface_container="#231F17",
        surface_container_high="#2E2921",
        surface_container_highest="#39342B",
        on_surface="#E9E1D6",
        on_surface_variant="#D0C5B4",
        outline="#999080",
        outline_variant="#4D4639",
        error="#FFB4AB",
        on_error="#690005",
        error_container="#93000A",
        on_error_container="#FFDAD6",
        canvas_bg="#100D08",
    ),
)

THEME_PACKS: dict[str, ThemePack] = {
    BLUE_MIKU_THEME.pack_id: BLUE_MIKU_THEME,
    GREEN_THEME.pack_id: GREEN_THEME,
    GOLDEN_HARVEST_THEME.pack_id: GOLDEN_HARVEST_THEME,
}
