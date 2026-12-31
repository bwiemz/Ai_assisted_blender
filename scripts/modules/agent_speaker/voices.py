# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The voices there are (stdlib only): each speaks its own language, and the English ones some others too."""

from __future__ import annotations

__all__ = ("GREETINGS", "LANGUAGES", "VOICES", "Voice", "speaks")

from dataclasses import dataclass


@dataclass(frozen=True)
class Voice:
    """A voice: its ``name``, whether it is a ``woman``'s, how it sounds, and the language it is at home in."""

    name: str
    woman: bool
    sounds: str
    language: str

    @property
    def key(self) -> str:
        """What the model's files call it."""
        return self.name.lower()


#: The languages, by their codes.
LANGUAGES: dict[str, str] = {
    "en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish",
    "ru": "Russian", "tr": "Turkish", "hi": "Hindi", "ko": "Korean", "sw": "Swahili",
}
#: What a voice says to let itself be heard.
GREETINGS: dict[str, str] = {
    "en": "Hello! My name is {}, and this is how I sound.",
    "de": "Hallo! Ich heiße {}, und so klinge ich.",
    "es": "¡Hola! Me llamo {}, y así sueno.",
    "fr": "Bonjour ! Je m'appelle {}, et voici ma voix.",
    "it": "Ciao! Mi chiamo {}, e questa è la mia voce.",
    "pt": "Olá! Meu nome é {}, e esta é a minha voz.",
    "nl": "Hallo! Ik heet {}, en zo klink ik.",
    "sv": "Hej! Jag heter {}, och så här låter jag.",
    "da": "Hej! Jeg hedder {}, og sådan lyder jeg.",
    "fi": "Hei! Nimeni on {}, ja tältä minä kuulostan.",
    "ru": "Здравствуйте! Меня зовут {}, и вот так я звучу.",
    "tr": "Merhaba! Benim adım {}, sesim de böyle.",
    "hi": "नमस्ते! मेरा नाम {} है, और यह मेरी आवाज़ है।",
    "ko": "안녕하세요! 제 이름은 {}이고, 제 목소리는 이렇습니다.",
    "sw": "Habari! Jina langu ni {}, na hii ndiyo sauti yangu.",
}
#: The languages the English voices speak besides.
_TOO = ("de", "es", "it", "pt", "ru")
#: Those that do not.
_ONLY = ("Max", "Danny")

#: The voices, by their names.
VOICES: dict[str, Voice] = {voice.name: voice for voice in (
    Voice("Eleanor", True, "grave, as a historian", "en"),
    Voice("Martha", True, "weathered, as a reporter", "en"),
    Voice("Serena", True, "gentle", "en"),
    Voice("Iris", True, "hushed", "en"),
    Voice("Grace", True, "soothing", "en"),
    Voice("Edith", True, "soft and old", "en"),
    Voice("Diana", True, "stern", "en"),
    Voice("Otis", False, "deep and rough", "en"),
    Voice("Vincent", False, "hushed", "en"),
    Voice("Max", False, "lively", "en"),
    Voice("Danny", False, "cheerful", "en"),
    Voice("Lena", True, "", "de"),
    Voice("Greta", True, "", "de"),
    Voice("Jonas", False, "", "de"),
    Voice("Felix", False, "", "de"),
    Voice("Lucia", True, "", "es"),
    Voice("Carmen", True, "", "es"),
    Voice("Javier", False, "", "es"),
    Voice("Diego", False, "", "es"),
    Voice("Camille", True, "", "fr"),
    Voice("Chloe", True, "", "fr"),
    Voice("Manon", True, "", "fr"),
    Voice("Louis", False, "", "fr"),
    Voice("Antoine", False, "", "fr"),
    Voice("Julien", False, "", "fr"),
    Voice("Mathis", False, "", "fr"),
    Voice("Etienne", False, "", "fr"),
    Voice("Giulia", True, "", "it"),
    Voice("Chiara", True, "", "it"),
    Voice("Marco", False, "", "it"),
    Voice("Luca", False, "", "it"),
    Voice("Beatriz", True, "", "pt"),
    Voice("Camila", True, "", "pt"),
    Voice("Rafael", False, "", "pt"),
    Voice("Thiago", False, "", "pt"),
    Voice("Sanne", True, "", "nl"),
    Voice("Fenna", True, "", "nl"),
    Voice("Daan", False, "", "nl"),
    Voice("Bram", False, "", "nl"),
    Voice("Joris", False, "", "nl"),
    Voice("Astrid", True, "", "sv"),
    Voice("Elsa", True, "", "sv"),
    Voice("Oskar", False, "", "sv"),
    Voice("Freja", True, "", "da"),
    Voice("Mads", False, "", "da"),
    Voice("Rasmus", False, "", "da"),
    Voice("Aino", True, "", "fi"),
    Voice("Helmi", True, "", "fi"),
    Voice("Eero", False, "", "fi"),
    Voice("Juho", False, "", "fi"),
    Voice("Ville", False, "", "fi"),
    Voice("Anastasia", True, "", "ru"),
    Voice("Natasha", True, "", "ru"),
    Voice("Dmitri", False, "", "ru"),
    Voice("Ivan", False, "", "ru"),
    Voice("Elif", True, "", "tr"),
    Voice("Zeynep", True, "", "tr"),
    Voice("Priya", True, "", "hi"),
    Voice("Ananya", True, "", "hi"),
    Voice("Arjun", False, "", "hi"),
    Voice("Vikram", False, "", "hi"),
    Voice("Seoyeon", True, "", "ko"),
    Voice("Minjun", False, "", "ko"),
    Voice("Jihoon", False, "", "ko"),
    Voice("Zawadi", True, "", "sw"),
    Voice("Neema", True, "", "sw"),
    Voice("Baraka", False, "", "sw"),
    Voice("Juma", False, "", "sw"),
)}


def speaks(voice: Voice, language: str) -> bool:
    """Whether a voice speaks a language."""
    return voice.language == language or (voice.language == "en" and voice.name not in _ONLY and language in _TOO)
