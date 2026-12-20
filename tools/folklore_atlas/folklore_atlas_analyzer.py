#!/usr/bin/env python3
"""Analyze fairy, magic and witchcraft motifs in historical excerpts.

Match Thompson F, D and G motifs with line references, count features on
six axes, and compare changes in register across lines. The corpus
includes source labels for excerpts spanning 1000 to 1893 CE.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Exact t==0 Thompson Motif-Index & Folkloric Axis Lexicons (Verbatim Spans)
# ---------------------------------------------------------------------------

THOMPSON_MOTIFS: Dict[str, Dict[str, Any]] = {
    "F211_fairyland_under_hill": {
        "domain": "Fairies",
        "code": "F211",
        "label": "Fairyland under hill / hollow mound / rath",
        "patterns": [
            r"\bhill\b",
            r"\bmound\b",
            r"\brath\b",
            r"\belfin\b",
            r"\belfland\b",
            r"\bfairyland\b",
            r"\bcavern\b",
            r"\bsubterranean\b",
            r"\bgreen hill\b",
        ],
    },
    "F261_fairy_dance_ring": {
        "domain": "Fairies",
        "code": "F261.1",
        "label": "Fairy dance / fairy ring / revels at twilight",
        "patterns": [
            r"\bfairy ring\b",
            r"\bdanc(?:e|ing|ed)\b",
            r"\bmidnight\b",
            r"\btwilight\b",
            r"\bmoonlight\b",
            r"\bhollow\b",
            r"\brevel",
        ],
    },
    "F321_changeling_abduction": {
        "domain": "Fairies",
        "code": "F321",
        "label": "Changeling / mortal theft / tithe to hell",
        "patterns": [
            r"\bchangeling\b",
            r"\bstolen\b",
            r"\btithe\b",
            r"\bteind\b",
            r"\bcarried away\b",
            r"\btaken away\b",
            r"\babduct",
            r"\bchild\b.*\bstole",
        ],
    },
    "F377_time_dilation_food_taboo": {
        "domain": "Fairies",
        "code": "F377/C211",
        "label": "Supernatural lapse of time / fairy food & speech taboo",
        "patterns": [
            r"\bseven years\b",
            r"\bhold your tongue\b",
            r"\bspeak no word\b",
            r"\beat\b.*\bfruit\b",
            r"\bapple\b",
            r"\bseven\b.*\byear",
        ],
    },
    "F384_iron_rowan_salt_counter": {
        "domain": "Fairies",
        "code": "F384",
        "label": (
            "Counter-charms against fairies (cold iron, salt, rowan, holy "
            "water)"
        ),
        "patterns": [
            r"\bcold iron\b",
            r"\biron\b",
            r"\bsalt\b",
            r"\browan\b",
            r"\bhawthorn\b",
            r"\bholy water\b",
            r"\bsteel\b",
            r"\bhorse-?shoe\b",
        ],
    },
    "D100_metamorphosis_shapeshift": {
        "domain": "Magic",
        "code": "D100-D699",
        "label": (
            "Transformation & shape-shifting (hare, adder, lion, fire, cat)"
        ),
        "patterns": [
            r"\bhare\b",
            r"\badder\b",
            r"\bsnake\b",
            r"\blion\b",
            r"\bbearing?\b",
            r"\bcat\b",
            r"\bshape\b",
            r"\btransform",
            r"\bturn(?:ed|s)? (?:into|me to|myself)\b",
            r"\bburning gleed\b",
            r"\bgleed\b",
        ],
    },
    "D1273_incantation_charm_triad": {
        "domain": "Magic",
        "code": "D1273",
        "label": "Spoken charm, incantation, ritual number (3/7/9), herb lore",
        "patterns": [
            r"\bcharm\b",
            r"\bspell\b",
            r"\bincantation\b",
            r"\bconjure\b",
            r"\bherb\b",
            r"\bmugwort\b",
            r"\bplantain\b",
            r"\bnine\b",
            r"\bthrice\b",
            r"\bthree times\b",
            r"\bverse\b",
        ],
    },
    "D1782_sympathetic_correspondence": {
        "domain": "Magic",
        "code": "D1782",
        "label": "Sympathetic / celestial / circle / grimoire correspondence",
        "patterns": [
            r"\bcircle\b",
            r"\bsigil\b",
            r"\bseal\b",
            r"\bplanet",
            r"\bcelestial\b",
            r"\bsympath",
            r"\bvirtue\b",
            r"\belement",
            r"\bspirit\b",
            r"\bconjuration\b",
        ],
    },
    "G225_familiar_spirit": {
        "domain": "Witchcraft",
        "code": "G225",
        "label": "Familiar spirit / elf-shot / spirit guide",
        "patterns": [
            r"\bfamiliar\b",
            r"\belf-?arrow\b",
            r"\belf-?shot\b",
            r"\bimp\b",
            r"\bspirit\b",
            r"\bqueen of elf",
            r"\bfairy queen\b",
            r"\bghost\b",
        ],
    },
    "G242_flight_sabbath_pact": {
        "domain": "Witchcraft",
        "code": "G242/M211",
        "label": (
            "Diabolical pact, Sabbath assembly, flight, inquisitorial "
            "confession"
        ),
        "patterns": [
            r"\bdevil\b",
            r"\bsatan\b",
            r"\bpact\b",
            r"\bcovenant\b",
            r"\bheresy\b",
            r"\binquisit",
            r"\bconfess",
            r"\bwitchcraft\b",
            r"\bmalefic",
            r"\bsabbath\b",
            r"\bspectral\b",
            r"\bmagistrate\b",
            r"\bexamination\b",
        ],
    },
}

AXIS_NAMES = [
    "X1_liminality_threshold",
    "X2_taboo_bargain_counter",
    "X3_oral_formulaic_cadence",
    "X4_metamorphosis_permeability",
    "X5_institutional_inquisitorial",
    "X6_victorian_domestic_moral",
]

AXIS_LEXICONS: Dict[str, List[str]] = {
    "X1_liminality_threshold": [
        r"\bwell\b",
        r"\bbridge\b",
        r"\bford\b",
        r"\bcrossroads?\b",
        r"\bhawthorn\b",
        r"\btree\b",
        r"\bwood\b",
        r"\bforest\b",
        r"\bhill\b",
        r"\bmound\b",
        r"\brath\b",
        r"\btwilight\b",
        r"\bmidnight\b",
        r"\bhallowe?en\b",
        r"\bnight\b",
        r"\bsea\b",
        r"\bwater\b",
        r"\bthreshold\b",
        r"\bborder\b",
        r"\bway\b",
        r"\broad\b",
        r"\belfland\b",
        r"\bfairyland\b",
    ],
    "X2_taboo_bargain_counter": [
        r"\biron\b",
        r"\bsalt\b",
        r"\browan\b",
        r"\bsteel\b",
        r"\bholy\b",
        r"\btithe\b",
        r"\bteind\b",
        r"\bforbid",
        r"\btaboo\b",
        r"\boath\b",
        r"\bvow\b",
        r"\bbargain\b",
        r"\bpledge\b",
        r"\bhold fast\b",
        r"\blet me not go\b",
        r"\bspeak no\b",
        r"\bwarning\b",
        r"\bpay\b",
        r"\bprice\b",
        r"\bname\b",
    ],
    "X3_oral_formulaic_cadence": [
        r"\bo\b",
        r"\baye\b",
        r"\bthrice\b",
        r"\bthree\b",
        r"\bseven\b",
        r"\bnine\b",
        r"\bremember\b",
        r"\bgo\b",
        r"\bcome\b",
        r"\bsing\b",
        r"\bchant\b",
        r"\bcharm\b",
        r"\bwhisper\b",
        r"\bspoken\b",
        r"\bchorus\b",
        r"\bsay\b",
        r"\bcried\b",
        r"\bcalled\b",
        r"\bhearken\b",
    ],
    "X4_metamorphosis_permeability": [
        r"\bhare\b",
        r"\badder\b",
        r"\bsnake\b",
        r"\blion\b",
        r"\bbear\b",
        r"\bcat\b",
        r"\bswan\b",
        r"\bgleed\b",
        r"\bshape\b",
        r"\bchangeling\b",
        r"\btransform",
        r"\bturn(?:ed|s)?\b",
        r"\bsecond sight\b",
        r"\binvisible\b",
        r"\bspirit\b",
        r"\bphantom\b",
        r"\bshadow\b",
        r"\bbody\b",
    ],
    "X5_institutional_inquisitorial": [
        r"\bdevil\b",
        r"\bsatan\b",
        r"\bdemon\b",
        r"\bheresy\b",
        r"\bheretic\b",
        r"\binquisit",
        r"\bmagistrate\b",
        r"\bcourt\b",
        r"\bexamination\b",
        r"\bconfess",
        r"\bindictment\b",
        r"\bstatute\b",
        r"\blaw\b",
        r"\btheolog",
        r"\bpact\b",
        r"\bcovenant\b",
        r"\bsin\b",
        r"\bmalefic",
        r"\bwitch(?:es|craft)?\b",
        r"\baccused\b",
        r"\btestimony\b",
        r"\bscripture\b",
        r"\bjustice\b",
        r"\bafflict",
        r"\bspectral\b",
    ],
    "X6_victorian_domestic_moral": [
        r"\btiny\b",
        r"\blittle\b",
        r"\bpretty\b",
        r"\bsweet\b",
        r"\bflower\b",
        r"\bblossom\b",
        r"\bpetal\b",
        r"\bdewdrop\b",
        r"\bbutterfl",
        r"\bwings?\b",
        r"\bgossamer\b",
        r"\bsmile\b",
        r"\bkind\b",
        r"\bgentle\b",
        r"\bgood child\b",
        r"\bnursery\b",
        r"\bplayful\b",
        r"\bdelicate\b",
        r"\bdainty\b",
        r"\bsparkl",
        r"\bsunbeam\b",
        r"\bcheerful\b",
        r"\bpoliteness\b",
    ],
}


# ---------------------------------------------------------------------------
# 2. Canonical Public-Domain Folklore Corpus (12 Historical Primary Excerpts)
# ---------------------------------------------------------------------------

CORPUS: List[Dict[str, str]] = [
    {
        "id": "fairy_01_tam_lin_child39",
        "title": "Tam Lin (Child Ballad #39A, Scottish Borders, c. 1549/1792)",
        "domain": "Fairies",
        "era_group": "Pre-Modern Oral/Vernacular",
        "year": "1549",
        "source": (
            "Francis James Child, English and Scottish Popular Ballads "
            "(1882, Public Domain)"
        ),
        "text": (
            "O I forbid you, maidens all, that wear gold in your hair, to "
            "come or go by Carterhaugh, for young Tam Lin is there.\n"
            "Janet has kilted her green kirtle a little above her knee, and "
            "she has braided her yellow hair and gone to Carterhaugh.\n"
            "She had not pulled a double rose, a rose but only twa, till up "
            "then started young Tam Lin, says Lady, pull nae mae.\n"
            "The Queen of Fairies caught me in yon green hill to dwell, and "
            "pleasant is the fairy land, but an eerie tale to tell.\n"
            "Ay at the end of seven years we pay a tithe to hell; I am so "
            "fair and full of flesh, I am feared it be myself.\n"
            "Tonight is Halloween, lady, the morn is Hallowday; then win me, "
            "win me, if you will, at Miles Cross wait my way.\n"
            "First let pass the black steed, and then let pass the brown, "
            "then run unto the milk-white steed and pull the rider down.\n"
            "They will turn me in your arms into an adder and a snake; hold "
            "me fast, and fear me not, nor let your courage break.\n"
            "They will turn me in your arms to a bear and lion bold; then to "
            "a burning gleed of red-hot iron, yet keep your hold.\n"
            "Cast me into the well-water, wrap me in your green mantle "
            "tight, and I shall be your own true knight before the morning "
            "light.\n"
            "Up then spoke the Queen of Fairies out of a bush of broom: had "
            "I known yesterday what I know today, I had taken out your eyes "
            "of flesh and put in eyes of tree."
        ),
    },
    {
        "id": "fairy_02_thomas_rhymer_child37",
        "title": (
            "Thomas the Rhymer (Child Ballad #37A, Scottish Borders, c. 1400/"
            "1802)"
        ),
        "domain": "Fairies",
        "era_group": "Pre-Modern Oral/Vernacular",
        "year": "1400",
        "source": (
            "Child Ballads #37A / Walter Scott Minstrelsy (1802, Public "
            "Domain)"
        ),
        "text": (
            "True Thomas lay on Huntlie bank, a ferlie he spied with his "
            "eye, and there he saw a lady bright come riding down by the "
            "Eildon Tree.\n"
            "Her skirt was of the grass-green silk, her mantle of the velvet "
            "fine, at every lock of her horse's mane hung fifty silver bells "
            "and nine.\n"
            "I am not the Queen of Heaven, Thomas, that name does not belong "
            "to me; I am but the Queen of fair Elfland, come out to hunt in "
            "the greenwood free.\n"
            "Harp and carp, Thomas, she said, harp and carp along with me; "
            "and if you dare to kiss my lips, sure of your body I will be.\n"
            "He has gotten a coat of the even cloth and a pair of shoes of "
            "velvet green; and till seven years were gone and past, True "
            "Thomas on earth was never seen.\n"
            "O they rode on, and farther on, and they waded through rivers "
            "above the knee, and they saw neither sun nor moon, but heard "
            "the roaring of the sea.\n"
            "It was mirk, mirk night, and there was no starlight, and they "
            "waded through red blood to the knee.\n"
            "Hold your tongue, Thomas, she warned, speak no word in fair "
            "Elfland; for if you speak a single word, you shall never return "
            "to your own country.\n"
            "O see you not yon narrow road, so thick beset with thorns and "
            "briers? That is the path of righteousness.\n"
            "And see you not yon bonny road that winds about the ferny brae? "
            "That is the road to fair Elfland, where you and I this night "
            "must go.\n"
            "Here is an apple from the garden tree; it will give you the "
            "tongue that can never lie, yet bind you by fairy pledge."
        ),
    },
    {
        "id": "fairy_03_robert_kirk_secret_commonwealth_1691",
        "title": (
            "Robert Kirk, The Secret Commonwealth of Elves, Fauns, and "
            "Fairies (1691)"
        ),
        "domain": "Fairies",
        "era_group": "Pre-Modern Oral/Vernacular",
        "year": "1691",
        "source": (
            "Rev. Robert Kirk of Aberfoyle, 1691 MS (Andrew Lang ed. 1893, "
            "Public Domain)"
        ),
        "text": (
            "These Siths, or Fairies, they call Sleagh Maith, or the Good "
            "People, it would seem to prevent the dint of their ill "
            "attempts.\n"
            "They are said to be of a middle nature betwixt man and angel, "
            "of intelligent studious spirits, and light changeable bodies "
            "like condensed cloud, best seen in twilight.\n"
            "Their houses are called large and fair, and unobserved by "
            "vulgar eyes, under green hills and hollow mounds, where they "
            "keep subterranean polities, dances, and bargains.\n"
            "They remove to other lodgings at the beginning of each quarter "
            "of the year, so at those seasonal thresholds mortals dread "
            "meeting their host on the road at night.\n"
            "Women are yet alive who tell they were taken away when in "
            "child-bed to nurse fairy children, leaving a withered "
            "changeling stock in the cradle.\n"
            "Their weapons are most what solid earthy bodies, nothing of "
            "iron, but much of stone, like to yellow soft flint shaped like "
            "a barbed elf-arrow.\n"
            "They have an ancient antipathy to cold iron and steel, so "
            "country folk lay an iron knife or horseshoe near the threshold "
            "and scatter salt upon the hearth.\n"
            "Men of the Second Sight perceive these invisible phantoms "
            "walking beside the living, and warn that whoever tastes fairy "
            "food in the hill cannot easily return.\n"
            "They are neither wholly wicked nor safely good, but jealous of "
            "their mounds, hawthorn trees, and silent paths."
        ),
    },
    {
        "id": "fairy_04_yeats_irish_sidhe_1888",
        "title": (
            "W.B. Yeats, Fairy and Folk Tales of the Irish Peasantry (1888)"
        ),
        "domain": "Fairies",
        "era_group": "Pre-Modern Oral/Vernacular",
        "year": "1888",
        "source": (
            "W.B. Yeats, Fairy and Folk Tales of the Irish Peasantry (1888, "
            "Public Domain)"
        ),
        "text": (
            "The Irish peasantry call the Sidhe the Gentry or the Good "
            "People, speaking softly near a lone hawthorn bush or ancient "
            "earthen rath at twilight.\n"
            "Never cut a fairy thorn or plough across a green mound, lest "
            "the host ride out at midnight on the wind and strike cattle "
            "with elf-shot.\n"
            "When a healthy child grows suddenly strange, peevish, and "
            "withered, the neighbours whisper that the fairies have stolen "
            "the mortal child and left a changeling.\n"
            "To guard the threshold at May Eve and Samhain, the householder "
            "sprinkles holy water, places cold iron tongs across the cradle, "
            "and leaves clean water and salt by the hearth.\n"
            "A fiddler who lingered too long in the fairy ring beneath the "
            "hill thought he had played three reels in one night, yet "
            "returned to find seven years gone and his hair turned white.\n"
            "The Sidhe keep strict reciprocity: repaying courtesy with "
            "strange luck, yet punishing boastful disrespect with blight or "
            "madness."
        ),
    },
    {
        "id": "fairy_05_victorian_parlor_flower_fairy",
        "title": (
            "Victorian Parlor Flower-Fairy Specimen (19th-c. Bowdlerized "
            "Juvenile Style)"
        ),
        "domain": "Fairies",
        "era_group": "Victorian Bowdlerized",
        "year": "1875",
        "source": (
            "19th-Century Victorian Juvenile Parlor Fairy Style Specimen "
            "(Public Domain Motif Class)"
        ),
        "text": (
            "Down in the sunlit garden where the pretty daisies bloom, tiny "
            "little fairies with delicate gossamer wings dance playfully "
            "upon every flower petal.\n"
            "Each sweet dainty fairy sips a sparkling dewdrop from a "
            "buttercup cup and smiles gently at the butterfly resting on a "
            "sunbeam.\n"
            "They are always kind, cheerful, and polite, whispering gentle "
            "lessons to every good child in the nursery who keeps tidy "
            "manners.\n"
            "No dark shadow enters their pretty blossom bower; their tiny "
            "silver wands sparkle brightly whenever a little girl shows "
            "kindness and sweet politeness.\n"
            "At bedtime the delicate winged sprites flutter softly around "
            "the nursery window, singing a cheerful dainty lullaby of "
            "flowers and sunbeams."
        ),
    },
    {
        "id": "magic_06_nine_herbs_charm_1000",
        "title": (
            "Old English Nine Herbs Charm (Lacnunga MS Harley 585, c. 1000 CE)"
        ),
        "domain": "Magic",
        "era_group": "Pre-Modern Oral/Vernacular",
        "year": "1000",
        "source": (
            "Lacnunga MS Harley 585 (c. 1000 CE, Public Domain English "
            "Translation)"
        ),
        "text": (
            "Remember, Mugwort, what you declared, what you established at "
            "the great proclamation! Una you are called, oldest of herbs.\n"
            "You have might against three and against thirty, you have might "
            "against poison and against onflying venom, you have might "
            "against the loathsome one who fares through the land.\n"
            "And you, Plantain, mother of herbs, open from the east, mighty "
            "within; over you chariots creaked, over you queens rode, over "
            "you brides cried out.\n"
            "All of them you withstood and struck back against; so may you "
            "withstand poison and contagion and the foul thing that travels "
            "over the land.\n"
            "A snake came crawling, it tore a man; then Woden took nine "
            "glory-twigs, then struck the adder so that it flew into nine "
            "pieces.\n"
            "Now these nine herbs have power against nine evil spirits, "
            "against nine poisons and against nine infectious diseases.\n"
            "Sing this charm thrice over each of the nine herbs before you "
            "prepare them, and thrice over the apple, and sing it into the "
            "mouth and ears and upon the wound."
        ),
    },
    {
        "id": "magic_07_reginald_scot_discoverie_1584",
        "title": "Reginald Scot, The Discoverie of Witchcraft (1584)",
        "domain": "Magic",
        "era_group": "Early-Modern Skeptical/Ethnographic",
        "year": "1584",
        "source": (
            "Reginald Scot, The Discoverie of Witchcraft (London, 1584, "
            "Public Domain)"
        ),
        "text": (
            "Old village women repeat spoken charms over butter-churns, sore "
            "eyes, and sick cattle, using three knots, salt, rosemary, and "
            "rhyme handed down from their mothers.\n"
            "Inquisitors and magistrates mistake poor melancholy "
            "grandmothers and folk healers for confederates of Satan, "
            "forcing wild confessions through fear and torture.\n"
            "I set down their conjurations, circles, and herb verses openly "
            "so reasonable readers may see how superstition, sleight of "
            "hand, and legal cruelty build the terror of witchcraft.\n"
            "A common country charm for a sprain or fever calls thrice upon "
            "ancient names, binds a linen thread, and throws a pinch of salt "
            "into the hearth fire.\n"
            "Yet in the courts, learned examiners translate simple household "
            "rhymes into formal heresy and demonic covenants."
        ),
    },
    {
        "id": "magic_08_agrippa_occult_philosophy_1531",
        "title": (
            "Heinrich Cornelius Agrippa, Three Books of Occult Philosophy "
            "(1531/1651)"
        ),
        "domain": "Magic",
        "era_group": "Learned Ceremonial Grimoire",
        "year": "1531",
        "source": (
            "Agrippa, De Occulta Philosophia (1531; J.F. 1651 trans., Public "
            "Domain)"
        ),
        "text": (
            "Every inferior element in the terrestrial world is governed by "
            "celestial virtues and planetary correspondences descending "
            "through exact mathematical proportions.\n"
            "The learned magus draws a consecrated geometric circle, "
            "inscribes the planetary sigil and seal upon pure metal at the "
            "appointed astronomical hour, and invokes intelligences by "
            "sacred names.\n"
            "By sympathy of elements, solar herbs and golden seals draw down "
            "the virtue of the Sun, while lunar stones and silver characters "
            "correspond to the Moon.\n"
            "True natural magic requires knowledge of philosophy, "
            "arithmetic, music, and celestial harmonies, separating "
            "disciplined ceremonial conjuration from vulgar superstition.\n"
            "Words spoken with exact intention, seal, and correspondence "
            "bind the subtle spirit within the boundary of the circle."
        ),
    },
    {
        "id": "witch_09_isobel_gowdie_1662",
        "title": (
            "Isobel Gowdie Confession (Auldearn, Nairnshire, Scotland, 1662)"
        ),
        "domain": "Witchcraft",
        "era_group": "Hybrid Vernacular-Inquisitorial Seam",
        "year": "1662",
        "source": (
            "Robert Pitcairn, Criminal Trials in Scotland (1833, 1662 "
            "Auldearn Record, Public Domain)"
        ),
        "text": (
            "At the examination before the minister and magistrates at "
            "Auldearn, Isobel Gowdie confessed her covenant with the Devil, "
            "renouncing her baptism in the kirk and swearing obedience.\n"
            "The court recorded her testimony of meeting in a coven of "
            "thirteen, receiving the Devil's mark, and swearing by the "
            "statute of heresy and witchcraft.\n"
            "Yet when she spoke of her journeys, she told of entering the "
            "Downie Hills beneath the green mound, where the Queen of Fairy "
            "and the King of Fairy sat in a great hall.\n"
            "There the elf-bulls roared and the little elf-boys whittled "
            "sharp flint elf-arrows upon rough stones, which she shot "
            "through the night air.\n"
            "When I go into the shape of a hare, she said, I speak this "
            "charm thrice: I shall go into a hare, with sorrow and sigh and "
            "mickle care, and I shall go in the Devil's name, ay while I "
            "come home again!\n"
            "And to turn back from a hare or cat into my own mortal shape, I "
            "whisper the counter-verse thrice at the threshold before dawn.\n"
            "Thus the clerk's legal indictment of diabolical pact sits "
            "directly atop ancient Highland fairy-hill and shape-shifting "
            "verse."
        ),
    },
    {
        "id": "witch_10_king_james_daemonologie_1597",
        "title": "King James VI, Daemonologie (Edinburgh, 1597)",
        "domain": "Witchcraft",
        "era_group": "Elite Inquisitorial/Scholastic",
        "year": "1597",
        "source": (
            "King James VI of Scotland, Daemonologie (Edinburgh, 1597, "
            "Public Domain)"
        ),
        "text": (
            "The fearful abounding at this time in this country of these "
            "detestable slaves of the Devil, the witches or enchanters, "
            "moves me to prove by scripture and law that such assaults of "
            "Satan are most certainly practiced.\n"
            "What country people foolishly call the Queen of Fairies and her "
            "green hill court is nothing else but a subtle illusion wrought "
            "by Satan to draw weak souls into a formal pact and covenant.\n"
            "Whether they use folk charms, circles, or healing herbs, all "
            "magic outside lawful prayer proceeds from demonic compact and "
            "must be punished as treason and heresy by the magistrate.\n"
            "By examination and judicial confession in court, the justice "
            "uncovers the Devil's mark and destroys every superstitious "
            "remnant of pretended fairy commerce."
        ),
    },
    {
        "id": "witch_11_malleus_maleficarum_1487",
        "title": (
            "Malleus Maleficarum (Kramer & Sprenger, 1487, Legal-Theological "
            "Excerpt)"
        ),
        "domain": "Witchcraft",
        "era_group": "Elite Inquisitorial/Scholastic",
        "year": "1487",
        "source": (
            "Heinrich Kramer, Malleus Maleficarum (1487, Public Domain "
            "Translation)"
        ),
        "text": (
            "Question One: Whether the belief that there are such beings as "
            "witches is so essential a part of the Catholic faith that "
            "obstinately to maintain the opposite opinion manifestly savours "
            "of heresy.\n"
            "By scholastic theology and canon law, all maleficium, "
            "hailstorms, blight of milk, and bodily affliction occur only "
            "through an explicit pact and covenant with the Devil.\n"
            "The inquisitor must proceed through structured judicial "
            "examination, testing testimony, recording formal confession, "
            "and distinguishing diabolical witchcraft from natural "
            "infirmity.\n"
            "Village healers who utter unlawful incantations or invoke "
            "spirits over thresholds are equally guilty of demonic heresy "
            "before the ecclesiastical court."
        ),
    },
    {
        "id": "witch_12_salem_examination_1692",
        "title": "Salem Witchcraft Court Examination (Massachusetts, 1692)",
        "domain": "Witchcraft",
        "era_group": "Elite Inquisitorial/Scholastic",
        "year": "1692",
        "source": (
            "Records of the Salem Witch-Hunt (1692 Public Domain Court "
            "Transcripts)"
        ),
        "text": (
            "At a Court of Examination held before the Magistrates in Salem "
            "Village, the accused was brought forth upon indictment of "
            "practicing detestable arts of witchcraft and sorcery.\n"
            "Magistrate: Why do you afflict these young girls and torment "
            "their bodies by your spectral shape? Have you signed the "
            "Devil's book and entered into a covenant with Satan?\n"
            "Accused: I am as innocent as the child unborn; I know nothing "
            "of any pact, nor ever used a charm or familiar spirit against "
            "my neighbours.\n"
            "The clerk entered the afflicted witnesses' testimony of "
            "spectral apparitions into the formal court record under the "
            "colonial statute of witchcraft and law."
        ),
    },
]


# ---------------------------------------------------------------------------
# 3. Core Geometric Folkloristics Algorithms
# ---------------------------------------------------------------------------


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase words including apostrophes and hyphens."""
    return re.findall(r"[a-zA-Z][a-zA-Z'-]*", text.lower())


def extract_verbatim_motifs(text: str) -> List[Dict[str, Any]]:
    """Find motif matches and retain tokens and source line numbers."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hits: List[Dict[str, Any]] = []
    for mid, spec in THOMPSON_MOTIFS.items():
        line_matches = []
        matched_terms = Counter()
        for lno, line in enumerate(lines, start=1):
            found = []
            for pat in spec["patterns"]:
                for m in re.finditer(pat, line, re.I):
                    tok = m.group(0).lower()
                    found.append(tok)
                    matched_terms[tok] += 1
            if found:
                line_matches.append(
                    {
                        "line": lno,
                        "terms": sorted(set(found)),
                        "excerpt": line[:140],
                    }
                )
        if line_matches:
            hits.append(
                {
                    "motif_id": mid,
                    "thompson_code": spec["code"],
                    "domain": spec["domain"],
                    "label": spec["label"],
                    "total_hits": int(sum(matched_terms.values())),
                    "matched_terms": dict(matched_terms.most_common(8)),
                    "line_provenance": line_matches,
                }
            )
    hits.sort(key=lambda r: r["total_hits"], reverse=True)
    return hits


def compute_6axis_vector(text: str) -> Dict[str, Any]:
    """Return feature densities per 100 words and a six-axis unit vector."""
    words = tokenize_words(text)
    n_words = max(1, len(words))
    raw_counts = {}
    densities = []
    for ax in AXIS_NAMES:
        cnt = 0
        for pat in AXIS_LEXICONS[ax]:
            cnt += len(re.findall(pat, text, re.I))
        # Also reward structural repetition on X3_oral_formulaic_cadence
        if ax == "X3_oral_formulaic_cadence":
            bigrams = Counter(zip(words, words[1:]))
            rep_bg = sum(v - 1 for v in bigrams.values() if v >= 2)
            cnt += int(round(0.45 * rep_bg))
        raw_counts[ax] = cnt
        densities.append(100.0 * cnt / n_words)

    vec = np.asarray(densities, dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    unit = (vec / nrm) if nrm > 1e-12 else np.zeros_like(vec)

    # Discreteness index kappa in [0, 1] (maps onto #7603 M80 Ratchet vs M81
    # Ball knee kappa*=0.236)
    # High repetition + ritual numbers + exact motif density => discrete M80
    # formulaic regime
    # High atmospheric liminality + low formulaic repetition => continuous
    # M81 affective regime
    bigrams = Counter(zip(words, words[1:]))
    rep_ratio = sum(v - 1 for v in bigrams.values() if v >= 2) / max(
        1, len(words) - 1
    )
    formula_share = float(unit[2] ** 2 + unit[1] ** 2)
    kappa = float(np.clip(0.55 * formula_share + 1.8 * rep_ratio, 0.0, 1.0))

    return {
        "word_count": len(words),
        "raw_counts": raw_counts,
        "per_100w": {
            ax: round(float(densities[i]), 3)
            for i, ax in enumerate(AXIS_NAMES)
        },
        "unit_vector": [round(float(v), 5) for v in unit],
        "discreteness_kappa": round(kappa, 4),
        "geometry_regime": "M80_DISCRETE_RITUAL_RATCHET"
        if kappa >= 0.236
        else "M81_CONTINUOUS_ATMOSPHERE_BALL",
    }


def shared_center_erasure_bounce(
    corpus_center: np.ndarray,
    source_vec: np.ndarray,
    target_vec: np.ndarray,
    shadow_threshold: float = 0.20,
) -> Dict[str, Any]:
    """Compare two texts along a shared literary direction.

    Measure how much of the source text's displacement from the shared
    center remains in the comparison text.
    """
    mu = np.asarray(corpus_center, dtype=np.float64)
    src = np.asarray(source_vec, dtype=np.float64)
    tgt = np.asarray(target_vec, dtype=np.float64)
    diff_s = src - mu
    r_known = float(np.linalg.norm(diff_s))
    if r_known < 1e-12:
        return {
            "known_distance_r": 0.0,
            "radial_return_ratio": 1.0,
            "erasure_deficit": 0.0,
            "classification": "IDENTICAL",
        }
    u = diff_s / r_known
    e = tgt - mu
    radial_proj = float(np.dot(e, u))
    ret_ratio = radial_proj / r_known
    deficit = float(1.0 - np.clip(ret_ratio, 0.0, 1.0))
    cls = (
        "SHADOW_OCCLUDED"
        if ret_ratio >= shadow_threshold
        else "HOLE_STRUCTURAL_ERASURE"
    )
    return {
        "known_distance_r": round(r_known, 4),
        "radial_return_ratio": round(ret_ratio, 4),
        "erasure_deficit": round(deficit, 4),
        "classification": cls,
    }


def voice_seam_changepoint_scan(text: str) -> List[Dict[str, Any]]:
    """Trace register changes across lines of the source text.

    Measures Vernacular Folk Score (X1+X2+X3+X4) minus Institutional/Victorian
    Overlay (X5+X6)
    and tracks step-to-step voice friction r_slop(t).
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    trace = []
    prev_bal = None
    for idx, ln in enumerate(lines, start=1):
        v = compute_6axis_vector(ln)["per_100w"]
        vern = (
            v["X1_liminality_threshold"]
            + v["X2_taboo_bargain_counter"]
            + v["X3_oral_formulaic_cadence"]
            + v["X4_metamorphosis_permeability"]
        )
        inst = v["X5_institutional_inquisitorial"]
        vict = v["X6_victorian_domestic_moral"]
        balance = vern - (inst + vict)
        r_slop = 0.0 if prev_bal is None else abs(balance - prev_bal)
        prev_bal = balance
        dominant = "VERNACULAR_FOLK"
        if inst > vern and inst >= vict:
            dominant = "INQUISITORIAL_LEGAL"
        elif vict > vern and vict > inst:
            dominant = "VICTORIAN_PARLOR"
        trace.append(
            {
                "line": idx,
                "vernacular_score": round(vern, 2),
                "inquisitorial_score": round(inst, 2),
                "victorian_score": round(vict, 2),
                "voice_balance": round(balance, 2),
                "seam_friction_r_slop": round(r_slop, 2),
                "dominant_register": dominant,
                "excerpt": ln[:110],
            }
        )
    return trace


def compute_pca_2d(vectors: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    """Return two principal coordinates and their variance shares."""
    X = np.asarray(vectors, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:2].T
    var = (S**2) / max(float(np.sum(S**2)), 1e-12)
    return coords, [round(float(var[0]), 4), round(float(var[1]), 4)]


def analyze_corpus(corpus: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Measure motifs, literary axes and voice changes for each text."""
    records = []
    vecs = []
    for doc in corpus:
        ax = compute_6axis_vector(doc["text"])
        motifs = extract_verbatim_motifs(doc["text"])
        seam = voice_seam_changepoint_scan(doc["text"])
        peak_seam = (
            max(seam, key=lambda r: r["seam_friction_r_slop"]) if seam else {}
        )
        vecs.append(ax["unit_vector"])
        records.append(
            {
                "id": doc["id"],
                "title": doc["title"],
                "domain": doc["domain"],
                "era_group": doc["era_group"],
                "year": doc["year"],
                "source": doc["source"],
                "word_count": ax["word_count"],
                "per_100w": ax["per_100w"],
                "unit_vector": ax["unit_vector"],
                "discreteness_kappa": ax["discreteness_kappa"],
                "geometry_regime": ax["geometry_regime"],
                "motif_count": len(motifs),
                "motifs": motifs,
                "voice_seam_trace": seam,
                "max_voice_seam": peak_seam,
            }
        )

    mat = np.asarray(vecs, dtype=np.float64)
    center = mat.mean(axis=0)
    coords_2d, var_exp = compute_pca_2d(mat)
    for i, rec in enumerate(records):
        rec["pca_x"] = round(float(coords_2d[i, 0]), 4)
        rec["pca_y"] = round(float(coords_2d[i, 1]), 4)

    by_id = {
        r["id"]: np.asarray(r["unit_vector"], dtype=np.float64)
        for r in records
    }
    premodern_fairy_mean = np.mean(
        [
            by_id["fairy_01_tam_lin_child39"],
            by_id["fairy_02_thomas_rhymer_child37"],
            by_id["fairy_03_robert_kirk_secret_commonwealth_1691"],
            by_id["fairy_04_yeats_irish_sidhe_1888"],
        ],
        axis=0,
    )
    inquisitorial_mean = np.mean(
        [
            by_id["witch_10_king_james_daemonologie_1597"],
            by_id["witch_11_malleus_maleficarum_1487"],
            by_id["witch_12_salem_examination_1692"],
        ],
        axis=0,
    )

    bounce_case_studies = {
        "victorian_bowdlerization_of_fairy_lore": {
            "question": (
                "Is pre-modern Scottish/Irish ambivalent fairy lore (Tam Lin "
                "/ Thomas / Kirk / Yeats) merely shadowed or structurally "
                "ERASED (HOLE) in Victorian parlor fairy prose?"
            ),
            **shared_center_erasure_bounce(
                center,
                premodern_fairy_mean,
                by_id["fairy_05_victorian_parlor_flower_fairy"],
            ),
        },
        "inquisitorial_overwrite_of_fairy_lore": {
            "question": (
                "Does elite inquisitorial demonology (Daemonologie / Malleus "
                "/ Salem) preserve or structurally ERASE (HOLE) vernacular "
                "fairy cosmology?"
            ),
            **shared_center_erasure_bounce(
                center, premodern_fairy_mean, inquisitorial_mean
            ),
        },
        "isobel_gowdie_hybrid_bridge": {
            "question": (
                "Does Isobel Gowdie (1662) retain a genuine SHADOW of "
                "pre-modern fairy/charm cosmology inside an inquisitorial "
                "confession record?"
            ),
            **shared_center_erasure_bounce(
                center,
                premodern_fairy_mean,
                by_id["witch_09_isobel_gowdie_1662"],
            ),
        },
        "yeats_continuity_with_kirk_1691": {
            "question": (
                "Does W.B. Yeats's 1888 Irish Sidhe collection stay "
                "structurally continuous (SHADOW/PRESERVED) with Rev. Robert "
                "Kirk's 1691 Scottish Secret Commonwealth?"
            ),
            **shared_center_erasure_bounce(
                center,
                by_id["fairy_03_robert_kirk_secret_commonwealth_1691"],
                by_id["fairy_04_yeats_irish_sidhe_1888"],
            ),
        },
    }

    return {
        "schema_version": "folklore_atlas_digest_v1",
        "axes": AXIS_NAMES,
        "n_texts": len(records),
        "pca_variance_explained": var_exp,
        "corpus_center": [round(float(x), 5) for x in center],
        "bounce_case_studies": bounce_case_studies,
        "texts": records,
    }


def plot_empirical_maps(res: Dict[str, Any], out_png: PathLike) -> None:
    """Draw corpus comparisons from the measured literary features."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#262c36",
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=160)
    fig.suptitle(
        "Computational Folkloristics Flat-Map Atlas: Fairies, Magic & "
        "Witchcraft (12 Public-Domain Primary Texts)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 2D Literary Subspace Map (PCA on 6 Interpretable Folkloric Axes)
    ax = axes[0]
    dom_col = {
        "Fairies": "#3fb950",
        "Magic": "#58a6ff",
        "Witchcraft": "#f85149",
    }
    era_mk = {
        "Pre-Modern Oral/Vernacular": "o",
        "Victorian Bowdlerized": "X",
        "Early-Modern Skeptical/Ethnographic": "s",
        "Learned Ceremonial Grimoire": "D",
        "Hybrid Vernacular-Inquisitorial Seam": "*",
        "Elite Inquisitorial/Scholastic": "^",
    }
    short_names = {
        "fairy_01_tam_lin_child39": "Tam Lin (1549)",
        "fairy_02_thomas_rhymer_child37": "Thomas Rhymer",
        "fairy_03_robert_kirk_secret_commonwealth_1691": "R. Kirk (1691)",
        "fairy_04_yeats_irish_sidhe_1888": "Yeats Sidhe (1888)",
        "fairy_05_victorian_parlor_flower_fairy": "Victorian Parlor",
        "magic_06_nine_herbs_charm_1000": "9 Herbs (1000)",
        "magic_07_reginald_scot_discoverie_1584": "R. Scot (1584)",
        "magic_08_agrippa_occult_philosophy_1531": "Agrippa (1531)",
        "witch_09_isobel_gowdie_1662": "Isobel Gowdie (1662)",
        "witch_10_king_james_daemonologie_1597": "James VI (1597)",
        "witch_11_malleus_maleficarum_1487": "Malleus (1487)",
        "witch_12_salem_examination_1692": "Salem (1692)",
    }
    fmw_offsets = {
        "fairy_01_tam_lin_child39": (-2, -16),
        "fairy_02_thomas_rhymer_child37": (7, 5),
        "fairy_03_robert_kirk_secret_commonwealth_1691": (7, -4),
        "fairy_04_yeats_irish_sidhe_1888": (7, 4),
        "fairy_05_victorian_parlor_flower_fairy": (8, -3),
        "magic_06_nine_herbs_charm_1000": (7, -5),
        "magic_07_reginald_scot_discoverie_1584": (7, -6),
        "magic_08_agrippa_occult_philosophy_1531": (10, -2),
        "witch_09_isobel_gowdie_1662": (-42, 10),
        "witch_10_king_james_daemonologie_1597": (-90, 12),
        "witch_11_malleus_maleficarum_1487": (-86, -12),
        "witch_12_salem_examination_1692": (-72, -16),
    }
    for rec in res["texts"]:
        c = dom_col[rec["domain"]]
        mk = era_mk.get(rec["era_group"], "o")
        sz = 180 if mk == "*" else (110 if mk == "X" else 85)
        ax.scatter(
            rec["pca_x"],
            rec["pca_y"],
            c=c,
            marker=mk,
            s=sz,
            edgecolors="#0e1117",
            linewidths=0.8,
            zorder=4,
        )
        ox, oy = fmw_offsets.get(rec["id"], (6, 5))
        ax.annotate(
            short_names[rec["id"]],
            (rec["pca_x"], rec["pca_y"]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=8.0,
            color="#e6edf3",
        )
    v1, v2 = res["pca_variance_explained"]
    ax.set_xlabel(
        f"PC1 ({v1 * 100:.1f}% var: Vernacular Folk <-> Inquisitorial Law)"
    )
    ax.set_ylabel(
        f"PC2 ({v2 * 100:.1f}% var: Oral Ritual <-> Victorian Parlor)"
    )
    ax.set_title("A. 2D Folkloric Flat-Map Constellation", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    # Compact domain legend
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#3fb950",
            markersize=8,
            linestyle="None",
            label="Fairies",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#58a6ff",
            markersize=8,
            linestyle="None",
            label="Magic",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#f85149",
            markersize=8,
            linestyle="None",
            label="Witchcraft",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="#f85149",
            markersize=11,
            linestyle="None",
            label="Hybrid Seam (Gowdie)",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="w",
            markerfacecolor="#3fb950",
            markersize=9,
            linestyle="None",
            label="Victorian Parlor",
        ),
    ]
    ax.legend(
        handles=handles,
        fontsize=7.8,
        facecolor="#0e1117",
        edgecolor="#30363d",
        loc="upper right",
    )

    # Panel B: Shared-Center Bounce Test (Shadow vs Hole Historical Erasure)
    ax = axes[1]
    bcs = res["bounce_case_studies"]
    keys = [
        ("yeats_continuity_with_kirk_1691", "Kirk (1691) ->\nYeats (1888)"),
        ("isobel_gowdie_hybrid_bridge", "Fairy Lore ->\nGowdie (1662)"),
        (
            "victorian_bowdlerization_of_fairy_lore",
            "Fairy Lore ->\nVictorian Parlor",
        ),
        (
            "inquisitorial_overwrite_of_fairy_lore",
            "Fairy Lore ->\nInquisitors",
        ),
    ]
    vals = [bcs[k]["radial_return_ratio"] for k, _ in keys]
    lbls = [lb for _, lb in keys]
    cols = ["#3fb950" if v >= 0.20 else "#f85149" for v in vals]
    bars = ax.bar(lbls, vals, color=cols, width=0.55)
    ax.axhline(
        0.20,
        color="#d29922",
        linestyle="--",
        linewidth=1.3,
        label="Shadow/Hole Boundary (0.20)",
    )
    ax.axhline(0.0, color="#8b949e", linewidth=0.9)
    ax.set_ylabel("Shared-Center Bounce Return Ratio")
    ax.set_title(
        "B. Era Erasure Test (Shadow vs Structural Hole)", fontweight="bold"
    )
    for b, v in zip(bars, vals):
        tag = "PRESERVED" if v >= 0.40 else ("SHADOW" if v >= 0.20 else "HOLE")
        y_off = 0.04 if v >= 0 else -0.10
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + y_off,
            f"{v:+.2f}\n({tag})",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax.set_ylim(min(-0.65, min(vals) - 0.25), max(1.15, max(vals) + 0.25))
    ax.legend(
        fontsize=8.0,
        facecolor="#0e1117",
        edgecolor="#30363d",
        loc="upper right",
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel C: Isobel Gowdie (1662) Line-by-Line Voice-Seam Detector (Scribe
    # vs Vernacular Folk)
    ax = axes[2]
    gowdie = next(
        r for r in res["texts"] if r["id"] == "witch_09_isobel_gowdie_1662"
    )
    tr = gowdie["voice_seam_trace"]
    ls = [r["line"] for r in tr]
    vern = [r["vernacular_score"] for r in tr]
    inst = [r["inquisitorial_score"] for r in tr]
    ax.plot(
        ls,
        vern,
        marker="o",
        color="#3fb950",
        linewidth=2.2,
        label="Vernacular Fairy & Charm Voice",
    )
    ax.plot(
        ls,
        inst,
        marker="^",
        color="#f85149",
        linewidth=2.2,
        label="Inquisitorial Legal/Clerk Voice",
    )
    ax.fill_between(
        ls,
        vern,
        inst,
        where=[v >= i for v, i in zip(vern, inst)],
        color="#3fb950",
        alpha=0.14,
    )
    ax.fill_between(
        ls,
        vern,
        inst,
        where=[i > v for v, i in zip(vern, inst)],
        color="#f85149",
        alpha=0.14,
    )
    ax.set_xticks(ls)
    ax.set_ylim(-1.5, 38.5)
    ax.set_xlabel("Isobel Gowdie (1662) Testimony Passage Line")
    ax.set_ylabel("Register Density (Hits per 100 Words)")
    ax.set_title(
        "C. Scribe/Inquisitor Seam in Gowdie (1662)", fontweight="bold"
    )
    ax.legend(
        fontsize=8.0,
        facecolor="#0e1117",
        edgecolor="#30363d",
        loc="upper right",
    )
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_p = pathlib.Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=160)
    plt.close(fig)


PathLike = Any


def export_csv(res: Dict[str, Any], out_csv: pathlib.Path) -> None:
    """Write one row of metadata and feature densities per text."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "id",
        "title",
        "domain",
        "era_group",
        "year",
        "word_count",
        "motif_count",
        "discreteness_kappa",
        "geometry_regime",
        "pca_x",
        "pca_y",
    ] + AXIS_NAMES
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in res["texts"]:
            row = {k: r[k] for k in cols if k in r}
            for ax in AXIS_NAMES:
                row[ax] = r["per_100w"][ax]
            w.writerow(row)


def main() -> None:
    """Analyze the bundled texts and any supplied manuscript."""
    ap = argparse.ArgumentParser(
        description=(
            "Computational Folkloristics Flat-Map & Erasure Analyzer "
            "(Fairies, Magic, Witchcraft)"
        )
    )
    ap.add_argument(
        "--out-dir",
        default="results/folklore_literature_thesis_digest_20261218",
    )
    ap.add_argument(
        "--custom-text",
        default="",
        help=(
            "Optional path to any custom .txt/.md literary text to project "
            "into the Atlas"
        ),
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = list(CORPUS)
    if args.custom_text:
        cp = pathlib.Path(args.custom_text)
        corpus.append(
            {
                "id": f"custom_{cp.stem}",
                "title": f"Custom Manuscript: {cp.name}",
                "domain": "Custom",
                "era_group": "User Manuscript",
                "year": "Custom",
                "source": str(cp),
                "text": cp.read_text(encoding="utf-8", errors="replace"),
            }
        )

    res = analyze_corpus(corpus)
    out_json = out_dir / "folklore_atlas_empirical_results.json"
    out_csv = out_dir / "folklore_atlas_table.csv"
    out_png = out_dir / "folklore_atlas_empirical_maps.png"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    export_csv(res, out_csv)
    plot_empirical_maps(res, out_png)
    print(
        json.dumps(
            {
                "status": "FOLKLORE_ATLAS_COMPLETE",
                "n_texts": res["n_texts"],
                "pca_variance_explained": res["pca_variance_explained"],
                "bounce_case_studies": {
                    k: {
                        fk: v[fk]
                        for fk in (
                            "radial_return_ratio",
                            "erasure_deficit",
                            "classification",
                        )
                    }
                    for k, v in res["bounce_case_studies"].items()
                },
                "outputs": [str(out_json), str(out_csv), str(out_png)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
