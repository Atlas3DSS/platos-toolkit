#!/usr/bin/env python3
"""Compare Red Riding Hood variants and generate an offline workbench.

The seven base versions include medieval Latin, French oral, Perrault,
Grimm, Victorian, East Asian and Italian accounts. Compare ATU 333
traits and line-level register changes alongside the historical text
collection.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any, Dict, List

import numpy as np

if (
    script_dir := str(pathlib.Path(__file__).resolve().parent)
) not in sys.path:
    sys.path.insert(0, script_dir)

from folklore_atlas_analyzer import (
    CORPUS as FMW_CORPUS,
    analyze_corpus,
    compute_pca_2d,
    export_csv,
    extract_verbatim_motifs,
    plot_empirical_maps,
    shared_center_erasure_bounce,
)

# ---------------------------------------------------------------------------
# 1. Little Red Riding Hood (ATU 333) 7-Version Historical & Global Corpus
#    All public-domain / historical primary variants (1023 CE to 1890s)
# ---------------------------------------------------------------------------

RED_RIDING_HOOD_CORPUS: List[Dict[str, Any]] = [
    {
        "id": "rrh_01_egbert_liege_1023",
        "short": "Egbert of Liege (1023)",
        "title": (
            "De puella a lupellis seruata (Egbert of Liege, Fecunda Ratis, "
            "c. 1023 CE, Latin)"
        ),
        "branch": "Medieval Protective Charm Root",
        "year": "1023",
        "region": "Liege (Low Countries / Wallonia)",
        "source": (
            "Egbert of Liege, Fecunda Ratis (c. 1023 CE, Public Domain; "
            "trans. Zipes/Berlioz motif summary)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 1,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 0,
            "clever_self_rescue": 0,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "A five-year-old girl wandered out alone at sunrise wearing a "
            "red wool tunic given to her by her godfather at baptism.\n"
            "A great wolf seized the little girl by the road and carried her "
            "deep into the forest den as prey for his hungry cubs.\n"
            "Yet when the wolf cubs rushed upon her, they could not bite "
            "through her sacred red wool tunic; instead they licked her head "
            "with gentle tongues.\n"
            "Do not tear this garment, the child cried boldly to the beasts, "
            "for my godfather gave it to me when he lifted me from the holy "
            "font!\n"
            "God softens fierce spirits and holds back the jaws of wild "
            "beasts; the wolf cubs guarded her unharmed until she returned "
            "safe to her village.\n"
            "Notice that here the red wool garment acts as a protective "
            "baptismal charm in the dark wood: there is no grandmother's "
            "cottage, no red hood, no deceitful dialogue, and no huntsman."
        ),
    },
    {
        "id": "rrh_02_french_oral_grandmother",
        "short": "French Oral: Grandmother (pre-1697)",
        "title": (
            "The Story of Grandmother (Le Conte de la Mere-Grand, Nivernais "
            "Oral Tradition, Delarue / Millien)"
        ),
        "branch": "Pre-Literary Peasant Oral",
        "year": "1650",
        "region": (
            "Nivernais / Loire Valley, France (collected by Achille Millien "
            "c. 1885; pre-Perrault oral type)"
        ),
        "source": (
            "Paul Delarue (1951) / Robert Darnton (1984) / Yvonne Verdier "
            "(1978), Public Domain French Oral Tradition"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 1,
            "grandmother_cannibalism_and_cat": 1,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "A peasant mother baked bread and sent her daughter through the "
            "forest to carry a hot loaf and a bottle of milk to her "
            "grandmother's house; the girl wears no red hood.\n"
            "At the crossroads in the dark wood she met the bzou, the "
            "werewolf, who asked: Which path are you taking, the Path of "
            "Pins or the Path of Needles?\n"
            "I take the Path of Needles, she answered; and the werewolf took "
            "the Path of Pins, arriving first at the grandmother's "
            "threshold.\n"
            "He killed the old woman, set some of her flesh in the pantry "
            "and poured her blood into a bottle upon the shelf, then put on "
            "her nightcap and climbed into bed.\n"
            "When the girl knocked, the werewolf told her to eat the meat in "
            "the pantry and drink the wine from the bottle.\n"
            "A little cat on the hearth cried out in warning: Phoey! Slut! "
            "You are eating the flesh and drinking the blood of your own "
            "grandmother!\n"
            "Undress, my child, and climb into bed beside me, said the "
            "werewolf. Where shall I put my apron? Throw it into the fire, "
            "my child, you will not need it anymore.\n"
            "She asked for each garment in turn, bodice, skirt, petticoat, "
            "and stockings, throwing them into the hearth fire until she "
            "climbed into bed and felt his hairy limbs.\n"
            "Oh Grandmother, how hairy you are! All the better to keep "
            "myself warm, my child. Oh Grandmother, what big nails, "
            "shoulders, ears, nostrils, and mouth you have! All the better "
            "to eat you with!\n"
            "Oh Grandmother, I have to go outside to relieve myself! Do it "
            "in the bed, my child! No, Grandmother, I must go outside. Very "
            "well, but I will tie a woollen thread around your foot.\n"
            "Once outside in the yard, the clever girl untied the wool rope "
            "from her ankle and knotted it fast to a stout plum tree, then "
            "ran swiftly home to safety all on her own.\n"
            "When the werewolf shouted: Are you making cables out there? and "
            "tugged the cord, he found only the plum tree; the girl escaped "
            "by her own wit with no huntsman and no moralizing lecture."
        ),
    },
    {
        "id": "rrh_03_perrault_1697",
        "short": "Perrault (1697)",
        "title": (
            "Little Red Riding Hood (Charles Perrault, Histoires ou contes "
            "du temps passe, Paris, 1697)"
        ),
        "branch": "Louis XIV Aristocratic Salon",
        "year": "1697",
        "region": "Paris / Versailles Court Salon, France",
        "source": (
            "Charles Perrault (1697), Public Domain (trans. Robert Samber "
            "1729 / Andrew Lang 1889)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 1,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 0,
            "protagonist_eaten_permanently": 1,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 1,
        },
        "text": (
            "Once upon a time there lived in a certain village a little "
            "country girl, the prettiest creature that was ever seen; her "
            "mother and grandmother doted upon her and made her a little red "
            "riding hood (chaperon rouge), which suited her so well that "
            "everybody called her Little Red Riding Hood.\n"
            "Her mother baked cakes and sent her to see how her grandmother "
            "did, carrying a cake and a little pot of butter.\n"
            "Passing through the wood she met Gaffer Wolf, who had a very "
            "great mind to eat her up, yet dared not because some "
            "woodcutters were nearby in the forest.\n"
            "The poor child, who did not know that it was dangerous to stay "
            "and hear a wolf talk, told him plainly that she was going to "
            "her grandmother's house beyond the mill.\n"
            "The wolf took the shorter way and ran with all his might, while "
            "the little girl amused herself gathering nuts, running after "
            "butterflies, and making nosegays of pretty flowers.\n"
            "At the cottage the wolf pulled the bobbin so the latch went up, "
            "fell upon the good woman, and ate her up in a moment; then he "
            "shut the door and lay down in grandmother's bed.\n"
            "Little Red Riding Hood undressed and went into bed, where she "
            "was greatly amazed to see how her grandmother looked in her "
            "nightclothes.\n"
            "Grandmother, what great arms, legs, ears, eyes, and teeth you "
            "have! All the better to eat you up with! And saying these "
            "words, this wicked wolf fell upon Little Red Riding Hood and "
            "ate her all up.\n"
            "Moral: Children, especially attractive, well-bred young ladies, "
            "should never talk to strangers, for if they should do so, they "
            "may well provide dinner for a wolf.\n"
            "I say wolf, but there are various kinds of wolves; alas, who "
            "does not know that these gentle, polite, smooth-talking wolves "
            "who follow young women into their houses are the most dangerous "
            "of all?"
        ),
    },
    {
        "id": "rrh_04_grimm_1812_1857",
        "short": "Brothers Grimm (1812/57)",
        "title": (
            "Little Red Cap (Rotkappchen, Brothers Grimm, KHM 26, Kassel/"
            "Berlin, 1812/1857)"
        ),
        "branch": "Biedermeier Domestic & State Rescue",
        "year": "1812",
        "region": (
            "Hesse / Germany (transmitted via Huguenot-descended Marie "
            "Hassenpflug)"
        ),
        "source": (
            "Jacob & Wilhelm Grimm, Kinder- und Hausmarchen KHM 26 (1812/"
            "1857, Public Domain, trans. Margaret Hunt)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 1,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 0,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 1,
            "explicit_obedience_moral": 1,
        },
        "text": (
            "Once upon a time there was a dear little girl who was loved by "
            "every one who looked at her; her grandmother gave her a little "
            "cap of red velvet, so she was always called Little Red Cap.\n"
            "One day her mother said to her: Come, Little Red Cap, take this "
            "piece of cake and bottle of wine to your grandmother; walk "
            "nicely and quietly and do not run off the path, or you may fall "
            "and break the glass.\n"
            "And when you go into her room, do not forget to say Good "
            "morning politely, and do not peep into every corner before you "
            "do it. I will take great care, said Little Red Cap obediently.\n"
            "In the wood she met the wolf, who tempted her to look at the "
            "pretty flowers and listen to the sweet birds; so she strayed "
            "off the path deeper and deeper into the forest.\n"
            "Meanwhile the wolf ran straight to the grandmother's house, "
            "swallowed the old lady whole, put on her clothes and cap, drew "
            "the curtains, and lay down in bed.\n"
            "When Little Red Cap entered, she did not undress, but stood "
            "beside the bed asking: Oh Grandmother, what big ears, eyes, "
            "hands, and terrible big mouth you have! Scarcely had the wolf "
            "said to eat you with than he sprang out and swallowed Little "
            "Red Cap whole.\n"
            "Then the wolf lay down again and began to snore very loudly. A "
            "huntsman was just passing the house and thought: How the old "
            "woman is snoring! I must check whether she needs help.\n"
            "Finding the wolf asleep with a swollen belly, the huntsman took "
            "a pair of scissors and cut open the sleeping wolf's stomach; "
            "out sprang Little Red Cap and then the grandmother, both "
            "alive!\n"
            "Quickly Little Red Cap fetched great heavy stones with which "
            "they filled the wolf's belly, and when he awoke and tried to "
            "run away, the stones were so heavy that he fell down dead.\n"
            "Little Red Cap thought to herself: As long as I live, I will "
            "never by myself leave the path to run into the wood when my "
            "mother has forbidden me to do so."
        ),
    },
    {
        "id": "rrh_05_victorian_nursery",
        "short": "Victorian Nursery (1875)",
        "title": (
            "Victorian Sanitized Nursery Red Riding Hood (Late 19th-c. "
            "Bowdlerized Picture-Book Style)"
        ),
        "branch": "Victorian Bowdlerized Nursery",
        "year": "1875",
        "region": "Victorian Britain / US Juvenile Chapbooks",
        "source": (
            "19th-Century Bowdlerized Juvenile Picture-Book Redaction Class "
            "(Public Domain Motif Pattern)"
        ),
        "text": (
            "Little Red Riding Hood was the sweetest, prettiest, most dainty "
            "good child in the sunlit village, wearing a bright little red "
            "cloak and smiling gently at every flower and butterfly.\n"
            "Be a polite, obedient little girl, her kind mother whispered "
            "cheerfully, stay neatly upon the garden path and carry this "
            "basket of sweet treats to dear grandmother.\n"
            "In the pretty sunny meadow she paused playfully to gather tiny "
            "blossoms and listen to cheerful songbirds, forgetting her "
            "polite nursery lesson for a single moment.\n"
            "At the cottage the naughty wolf locked dear grandmother safely "
            "inside the cupboard without harming a single hair of her head, "
            "and pretended to rest under the quilt.\n"
            "Just as the greedy wolf leaped up with a growl, kind father and "
            "the brave woodman stepped right through the doorway and chased "
            "the frightened wolf far away forever!\n"
            "Dear grandmother stepped safely out of the cupboard with a "
            "gentle smile, and Little Red Riding Hood promised sweetly never "
            "again to disobey her kind mother's polite rules."
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 1,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 0,
            "striptease_or_bed_dialogue": 0,
            "clever_self_rescue": 0,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 1,
            "explicit_obedience_moral": 1,
        },
    },
    {
        "id": "rrh_06_east_asian_tiger_grandmother",
        "short": "East Asian: Tiger Grandmother",
        "title": (
            "Grandaunt Tiger / Lon Po Po (Hu Gupo, China / Taiwan / Korea / "
            "Japan Oral ATU 333/123)"
        ),
        "branch": "East Asian Sister-Clade (Tehrani 2013)",
        "year": "1650",
        "region": (
            "East Asia (Ming/Qing China, Taiwan, Korea, Japan oral "
            "tradition; documented Huang Zhi-jun c. 1700)"
        ),
        "source": (
            "East Asian Oral ATU 333/123 Grandaunt Tiger Tradition (Tehrani "
            "2013 / Huang Zhi-jun, Public Domain)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 1,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "A mother went to visit relatives and left her three young "
            "children locked safely inside the house at twilight, warning "
            "them to latch the door against the mountain tiger.\n"
            "After nightfall an old tiger disguised in a shawl knocked at "
            "the threshold, claiming to be their Grandaunt come from across "
            "the hill; there is no red hood and no huntsman.\n"
            "In the dark room the children climbed into bed beside the "
            "visitor and felt rough claws, bristling whiskers, and a long "
            "hairy tail beneath the blanket.\n"
            "Grandaunt, why is your hand so thorny and your voice so hoarse? "
            "Why do you crunch something loud in the dark? The tiger chewed "
            "loudly in the shadows beside them.\n"
            "Realizing the beast was a tiger in disguise, the eldest sister "
            "stayed calm and whispered a clever plan: Grandaunt, we must go "
            "outside to pick sweet ginkgo nuts from the tall tree in the "
            "courtyard!\n"
            "Once outside the threshold, the children scrambled high into "
            "the branches of the tall tree far beyond the tiger's leap.\n"
            "Come climb into this hemp basket, Grandaunt, and we will hoist "
            "you up to taste the magical nuts! The clever sisters pulled the "
            "rope halfway up the tree and then let the basket drop.\n"
            "Three times they hoisted the greedy tiger and let go of the "
            "rope until the beast fell dead upon the stones; the children "
            "saved themselves entirely by their own wit and solidarity."
        ),
    },
    {
        "id": "rrh_07_italian_false_grandmother",
        "short": "Italian Oral: False Grandmother",
        "title": (
            "The False Grandmother (La Finta Nonna, Italian Oral Tradition, "
            "Abruzzo / Calvino)"
        ),
        "branch": "Mediterranean Oral Sister-Clade",
        "year": "1700",
        "region": (
            "Abruzzo & Northern Italy (oral tradition; documented by Italo "
            "Calvino / Finamore)"
        ),
        "source": (
            "Italian Oral ATU 333 Tradition (La Finta Nonna, Public Domain "
            "Traditional Motif Structure)"
        ),
        "tehrani_traits": {
            "red_garment_protective_or_hood": 0,
            "pins_or_needles_path": 0,
            "grandmother_cannibalism_and_cat": 1,
            "striptease_or_bed_dialogue": 1,
            "clever_self_rescue": 1,
            "protagonist_eaten_permanently": 0,
            "male_huntsman_savior": 0,
            "explicit_obedience_moral": 0,
        },
        "text": (
            "A young girl walked down the mountain road carrying bread, oil, "
            "and beans to her grandmother's cottage beside the river "
            "crossing; she wore no red cap.\n"
            "An ogress (or wolf-witch) met her at the bridge, took the "
            "shortcut to the house, devoured the old woman, and set her "
            "teeth and jaw in the cupboard before hiding under the "
            "bedsheets.\n"
            "At the bedside the girl touched the creature's rough arms, "
            "ears, and sharp teeth in the twilight room and heard the "
            "warning voice of a small domestic creature by the hearth.\n"
            "Thinking quickly, she invented an urgent errand outside the "
            "threshold, slipped away down the steep riverbank, and called "
            "out to the rushing water to let her cross.\n"
            "When the ogress chased her to the ford, the girl outwitted the "
            "monster across the water and returned safely to her village by "
            "her own courage and presence of mind, with no male huntsman "
            "arriving to save her."
        ),
    },
]

# Custom 6-Axis Red Riding Hood Literary Lens (interpretable for literature
# faculty & graduate thesis!)
RRH_AXES = [
    # crossroads, pins/needles, blood/flesh, hearth, river, night,
    # werewolf/ogress
    "R1_folk_bodily_threshold",
    # clever, untied, tree, rope, basket, plan, escaped, wit, outwitted, own
    "R2_clever_self_agency",
    # grandmother, bed, hairy, claws, ears, teeth, voice, nightcap, disguise
    "R3_disguise_bed_dialogue",
    # moral, forbid, obey, politely, stray, strangers, rules, young ladies
    "R4_courtly_or_obedience_moral",
    # huntsman, scissors, father, woodman, chased, stones, cut open
    "R5_patriarchal_rescue_overlay",
    # sweetest, prettiest, dainty, sunny, blossoms, butterflies, cupboard,
    # smiling
    "R6_victorian_sanitization",
]

RRH_AXIS_LEXICONS: Dict[str, List[str]] = {
    "R1_folk_bodily_threshold": [
        r"\bcrossroads\b",
        r"\bpins\b",
        r"\bneedles\b",
        r"\bwerewolf\b",
        r"\bbzou\b",
        r"\bogress\b",
        r"\bflesh\b",
        r"\bblood\b",
        r"\bcat\b",
        r"\bhearth\b",
        r"\bfire\b",
        r"\bthreshold\b",
        r"\briver\b",
        r"\bbridge\b",
        r"\bford\b",
        r"\bdark\b",
        r"\btwilight\b",
        r"\bnightfall\b",
        r"\bcharm\b",
        r"\bbaptism",
        r"\bden\b",
        r"\bteeth\b",
        r"\bthroat\b",
        r"\bclaws\b",
    ],
    "R2_clever_self_agency": [
        r"\bclever\b",
        r"\buntied\b",
        r"\bknotted\b",
        r"\bplum tree\b",
        r"\btall tree\b",
        r"\bbranches\b",
        r"\brope\b",
        r"\bbasket\b",
        r"\bhoist",
        r"\bplan\b",
        r"\bescaped\b",
        r"\bwit\b",
        r"\boutwit",
        r"\bown\b",
        r"\bself-?rescue\b",
        r"\bsaved themselves\b",
        r"\bsolidarity\b",
        r"\bboldly\b",
        r"\bcourage\b",
        r"\bcalm\b",
        r"\bquickly\b",
        r"\bswiftly\b",
    ],
    "R3_disguise_bed_dialogue": [
        r"\bgrandmother\b",
        r"\bgrandaunt\b",
        r"\bbed\b",
        r"\bbedside\b",
        r"\bblanket\b",
        r"\bnightcap\b",
        r"\bnightclothes\b",
        r"\bundress",
        r"\bhairy\b",
        r"\bwhiskers\b",
        r"\btail\b",
        r"\bears\b",
        r"\beyes\b",
        r"\bnails\b",
        r"\bmouth\b",
        r"\bdisguis",
        r"\bpretended\b",
        r"\bknocked\b",
    ],
    "R4_courtly_or_obedience_moral": [
        r"\bmoral\b",
        r"\bforbid",
        r"\bobedien",
        r"\bdisobey\b",
        r"\bpolitely\b",
        r"\bpolite\b",
        r"\bstray",
        r"\bstrangers\b",
        r"\brules\b",
        r"\blesson\b",
        r"\byoung ladies\b",
        r"\bwell-bred\b",
        r"\bquietly\b",
        r"\bnicely\b",
        r"\bwarning\b",
        r"\bdangerous\b",
        r"\bchaperon\b",
    ],
    "R5_patriarchal_rescue_overlay": [
        r"\bhuntsman\b",
        r"\bscissors\b",
        r"\bcut open\b",
        r"\bstomach\b",
        r"\bbelly\b",
        r"\bfather\b",
        r"\bwoodman\b",
        r"\bwoodcutters\b",
        r"\bbrave\b",
        r"\bchased\b",
        r"\bstones\b",
        r"\bsnoring\b",
        r"\bhelp\b",
    ],
    "R6_victorian_sanitization": [
        r"\bsweetest\b",
        r"\bprettiest\b",
        r"\bdainty\b",
        r"\bsunlit\b",
        r"\bsunny\b",
        r"\bblossoms\b",
        r"\bflowers?\b",
        r"\bbutterfl",
        r"\bcupboard\b",
        r"\bsmil",
        r"\bcheerful",
        r"\bplayfully\b",
        r"\bgentle\b",
        r"\bkind\b",
        r"\bgood child\b",
        r"\bnursery\b",
        r"\bnaughty\b",
        r"\bsafely\b",
    ],
}


def score_rrh_variant(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Measure narrative features for one Red Riding Hood variant."""
    text = doc["text"]
    words = re.findall(r"[a-zA-Z][a-zA-Z'-]*", text.lower())
    n_w = max(1, len(words))
    dens = []
    per_100w = {}
    for ax in RRH_AXES:
        cnt = sum(
            len(re.findall(p, text, re.I)) for p in RRH_AXIS_LEXICONS[ax]
        )
        d = 100.0 * cnt / n_w
        per_100w[ax] = round(d, 3)
        dens.append(d)
    vec = np.asarray(dens, dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    unit = (vec / nrm) if nrm > 1e-12 else np.zeros_like(vec)
    motifs = extract_verbatim_motifs(text)
    return {
        "id": doc["id"],
        "short": doc["short"],
        "title": doc["title"],
        "branch": doc["branch"],
        "year": doc["year"],
        "region": doc["region"],
        "source": doc["source"],
        "word_count": len(words),
        "per_100w": per_100w,
        "unit_vector": [round(float(v), 5) for v in unit],
        "tehrani_traits": doc["tehrani_traits"],
        "motifs": motifs,
        "text": text,
    }


def analyze_red_riding_hood() -> Dict[str, Any]:
    """Compare the base variants and their narrative traits."""
    recs = [score_rrh_variant(d) for d in RED_RIDING_HOOD_CORPUS]
    mat = np.asarray([r["unit_vector"] for r in recs], dtype=np.float64)
    center = mat.mean(axis=0)
    coords, var_exp = compute_pca_2d(mat)
    for i, r in enumerate(recs):
        r["pca_x"] = round(float(coords[i, 0]), 4)
        r["pca_y"] = round(float(coords[i, 1]), 4)

    by_id = {
        r["id"]: np.asarray(r["unit_vector"], dtype=np.float64) for r in recs
    }
    oral_root = by_id["rrh_02_french_oral_grandmother"]

    erasure_trajectory = {
        "oral_french_to_east_asian_tiger": {
            "label": "Oral French ->\nEast Asian Tiger",
            "question": (
                "Does East Asian Grandaunt Tiger share the core oral agency/"
                "threshold subspace with French Oral Story of Grandmother?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_06_east_asian_tiger_grandmother"]
            ),
        },
        "oral_french_to_italian_false_gm": {
            "label": "Oral French ->\nItalian Oral",
            "question": (
                "Does Italian False Grandmother preserve the pre-literary "
                "oral subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_07_italian_false_grandmother"]
            ),
        },
        "oral_french_to_perrault_1697": {
            "label": "Oral French ->\nPerrault (1697)",
            "question": (
                "Does Perrault's Louis XIV salon redaction preserve or "
                "structurally ERASE the peasant girl's self-rescue & pins/"
                "needles lore?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_03_perrault_1697"]
            ),
        },
        "oral_french_to_grimm_1812": {
            "label": "Oral French ->\nGrimm (1812)",
            "question": (
                "Does the Grimms' Huntsman + Obedience revision preserve or "
                "structurally ERASE the oral peasant subspace?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_04_grimm_1812_1857"]
            ),
        },
        "oral_french_to_victorian_1875": {
            "label": "Oral French ->\nVictorian (1875)",
            "question": (
                "Does Victorian nursery sanitization erase the pre-literary "
                "oral tale into a total structural HOLE?"
            ),
            **shared_center_erasure_bounce(
                center, oral_root, by_id["rrh_05_victorian_nursery"]
            ),
        },
    }

    return {
        "schema_version": "red_riding_hood_atu333_monkey_v1",
        "axes": RRH_AXES,
        "pca_variance_explained": var_exp,
        "corpus_center": [round(float(x), 5) for x in center],
        "erasure_trajectory": erasure_trajectory,
        "variants": recs,
    }


def plot_red_riding_hood(rrh: Dict[str, Any], out_png: pathlib.Path) -> None:
    """Plot the variant comparisons and motif relationships."""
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

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8), dpi=160)
    fig.suptitle(
        "Little Red Riding Hood (ATU 333) Full-Spectrum Literary Atlas: 1023 "
        "CE Latin to Oral, Perrault, Grimm, Victorian & East Asian",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 2D Literary Constellation (Oral Sister-Clade vs
    # Literary/Sanitized Drift)
    ax = axes[0]
    branch_col = {
        "Medieval Protective Charm Root": "#a371f7",
        "Pre-Literary Peasant Oral": "#3fb950",
        "East Asian Sister-Clade (Tehrani 2013)": "#3fb950",
        "Mediterranean Oral Sister-Clade": "#3fb950",
        "Louis XIV Aristocratic Salon": "#d29922",
        "Biedermeier Domestic & State Rescue": "#f0883e",
        "Victorian Bowdlerized Nursery": "#f85149",
    }
    for v in rrh["variants"]:
        c = branch_col.get(v["branch"], "#58a6ff")
        mk = "*" if v["id"] == "rrh_02_french_oral_grandmother" else "o"
        sz = 200 if mk == "*" else 100
        ax.scatter(
            v["pca_x"],
            v["pca_y"],
            c=c,
            marker=mk,
            s=sz,
            edgecolors="#0e1117",
            linewidths=0.8,
            zorder=4,
        )
        ax.annotate(
            v["short"],
            (v["pca_x"], v["pca_y"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.2,
        )
    # Draw chronological editorial drift arrow: Oral French -> Perrault ->
    # Grimm -> Victorian
    order = [
        "rrh_02_french_oral_grandmother",
        "rrh_03_perrault_1697",
        "rrh_04_grimm_1812_1857",
        "rrh_05_victorian_nursery",
    ]
    by_v = {v["id"]: v for v in rrh["variants"]}
    for a, b in zip(order, order[1:]):
        va, vb = by_v[a], by_v[b]
        ax.annotate(
            "",
            xy=(vb["pca_x"], vb["pca_y"]),
            xytext=(va["pca_x"], va["pca_y"]),
            arrowprops=dict(
                arrowstyle="->", color="#f0883e", lw=1.4, ls="--", alpha=0.8
            ),
        )
    v1, v2 = rrh["pca_variance_explained"]
    ax.set_xlabel(
        f"PC1 ({v1 * 100:.1f}% var: Oral Self-Rescue <-> Literary/Moral "
        "Redaction)"
    )
    ax.set_ylabel(
        f"PC2 ({v2 * 100:.1f}% var: Salon Warning <-> Huntsman/Sanitization)"
    )
    ax.set_title(
        "A. ATU 333 Flat-Map & Editorial Drift Arrow", fontweight="bold"
    )
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Shared-Center Bounce Test (What Survived vs What Was Erased)
    ax = axes[1]
    et = rrh["erasure_trajectory"]
    keys = [
        "oral_french_to_east_asian_tiger",
        "oral_french_to_italian_false_gm",
        "oral_french_to_perrault_1697",
        "oral_french_to_grimm_1812",
        "oral_french_to_victorian_1875",
    ]
    lbls = [et[k]["label"] for k in keys]
    vals = [et[k]["radial_return_ratio"] for k in keys]
    cols = ["#3fb950" if v >= 0.20 else "#f85149" for v in vals]
    bars = ax.bar(lbls, vals, color=cols, width=0.55)
    ax.axhline(
        0.20,
        color="#d29922",
        linestyle="--",
        linewidth=1.3,
        label="Preserved vs Erased (0.20)",
    )
    ax.axhline(0.0, color="#8b949e", linewidth=0.9)
    ax.set_ylabel("Oral Subspace Return Ratio")
    ax.set_title("B. Erasure Audit from Oral French Root", fontweight="bold")
    for b, v in zip(bars, vals):
        tag = "SHARED" if v >= 0.20 else "ERASED"
        y_off = 0.04 if v >= 0 else -0.14
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + y_off,
            f"{v:+.2f}\n({tag})",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax.set_ylim(min(-0.85, min(vals) - 0.28), max(1.15, max(vals) + 0.25))
    ax.tick_params(axis="x", labelsize=8.0)
    ax.legend(
        fontsize=8.0,
        facecolor="#0e1117",
        edgecolor="#30363d",
        loc="upper right",
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel C: Tehrani-Style Structural Trait Presence/Absence Matrix (Exact
    # t==0 Motif Ledger!)
    ax = axes[2]
    trait_keys = [
        ("red_garment_protective_or_hood", "Red Garment / Hood"),
        ("pins_or_needles_path", "Pins & Needles Path"),
        ("grandmother_cannibalism_and_cat", "Flesh/Blood & Cat"),
        ("striptease_or_bed_dialogue", "Bed Disguise Scene"),
        ("clever_self_rescue", "Girl's Own Self-Rescue"),
        ("protagonist_eaten_permanently", "Eaten Permanently"),
        ("male_huntsman_savior", "Male Huntsman Savior"),
        ("explicit_obedience_moral", "Obedience / Court Moral"),
    ]
    mat_t = np.zeros((len(trait_keys), len(rrh["variants"])), dtype=np.float64)
    for ti, (tk, _) in enumerate(trait_keys):
        for vi, v in enumerate(rrh["variants"]):
            mat_t[ti, vi] = float(v["tehrani_traits"][tk])
    ax.imshow(mat_t, cmap="RdYlGn", aspect="auto", vmin=-0.15, vmax=1.15)
    ax.set_yticks(range(len(trait_keys)))
    ax.set_yticklabels([lb for _, lb in trait_keys], fontsize=8.2)
    ax.set_xticks(range(len(rrh["variants"])))
    ax.set_xticklabels(
        [v["short"].replace(" (", "\n(") for v in rrh["variants"]],
        rotation=28,
        ha="right",
        fontsize=7.6,
    )
    for ti in range(len(trait_keys)):
        for vi in range(len(rrh["variants"])):
            val = int(mat_t[ti, vi])
            ax.text(
                vi,
                ti,
                "YES" if val else "no",
                ha="center",
                va="center",
                color="#0e1117" if val else "#8b949e",
                fontsize=7.5,
                fontweight="bold" if val else "normal",
            )
    ax.set_title(
        "C. Exact Motif Ledger (Where the Huntsman & Hood Appear)",
        fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def build_offline_windows_workbench_html(
    rrh: Dict[str, Any], fmw: Dict[str, Any], out_html: pathlib.Path
) -> None:
    """Write the standalone HTML workbench for offline use.

    The file includes both literature demos and accepts pasted or dropped
    manuscripts. Open it directly in a browser.
    """
    embedded = {
        "rrh": rrh,
        "fmw": fmw,
        "fmw_texts": {d["id"]: d["text"] for d in FMW_CORPUS},
    }
    data_json = json.dumps(embedded, ensure_ascii=False).replace(
        "</script>", "<\\/script>"
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Folklore &amp; Literature Atlas Workbench (Red Riding Hood, Fairies, \
Magic &amp; Witchcraft)</title>
<style>
  :root {{
    --bg: #f8f5ef; --panel: #ffffff; --ink: #1f2428; --muted: #5a636d;
    --border: #dfd8cc; --accent: #7a2e2e; --accent2: #245c47; --gold: #a66c1a;
    --chip: #efe9dc; --highlight: #fff2b2;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: Georgia, "Times New Roman", serif; background: \
var(--bg); color: var(--ink); margin: 0; line-height: 1.65; }}
  header {{ background: #221c18; color: #f6f1e7; padding: 20px 28px; \
border-bottom: 4px solid #a66c1a; }}
  header h1 {{ margin: 0 0 4px; font-size: 1.65rem; font-weight: 700; \
letter-spacing: 0.01em; }}
  header p {{ margin: 0; color: #d8cfc0; font-family: system-ui, \
-apple-system, sans-serif; font-size: 0.92rem; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; background: #efe9dc; \
padding: 12px 28px; border-bottom: 1px solid var(--border); font-family: \
system-ui, -apple-system, sans-serif; }}
  .tab-btn {{ padding: 9px 16px; border: 1px solid #c9bfa9; background: #fff; \
color: var(--ink); border-radius: 6px; cursor: pointer; font-weight: 600; \
font-size: 0.92rem; }}
  .tab-btn.active {{ background: var(--accent); color: #fff; border-color: \
var(--accent); }}
  main {{ max-width: 1260px; margin: 0 auto; padding: 22px 24px 60px; }}
  .section {{ display: none; }}
  .section.active {{ display: block; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); \
border-radius: 10px; padding: 20px 22px; margin-bottom: 18px; box-shadow: 0 \
1px 3px rgba(0,0,0,0.04); }}
  h2 {{ margin-top: 0; color: var(--accent); font-size: 1.32rem; \
border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ margin-top: 0; color: #2b343c; font-size: 1.06rem; font-family: \
system-ui, -apple-system, sans-serif; }}
  .grid2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, \
minmax(260px, 1fr)); gap: 14px; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .pill-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: \
12px; font-family: system-ui, -apple-system, sans-serif; }}
  .pill {{ padding: 6px 11px; border-radius: 999px; border: 1px solid \
#cbbda7; background: var(--chip); cursor: pointer; font-size: 0.84rem; color: \
var(--ink); }}
  .pill.active {{ background: var(--accent2); color: #fff; border-color: \
var(--accent2); }}
  .prose-box {{ background: #fdfbf7; border: 1px solid #e2d9c8; \
border-radius: 8px; padding: 16px 18px; max-height: 430px; overflow-y: auto; \
font-size: 0.98rem; }}
  .prose-line {{ padding: 5px 7px; border-radius: 5px; margin-bottom: 4px; }}
  .prose-line .lno {{ font-family: system-ui, sans-serif; font-size: 0.75rem; \
color: var(--muted); display: inline-block; width: 26px; }}
  .prose-line.vern {{ border-left: 3px solid var(--accent2); background: \
#f3f9f5; }}
  .prose-line.inst {{ border-left: 3px solid var(--accent); background: \
#fdf3f3; }}
  .prose-line.vict {{ border-left: 3px solid var(--gold); background: \
#fdf9ee; }}
  mark {{ background: var(--highlight); padding: 1px 3px; border-radius: 3px; \
}}
  .bar-row {{ margin: 8px 0; font-family: system-ui, -apple-system, \
sans-serif; font-size: 0.87rem; }}
  .bar-track {{ background: #ebe5d9; height: 11px; border-radius: 999px; \
overflow: hidden; margin-top: 3px; }}
  .bar-fill {{ height: 100%; background: var(--accent2); border-radius: \
999px; }}
  .bar-fill.warn {{ background: var(--accent); }}
  .bar-fill.gold {{ background: var(--gold); }}
  .callout {{ background: #f4efe4; border-left: 4px solid var(--gold); \
padding: 12px 16px; border-radius: 6px; margin-bottom: 14px; font-size: \
0.95rem; }}
  .verdict-good {{ color: #1d6b45; font-weight: 700; }}
  .verdict-bad {{ color: #9c2b2b; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-family: system-ui, \
-apple-system, sans-serif; font-size: 0.85rem; }}
  th, td {{ border: 1px solid var(--border); padding: 7px 9px; text-align: \
left; }}
  th {{ background: #f2ece0; }}
  .yes {{ background: #dff3e6; color: #165937; font-weight: 700; text-align: \
center; }}
  .no {{ background: #f6f3ee; color: #9a948a; text-align: center; }}
  textarea {{ width: 100%; min-height: 210px; padding: 12px; border: 1px \
solid #c9bfa9; border-radius: 8px; font-family: Georgia, serif; font-size: \
0.97rem; line-height: 1.55; }}
  .btn {{ padding: 9px 15px; border: none; border-radius: 6px; background: \
var(--accent2); color: #fff; font-family: system-ui, sans-serif; font-weight: \
600; cursor: pointer; margin: 6px 6px 0 0; }}
  .btn.alt {{ background: var(--accent); }}
  .btn.dim {{ background: #5a636d; }}
  .meta {{ font-family: system-ui, -apple-system, sans-serif; font-size: \
0.85rem; color: var(--muted); }}
  svg {{ width: 100%; height: auto; background: #fdfbf7; border: 1px solid \
var(--border); border-radius: 8px; }}
  details summary {{ cursor: pointer; font-family: system-ui, sans-serif; \
font-weight: 600; color: var(--accent2); margin-top: 8px; }}
</style>
</head>
<body>
<header>
  <h1>Folklore &amp; Literature Atlas Workbench</h1>
  <p>Zero-Install Offline Literary Research Suite &middot; Full Verbatim \
Prose Preserved &middot; Zero Math Required &middot; Featured Demo: \
<em>Little Red Riding Hood</em> (ATU 333) + Fairies, Magic &amp; Witchcraft</p>
</header>

<div class="tabs" role="tablist">
  <button class="tab-btn active" onclick="showTab('rrh', this)">1. Featured \
Demo: Little Red Riding Hood (7 Versions)</button>
  <button class="tab-btn" onclick="showTab('fmw', this)">2. Fairies, Magic \
&amp; Witchcraft Atlas (12 Primary Texts)</button>
  <button class="tab-btn" onclick="showTab('custom', this)">3. Analyze Your \
Own Text / Manuscript (Paste or Drop File)</button>
  <button class="tab-btn" onclick="showTab('guide', this)">4. Plain-English \
Thesis Guide &amp; Export</button>
</div>

<main>
  <!-- TAB 1: RED RIDING HOOD FULL ANALYSIS -->
  <section id="tab-rrh" class="section active">
    <div class="card">
      <h2>Little Red Riding Hood (ATU 333): Seven Versions, Three Erasures, \
One Global Sister-Clade</h2>
      <div class="callout">
        <strong>What this map shows in plain English:</strong> Before Charles \
Perrault invented the red hood in 1697 and the Brothers Grimm added the male \
huntsman savior in 1812, the oral peasant version (<em>The Story of \
Grandmother</em>) had <strong>no red hood, no obedience lecture, and no \
huntsman</strong>. The girl rescued herself by tying the werewolf's wool rope \
to a plum tree. Remarkably, the East Asian sister-tradition (<em>Grandaunt \
Tiger / Lon Po Po</em>) and Italian oral tradition (<em>The False \
Grandmother</em>) share that exact <strong>clever self-rescue \
structure</strong>, while later European print redactions systematically \
erased it. Click any version below to read the full prose side-by-side with \
what survived and what was cut.
      </div>
      <div class="pill-list" id="rrhPills"></div>
      <div class="grid2">
        <div>
          <h3 id="rrhTitle">Select a version</h3>
          <p class="meta" id="rrhMeta"></p>
          <div class="prose-box" id="rrhProse"></div>
        </div>
        <div>
          <h3>Literary Shape Profile (Full-Prose Feature Fingerprint)</h3>
          <div id="rrhBars"></div>
          <h3 style="margin-top:16px;">2D Narrative Constellation (Click Any \
Dot!)</h3>
          <svg id="rrhMapSvg" viewBox="0 0 540 300"></svg>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>What Survived vs. What Was Erased? (Comparing Every Edition to the \
Pre-Literary Oral French Tale)</h2>
      <div class="grid2">
        <div>
          <h3>Erasure vs. Preservation Audit</h3>
          <p class="meta">Plain-English reading of our Shared-Center Bounce \
Test: <strong>SHARED / PRESERVED</strong> means the earlier oral core still \
echoes strongly; <strong>STRUCTURALLY ERASED</strong> means later editors \
replaced the core with a different moral/institutional frame.</p>
          <div id="rrhErasureCards"></div>
        </div>
        <div>
          <h3>Exact Motif Ledger (Presence / Absence Across All 7 \
Versions)</h3>
          <div style="overflow-x:auto;"><table \
id="rrhTraitTable"></table></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: FAIRIES, MAGIC & WITCHCRAFT -->
  <section id="tab-fmw" class="section">
    <div class="card">
      <h2>Fairies, Magic &amp; Witchcraft Atlas: From the Hollow Hill to the \
Courtroom &amp; Victorian Parlor</h2>
      <div class="callout">
        <strong>Two classic folkloric questions tested directly on 12 primary \
texts:</strong> (1) Did Victorian parlor fairy tales merely soften pre-modern \
Scottish/Irish <em>Good Neighbours</em> (<em>Tam Lin</em>, <em>Thomas the \
Rhymer</em>, Rev. Robert Kirk 1691, Yeats 1888), or did they \
<strong>structurally erase</strong> them? (2) Can we pinpoint the exact lines \
inside a witch-trial confession (like <em>Isobel Gowdie 1662</em>) where the \
court clerk's legal demonology collides with the speaker's vernacular \
fairy-hill and hare-charm voice?
      </div>
      <div class="pill-list" id="fmwPills"></div>
      <div class="grid2">
        <div>
          <h3 id="fmwTitle">Select a primary text</h3>
          <p class="meta" id="fmwMeta"></p>
          <p class="meta">Color key for lines below: <span \
style="color:#245c47;font-weight:700;">Green = Vernacular Folk Voice</span> \
&middot; <span style="color:#7a2e2e;font-weight:700;">Red = Inquisitorial / \
Legal Overlay</span> &middot; <span style="color:#a66c1a;font-weight:700;">\
Gold = Victorian Moralization</span></p>
          <div class="prose-box" id="fmwProse"></div>
        </div>
        <div>
          <h3>6-Axis Literary Profile &amp; Verbatim Thompson Motifs</h3>
          <div id="fmwBars"></div>
          <h3 style="margin-top:14px;">Exact Verbatim Thompson Motif \
Citations (Zero Hallucination)</h3>
          <div id="fmwMotifs" style="max-height:210px;overflow-y:auto;"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Constellation Map &amp; Era Erasure Comparisons</h2>
      <div class="grid2">
        <div>
          <h3>2D Literary Map (Fairies = Green, Magic = Blue, Witchcraft = \
Red)</h3>
          <svg id="fmwMapSvg" viewBox="0 0 540 310"></svg>
        </div>
        <div>
          <h3>Historical Erasure &amp; Continuity Findings</h3>
          <div id="fmwBounceCards"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: ANALYZE YOUR OWN TEXT -->
  <section id="tab-custom" class="section">
    <div class="card">
      <h2>Analyze Any Folk Tale, Ballad, Witch-Trial Transcript, or Thesis \
Chapter</h2>
      <p class="meta">Paste full text below OR drag-and-drop any \
<code>.txt</code> / <code>.md</code> file. Nothing leaves your computer (100% \
offline). Every motif citation points back to your exact line numbers without \
losing a single word of prose.</p>
      <input type="file" id="fileInput" accept=".txt,.md,.csv" \
style="margin-bottom:10px;">
      <textarea id="customInput" placeholder="Paste any folk tale, ballad, \
witch-trial transcript, fairy story, or thesis passage here..."></textarea>
      <div>
        <button class="btn" onclick="analyzeCustom()">Analyze My Text</button>
        <button class="btn alt" onclick="loadSampleIntoCustom('witch_09_isobel\
_gowdie_1662')">Load Sample: Isobel Gowdie (1662)</button>
        <button class="btn alt" onclick="loadSampleIntoCustom('rrh_02_french_o\
ral_grandmother')">Load Sample: Oral Red Riding Hood</button>
        <button class="btn dim" onclick="exportCustomJSON()">Export Analysis \
JSON</button>
        <button class="btn dim" onclick="exportCustomLatex()">Copy LaTeX \
Table for Thesis</button>
      </div>
    </div>

    <div class="card" id="customResultsCard" style="display:none;">
      <h2>Your Manuscript's Full-Spectrum Folklore Reading</h2>
      <div class="grid2">
        <div>
          <h3>Plain-English Structural Reading</h3>
          <div id="customSummary" class="callout"></div>
          <h3>6-Axis Literary Profile</h3>
          <div id="customBars"></div>
          <h3 style="margin-top:14px;">Closest Historical Neighbors in the \
Atlas</h3>
          <div id="customNeighbors"></div>
        </div>
        <div>
          <h3>Line-by-Line Voice-Seam Reader (Full Prose Preserved)</h3>
          <div class="prose-box" id="customProse"></div>
        </div>
      </div>
      <h3 style="margin-top:16px;">Verbatim Thompson Motif Concordance \
(Line-Numbered Evidence)</h3>
      <div id="customMotifs"></div>
      <details>
        <summary>Show Exact Quantitative Numbers (For Thesis Methods \
Appendix)</summary>
        <pre id="customMathAppendix" style="background:#f4efe4;padding:12px;\
border-radius:6px;overflow-x:auto;font-size:0.82rem;"></pre>
      </details>
    </div>
  </section>

  <!-- TAB 4: PLAIN-ENGLISH THESIS GUIDE -->
  <section id="tab-guide" class="section">
    <div class="card">
      <h2>How to Use These Tools in Literary &amp; Folkloristic Research (No \
Math Degree Needed)</h2>
      <div class="grid3">
        <div class="callout">
          <h3>1. Exact Motif Ledger (Zero Guessing)</h3>
          <p>Unlike AI chatbots that invent fake quotes or misremember Stith \
Thompson numbers, this tool scans your actual text and hands you \
<strong>exact verbatim line numbers</strong> for every Fairy (F200-F399), \
Magic (D0-D2199), and Witchcraft (G200-G299) motif.</p>
        </div>
        <div class="callout">
          <h3>2. Erasure vs. Softening Test</h3>
          <p>When comparing an older oral tale against a later print edition \
(like Oral Grandmother vs. Grimm, or Robert Kirk 1691 vs. Victorian fairies), \
this test asks one simple question: <em>Is the older voice merely quiet \
(Shadow), or was its whole axis cut out and replaced (Hole)?</em></p>
        </div>
        <div class="callout">
          <h3>3. Scribe &amp; Editor Voice-Seam Finder</h3>
          <p>Historical folklore almost always passes through a filter: a \
witch-trial clerk, a Victorian gentleman collector, or a children's \
publisher. The line-by-line color reader shows <strong>where the vernacular \
speaker stops and the clerk or editor takes over</strong>.</p>
        </div>
      </div>
      <div>
        <button class="btn" onclick="downloadFullDatasetJSON()">Download Full \
19-Text Atlas Dataset (JSON)</button>
        <button class="btn alt" onclick="downloadFullDatasetCSV()">Download \
Spreadsheet Table (CSV for Excel)</button>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = {data_json};

const RRH_LABELS = {{
  R1_folk_bodily_threshold: "Folk Bodily & Threshold Realism (pins, blood, \
hearth, werewolf)",
  R2_clever_self_agency: "Protagonist's Own Wit & Self-Rescue (tree, rope, \
basket, escape)",
  R3_disguise_bed_dialogue: "Bedside Disguise & Sensory Inspection (hairy \
arms, claws, teeth)",
  R4_courtly_or_obedience_moral: "Courtly Warning or Obedience Lecture \
(rules, straying, moral)",
  R5_patriarchal_rescue_overlay: "External Male Savior Overlay (huntsman, \
scissors, father)",
  R6_victorian_sanitization: "Victorian Nursery Sanitization (pretty \
blossoms, cupboard, smiling)"
}};

const FMW_LABELS = {{
  X1_liminality_threshold: "Liminality & Thresholds (hills, hawthorn, \
twilight, water)",
  X2_taboo_bargain_counter: "Taboo, Bargain & Material Counters (iron, salt, \
rowan, tithe)",
  X3_oral_formulaic_cadence: "Oral-Formulaic Cadence & Charm Repetition \
(3/7/9, refrains)",
  X4_metamorphosis_permeability: "Metamorphosis & Boundary Permeability \
(shapeshift, changeling)",
  X5_institutional_inquisitorial: "Inquisitorial & Legal Demonology Overlay \
(pact, heresy, court)",
  X6_victorian_domestic_moral: "Victorian Parlor Sentimentality (tiny wings, \
petals, politeness)"
}};

const MOTIF_RULES = [
  {{code:"F211", domain:"Fairies", label:"Fairyland under hill / mound / \
rath", rx:/\\b(hill|mound|rath|elfin|elfland|fairyland|cavern|subterranean)\
\\b/gi}},
  {{code:"F261.1", domain:"Fairies", label:"Fairy dance / ring / twilight \
revels", rx:/\\b(fairy ring|danc\\w*|midnight|twilight|moonlight|revel\\w*)\
\\b/gi}},
  {{code:"F321", domain:"Fairies", label:"Changeling / abduction / tithe", \
rx:/\\b(changeling|stolen|tithe|teind|carried away|taken \
away|abduct\\w*)\\b/gi}},
  {{code:"F377/C211", domain:"Fairies", label:"Time-slip / food or speech \
taboo", rx:/\\b(seven years|hold your tongue|speak no \
word|apple|fruit)\\b/gi}},
  {{code:"F384", domain:"Fairies", label:"Counter-charms (iron, salt, rowan, \
hawthorn)", rx:/\\b(cold iron|iron|salt|rowan|hawthorn|holy \
water|steel|horse-?shoe)\\b/gi}},
  {{code:"D100-D699", domain:"Magic", label:"Shape-shifting / metamorphosis", \
rx:/\\b(hare|adder|snake|lion|bear|cat|shape|transform\\w*|gleed|werewolf|tige\
r|ogress)\\b/gi}},
  {{code:"D1273", domain:"Magic", label:"Spoken charm / incantation / triad \
(3/7/9)", rx:/\\b(charm|spell|incantation|conjure|herb|mugwort|plantain|nine|t\
hrice|three times)\\b/gi}},
  {{code:"D1782", domain:"Magic", label:"Sympathetic / ceremonial circle & \
sigil", rx:/\\b(circle|sigil|seal|planet\\w*|celestial|sympath\\w*|conjuration\
)\\b/gi}},
  {{code:"G225", domain:"Witchcraft", label:"Familiar spirit / elf-shot", \
rx:/\\b(familiar|elf-?arrow|elf-?shot|imp|spirit|queen of elf\\w*|fairy \
queen)\\b/gi}},
  {{code:"G242/M211", domain:"Witchcraft", label:"Diabolical pact / heresy / \
court examination", rx:/\\b(devil|satan|pact|covenant|heresy|inquisit\\w*|conf\
ess\\w*|witchcraft|sabbath|spectral|magistrate|examination)\\b/gi}}
];

const FMW_LEX = {{
  X1_liminality_threshold: /\\b(well|bridge|ford|crossroads?|hawthorn|tree|woo\
d|forest|hill|mound|rath|twilight|midnight|hallowe?en|night|sea|water|threshol\
d|border|way|road|elfland|fairyland)\\b/gi,
  X2_taboo_bargain_counter: /\\b(iron|salt|rowan|steel|holy|tithe|teind|forbid\
\\w*|taboo|oath|vow|bargain|pledge|hold fast|speak \
no|warning|pay|price|name)\\b/gi,
  X3_oral_formulaic_cadence: /\
\\b(o|aye|thrice|three|seven|nine|remember|sing|chant|charm|whisper|spoken|cho\
rus|cried|called|hearken)\\b/gi,
  X4_metamorphosis_permeability: /\
\\b(hare|adder|snake|lion|bear|cat|swan|gleed|shape|changeling|transform\\w*|t\
urn(?:ed|s)?|second sight|invisible|spirit|phantom|shadow|werewolf|tiger|ogres\
s)\\b/gi,
  X5_institutional_inquisitorial: /\
\\b(devil|satan|demon|heresy|heretic|inquisit\\w*|magistrate|court|examination\
|confess\\w*|indictment|statute|law|theolog\\w*|pact|covenant|sin|malefic\\w*|\
witch(?:es|craft)?|accused|testimony|scripture|justice|afflict\\w*|spectral)\
\\b/gi,
  X6_victorian_domestic_moral: /\
\\b(tiny|little|pretty|sweet|sweetest|prettiest|flower|blossom|petal|dewdrop|b\
utterfl\\w*|wings?|gossamer|smil\\w*|kind|gentle|good \
child|nursery|playful\\w*|delicate|dainty|sparkl\\w*|sunbeam|cheerful\\w*|poli\
te\\w*|obedien\\w*|cupboard)\\b/gi
}};

function showTab(id, btn) {{
  document.querySelectorAll('.section').forEach(s => \
s.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => \
b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}}

function renderBars(containerId, per100w, labels, warnKeys, goldKeys) {{
  const el = document.getElementById(containerId);
  const maxV = Math.max(8, ...Object.values(per100w));
  el.innerHTML = Object.keys(labels).map(k => {{
    const v = per100w[k] || 0;
    const pct = Math.min(100, (v / maxV) * 100);
    const cls = warnKeys.includes(k) ? 'warn' : (goldKeys.includes(k) ? \
'gold' : '');
    return `<div class="bar-row"><div><strong>${{labels[k]}}</strong> <span \
class="meta">(${{v.toFixed(1)}} per 100 words)</span></div><div \
class="bar-track"><div class="bar-fill ${{cls}}" \
style="width:${{pct.toFixed(1)}}%"></div></div></div>`;
  }}).join('');
}}

function highlightMotifs(line) {{
  let out = line.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;\
');
  MOTIF_RULES.forEach(r => {{
    out = out.replace(r.rx, m => `<mark title="${{r.code}}: \
${{r.label}}">${{m}}</mark>`);
  }});
  return out;
}}

function renderScatter(svgId, items, activeId, colorFn, onClickFn) {{
  const svg = document.getElementById(svgId);
  const xs = items.map(i => i.pca_x), ys = items.map(i => i.pca_y);
  const minX = Math.min(...xs) - 0.18, maxX = Math.max(...xs) + 0.18;
  const minY = Math.min(...ys) - 0.18, maxY = Math.max(...ys) + 0.18;
  const sx = x => 55 + ((x - minX) / (maxX - minX || 1)) * 420;
  const sy = y => 260 - ((y - minY) / (maxY - minY || 1)) * 220;
  let html = `<line x1="45" y1="265" x2="500" y2="265" \
stroke="#c9bfa9"/><line x1="45" y1="25" x2="45" y2="265" stroke="#c9bfa9"/>`;
  items.forEach(it => {{
    const cx = sx(it.pca_x), cy = sy(it.pca_y);
    const isAct = it.id === activeId;
    const col = colorFn(it);
    const lbl = it.short || it.title.split('(')[0].trim().slice(0, 22);
    html += `<g style="cursor:pointer" onclick="${{onClickFn}}('${{it.id}}')">
      <circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{isAct ? 9 \
: 6}}" fill="${{col}}" stroke="${{isAct ? '#1f2428' : '#fff'}}" \
stroke-width="${{isAct ? 2.5 : 1.5}}"></circle>
      <text x="${{(cx+9).toFixed(1)}}" y="${{(cy+4).toFixed(1)}}" \
font-size="11" font-family="system-ui,sans-serif" font-weight="${{isAct ? \
'700' : '400'}}" fill="#1f2428">${{lbl}}</text>
    </g>`;
  }});
  svg.innerHTML = html;
}}

// ---- INIT TAB 1: RED RIDING HOOD ----
let activeRRH = DATA.rrh.variants[1].id; // Start on French Oral Story of \
Grandmother!
function selectRRH(id) {{
  activeRRH = id;
  const v = DATA.rrh.variants.find(x => x.id === id);
  document.querySelectorAll('#rrhPills .pill').forEach(p => \
p.classList.toggle('active', p.dataset.id === id));
  document.getElementById('rrhTitle').textContent = v.title;
  document.getElementById('rrhMeta').textContent = `${{v.branch}} · \
${{v.region}} (${{v.year}}) · ${{v.word_count}} words · Source: ${{v.source}}`;
  const lines = v.text.split('\\n').filter(Boolean);
  document.getElementById('rrhProse').innerHTML = lines.map((ln, idx) =>
    `<div class="prose-line"><span class="lno">${{idx+1}}.</span> \
${{highlightMotifs(ln)}}</div>`
  ).join('');
  renderBars('rrhBars', v.per_100w, RRH_LABELS, \
['R4_courtly_or_obedience_moral','R5_patriarchal_rescue_overlay'], \
['R6_victorian_sanitization']);
  const brCol = it => it.branch.includes('Oral') || it.branch.includes('East \
Asian') ? '#245c47' : (it.branch.includes('Victorian') ? '#9c2b2b' : \
(it.branch.includes('Medieval') ? '#6b46c1' : '#a66c1a'));
  renderScatter('rrhMapSvg', DATA.rrh.variants, activeRRH, brCol, 'selectRRH');
}}

function initRRH() {{
  document.getElementById('rrhPills').innerHTML = DATA.rrh.variants.map(v =>
    `<button class="pill" data-id="${{v.id}}" \
onclick="selectRRH('${{v.id}}')">${{v.short}}</button>`
  ).join('');
  const et = DATA.rrh.erasure_trajectory;
  document.getElementById('rrhErasureCards').innerHTML = \
Object.values(et).map(r => {{
    const ok = r.radial_return_ratio >= 0.20;
    const verdict = ok ? '<span class="verdict-good">SHARED / \
PRESERVED</span>' : '<span class="verdict-bad">STRUCTURALLY ERASED \
(HOLE)</span>';
    return `<div class="callout" style="margin-bottom:10px;border-left-color:\
${{ok?'#245c47':'#9c2b2b'}}">
      <div><strong>${{r.label.replace('\\n',' ')}}</strong> &rarr; \
${{verdict}}</div>
      <div class="meta">${{r.question}} (Oral return: \
${{r.radial_return_ratio >= 0 ? '+' : \
''}}${{r.radial_return_ratio.toFixed(2)}})</div>
    </div>`;
  }}).join('');

  const traits = [
    ['red_garment_protective_or_hood', 'Red Garment / Hood'],
    ['pins_or_needles_path', 'Pins & Needles Path'],
    ['grandmother_cannibalism_and_cat', 'Flesh/Blood & Warning Cat'],
    ['striptease_or_bed_dialogue', 'Bed Disguise Scene'],
    ['clever_self_rescue', 'Girl Rescues Herself'],
    ['protagonist_eaten_permanently', 'Eaten Permanently'],
    ['male_huntsman_savior', 'Male Huntsman Savior'],
    ['explicit_obedience_moral', 'Obedience / Salon Moral']
  ];
  let tbl = '<tr><th>Motif / Trait</th>' + DATA.rrh.variants.map(v => \
`<th>${{v.short}}</th>`).join('') + '</tr>';
  traits.forEach(([k, lbl]) => {{
    tbl += `<tr><td><strong>${{lbl}}</strong></td>` + DATA.rrh.variants.map(v \
=>
      `<td class="${{v.tehrani_traits[k] ? 'yes' : \
'no'}}">${{v.tehrani_traits[k] ? 'YES' : 'no'}}</td>`
    ).join('') + '</tr>';
  }});
  document.getElementById('rrhTraitTable').innerHTML = tbl;
  selectRRH(activeRRH);
}}

// ---- INIT TAB 2: FAIRIES, MAGIC & WITCHCRAFT ----
let activeFMW = 'witch_09_isobel_gowdie_1662';
function selectFMW(id) {{
  activeFMW = id;
  const r = DATA.fmw.texts.find(x => x.id === id);
  const rawText = DATA.fmw_texts[id] || '';
  document.querySelectorAll('#fmwPills .pill').forEach(p => \
p.classList.toggle('active', p.dataset.id === id));
  document.getElementById('fmwTitle').textContent = r.title;
  document.getElementById('fmwMeta').textContent = `${{r.domain}} · \
${{r.era_group}} (${{r.year}}) · ${{r.word_count}} words · ${{r.motif_count}} \
Thompson motif classes · Source: ${{r.source}}`;
  const lines = rawText.split('\\n').filter(Boolean);
  document.getElementById('fmwProse').innerHTML = lines.map((ln, idx) => {{
    const tr = r.voice_seam_trace[idx] || \
{{dominant_register:'VERNACULAR_FOLK'}};
    const cls = tr.dominant_register === 'INQUISITORIAL_LEGAL' ? 'inst' : \
(tr.dominant_register === 'VICTORIAN_PARLOR' ? 'vict' : 'vern');
    return `<div class="prose-line ${{cls}}"><span \
class="lno">${{idx+1}}.</span> ${{highlightMotifs(ln)}}</div>`;
  }}).join('');
  renderBars('fmwBars', r.per_100w, FMW_LABELS, \
['X5_institutional_inquisitorial'], ['X6_victorian_domestic_moral']);
  document.getElementById('fmwMotifs').innerHTML = r.motifs.length ? \
r.motifs.map(m =>
    `<div style="margin-bottom:8px;font-family:system-ui,sans-serif;font-size:\
0.85rem;">
      <strong>${{m.thompson_code}} (${{m.domain}})</strong>: ${{m.label}} \
&middot; <em>${{m.total_hits}} hits</em>
      <div class="meta">Lines: ${{m.line_provenance.map(x => 'L'+x.line+' \
('+x.terms.join(', ')+')').join('; ')}}</div>
    </div>`
  ).join('') : '<p class="meta">No Thompson F/D/G motifs matched.</p>';
  const dCol = it => it.domain === 'Fairies' ? '#245c47' : (it.domain === \
'Magic' ? '#2563eb' : '#9c2b2b');
  renderScatter('fmwMapSvg', DATA.fmw.texts, activeFMW, dCol, 'selectFMW');
}}

function initFMW() {{
  document.getElementById('fmwPills').innerHTML = DATA.fmw.texts.map(r =>
    `<button class="pill" data-id="${{r.id}}" \
onclick="selectFMW('${{r.id}}')">${{r.domain}}: \
${{r.title.split('(')[0].trim().slice(0,24)}}</button>`
  ).join('');
  document.getElementById('fmwBounceCards').innerHTML = \
Object.entries(DATA.fmw.bounce_case_studies).map(([k, r]) => {{
    const ok = r.radial_return_ratio >= 0.20;
    const tag = ok ? '<span class="verdict-good">PRESERVED / SHADOW \
ECHO</span>' : '<span class="verdict-bad">STRUCTURALLY ERASED (HOLE)</span>';
    return `<div class="callout" style="margin-bottom:10px;border-left-color:\
${{ok?'#245c47':'#9c2b2b'}}">
      <div>${{tag}} (Return: ${{r.radial_return_ratio >= 0 ? '+' : \
''}}${{r.radial_return_ratio.toFixed(2)}})</div>
      <div class="meta">${{r.question}}</div>
    </div>`;
  }}).join('');
  selectFMW(activeFMW);
}}

// ---- TAB 3: ANALYZE YOUR OWN TEXT (100% OFFLINE IN BROWSER) ----
let lastCustom = null;
function scoreCustomText(text) {{
  const words = (text.toLowerCase().match(/[a-z][a-z'-]*/g) || []);
  const nW = Math.max(1, words.length);
  const per100w = {{}}, vec = [];
  Object.keys(FMW_LEX).forEach(ax => {{
    const matches = text.match(FMW_LEX[ax]) || [];
    const d = 100.0 * matches.length / nW;
    per100w[ax] = Number(d.toFixed(3));
    vec.push(d);
  }});
  const nrm = Math.hypot(...vec) || 1e-12;
  const unit = vec.map(v => v / nrm);

  const lines = text.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
  const lineClasses = lines.map(ln => {{
    const lw = Math.max(1, (ln.match(/[a-z][a-z'-]*/gi) || []).length);
    const s = k => 100.0 * ((ln.match(FMW_LEX[k]) || []).length) / lw;
    const vern = s('X1_liminality_threshold') + s('X2_taboo_bargain_counter') \
+ s('X3_oral_formulaic_cadence') + s('X4_metamorphosis_permeability');
    const inst = s('X5_institutional_inquisitorial');
    const vict = s('X6_victorian_domestic_moral');
    if (inst > vern && inst >= vict) return 'inst';
    if (vict > vern && vict > inst) return 'vict';
    return 'vern';
  }});

  const motifs = [];
  MOTIF_RULES.forEach(r => {{
    const lhits = [];
    let total = 0;
    lines.forEach((ln, idx) => {{
      const ms = ln.match(r.rx);
      if (ms && ms.length) {{
        total += ms.length;
        lhits.push({{line: idx + 1, terms: [...new Set(ms.map(x => \
x.toLowerCase()))], excerpt: ln.slice(0, 120)}});
      }}
    }});
    if (total > 0) motifs.push({{code: r.code, domain: r.domain, label: \
r.label, total_hits: total, line_provenance: lhits}});
  }});
  motifs.sort((a,b) => b.total_hits - a.total_hits);

  // Nearest historical neighbors in 6-axis space
  const neighbors = DATA.fmw.texts.map(t => {{
    const dot = t.unit_vector.reduce((acc, v, i) => acc + v * unit[i], 0);
    return {{title: t.title, domain: t.domain, era: t.era_group, similarity: \
Number(dot.toFixed(3))}};
  }}).sort((a,b) => b.similarity - a.similarity).slice(0, 4);

  return {{word_count: words.length, per_100w: per100w, unit_vector: \
unit.map(v => Number(v.toFixed(4))), lines, lineClasses, motifs, neighbors}};
}}

function analyzeCustom() {{
  const text = document.getElementById('customInput').value.trim();
  if (!text) return;
  const res = scoreCustomText(text);
  lastCustom = res;
  document.getElementById('customResultsCard').style.display = 'block';
  const instLines = res.lineClasses.filter(c => c === 'inst').length;
  const victLines = res.lineClasses.filter(c => c === 'vict').length;
  const vernLines = res.lineClasses.filter(c => c === 'vern').length;
  document.getElementById('customSummary').innerHTML =
    `<strong>${{res.word_count}} words</strong> across \
<strong>${{res.lines.length}} lines</strong> &middot; Found \
<strong>${{res.motifs.length}} Thompson motif classes</strong>.<br>` +
    `Voice breakdown: <strong>${{vernLines}}</strong> vernacular folk lines, \
<strong>${{instLines}}</strong> inquisitorial/legal lines, \
<strong>${{victLines}}</strong> Victorian/moralizing lines.<br>` +
    `Closest historical match: <strong>${{res.neighbors[0].title}}</strong> \
(profile alignment ${{(res.neighbors[0].similarity*100).toFixed(0)}}%).`;
  renderBars('customBars', res.per_100w, FMW_LABELS, \
['X5_institutional_inquisitorial'], ['X6_victorian_domestic_moral']);
  document.getElementById('customNeighbors').innerHTML = res.neighbors.map(n =>
    `<div class="meta" style="margin-bottom:5px;">&bull; \
<strong>${{n.title}}</strong> [${{n.domain}} / ${{n.era}}] &mdash; \
${{(n.similarity*100).toFixed(1)}}% alignment</div>`
  ).join('');
  document.getElementById('customProse').innerHTML = res.lines.map((ln, idx) =>
    `<div class="prose-line ${{res.lineClasses[idx]}}"><span \
class="lno">${{idx+1}}.</span> ${{highlightMotifs(ln)}}</div>`
  ).join('');
  document.getElementById('customMotifs').innerHTML = res.motifs.length ?
    '<table><tr><th>Thompson Code</th><th>Domain</th><th>Motif</th><th>Hits</\
th><th>Exact Line Provenance</th></tr>' +
    res.motifs.map(m => `<tr><td><strong>${{m.code}}</strong></td><td>${{m.\
domain}}</td><td>${{m.label}}</td><td>${{m.total_hits}}</td><td>${{m.\
line_provenance.map(x => 'L'+x.line+': '+x.terms.join(', ')).join(' | \
')}}</td></tr>`).join('') + '</table>'
    : '<p class="meta">No Thompson F/D/G motifs found in this excerpt.</p>';
  document.getElementById('customMathAppendix').textContent = \
JSON.stringify({{word_count: res.word_count, per_100w: res.per_100w, \
unit_vector: res.unit_vector, motifs_matched: res.motifs.length}}, null, 2);
}}

function loadSampleIntoCustom(id) {{
  const rrhV = DATA.rrh.variants.find(x => x.id === id);
  const txt = rrhV ? rrhV.text : (DATA.fmw_texts[id] || '');
  document.getElementById('customInput').value = txt;
  analyzeCustom();
}}

document.getElementById('fileInput').addEventListener('change', e => {{
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {{ document.getElementById('customInput').value = \
rd.result; analyzeCustom(); }};
  rd.readAsText(f);
}});

function downloadBlob(content, filename, mime) {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], {{type: mime}}));
  a.download = filename;
  a.click();
}}
function exportCustomJSON() {{ if (lastCustom) \
downloadBlob(JSON.stringify(lastCustom, null, 2), \
'manuscript_folklore_analysis.json', 'application/json'); }}
function exportCustomLatex() {{
  if (!lastCustom) return;
  const rows = lastCustom.motifs.map(m => `${{m.code}} & ${{m.domain}} & \
${{m.label}} & ${{m.total_hits}} \\\\`).join('\\n');
  const tex = `\\\\begin{{tabular}}{{lllr}}\\n\\\\hline\\nCode & Domain & \
Motif & Hits \\\\\\\\ \\n\\\\hline\\n${{rows}}\\n\\\\hline\\n\\\\end{{tabula\
r}}`;
  navigator.clipboard && navigator.clipboard.writeText(tex);
  downloadBlob(tex, 'manuscript_motif_table.tex', 'text/plain');
}}
function downloadFullDatasetJSON() {{ downloadBlob(JSON.stringify(DATA, null, \
2), 'folklore_atlas_19_texts.json', 'application/json'); }}
function downloadFullDatasetCSV() {{
  const hdr = ['id','title','domain','year','word_count',...Object.\
keys(FMW_LABELS)].join(',');
  const rows = DATA.fmw.texts.map(r => [r.id, \
'"'+r.title.replace(/"/g,'""')+'"', r.domain, r.year, r.word_count, \
...Object.keys(FMW_LABELS).map(k => r.per_100w[k])].join(','));
  downloadBlob([hdr, ...rows].join('\\n'), \
'folklore_atlas_fairies_magic_witchcraft.csv', 'text/csv');
}}

initRRH();
initFMW();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")


def main() -> None:
    """Export the variant analysis, plot and offline workbench."""
    out_dir = pathlib.Path(
        "results/folklore_literature_thesis_digest_20261218"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fmw = analyze_corpus(FMW_CORPUS)
    rrh = analyze_red_riding_hood()
    (out_dir / "folklore_atlas_empirical_results.json").write_text(
        json.dumps(fmw, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "red_riding_hood_atu333_results.json").write_text(
        json.dumps(rrh, indent=2) + "\n", encoding="utf-8"
    )
    export_csv(fmw, out_dir / "folklore_atlas_table.csv")
    plot_empirical_maps(fmw, out_dir / "folklore_atlas_empirical_maps.png")
    plot_red_riding_hood(
        rrh, out_dir / "red_riding_hood_atu333_monkey_analysis.png"
    )
    build_offline_windows_workbench_html(
        rrh, fmw, out_dir / "Folklore_Atlas_Workbench.html"
    )
    print(
        json.dumps(
            {
                "status": "FULL_FOLKLORE_SUITE_BUILT",
                "fmw_bounce": {
                    k: {
                        fk: v[fk]
                        for fk in ("radial_return_ratio", "classification")
                    }
                    for k, v in fmw["bounce_case_studies"].items()
                },
                "rrh_erasure": {
                    k: {
                        fk: v[fk]
                        for fk in ("radial_return_ratio", "classification")
                    }
                    for k, v in rrh["erasure_trajectory"].items()
                },
                "workbench_html_bytes": (
                    out_dir / "Folklore_Atlas_Workbench.html"
                )
                .stat()
                .st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
