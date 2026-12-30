#!/usr/bin/env python3
"""Unit tests for folklore_atlas_analyzer and KT-2 permutation/holdout gates."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

if (
    script_dir := str(pathlib.Path(__file__).resolve().parent)
) not in sys.path:
    sys.path.insert(0, script_dir)

import folklore_atlas_analyzer as faa


def _make_doc(
    doc_id: str, domain: str, era_group: str, lines: list[str]
) -> dict[str, str]:
    return {
        "id": doc_id,
        "title": doc_id,
        "domain": domain,
        "era_group": era_group,
        "year": "1600",
        "source": "synthetic",
        "text": "\n".join(lines),
    }


class TestFolkloreAtlasAnalyzer(unittest.TestCase):
    """Verify existing folklore analysis and KT-2 kill-test controls."""

    def test_precomputed_line_table_matches_compute_6axis_and_seam(
        self,
    ) -> None:
        """Fast line-table aggregation must match direct scoring identically."""
        full_lex = faa._compile_axis_lexicons()
        lw, lc, lseam, doc_lines = faa._precompute_line_table(
            faa.CORPUS, full_lex
        )
        for doc in faa.CORPUS:
            direct_vec = np.asarray(
                faa.compute_6axis_vector(doc["text"])["unit_vector"],
                dtype=np.float64,
            )
            fast_vec = faa._doc_unit_vector_from_line_indices(
                doc_lines[doc["id"]], lw, lc
            )
            np.testing.assert_allclose(fast_vec, direct_vec, atol=1e-4)

            direct_seam = faa.voice_seam_changepoint_scan(doc["text"])
            fast_seam = faa._seam_summary_from_line_indices(
                doc_lines[doc["id"]], lseam
            )
            direct_max_slop = max(
                r["seam_friction_r_slop"] for r in direct_seam
            )
            self.assertAlmostEqual(
                fast_seam["max_seam_friction_r_slop"],
                direct_max_slop,
                places=1,
            )

    def test_kt2_deterministic_and_reports_canonical_corpus_audit(
        self,
    ) -> None:
        """KT-2 must be deterministic and preserve analyze_corpus parity."""
        res1 = faa.within_group_permutation_and_motif_holdout(
            faa.CORPUS,
            group_by="domain",
            n_permutations=200,
            seed=2026,
            dropout_fraction=0.20,
            alpha=0.01,
        )
        res2 = faa.within_group_permutation_and_motif_holdout(
            faa.CORPUS,
            group_by="domain",
            n_permutations=200,
            seed=2026,
            dropout_fraction=0.20,
            alpha=0.01,
        )
        self.assertEqual(res1, res2)

        self.assertEqual(res1["group_by"], "domain")
        self.assertEqual(res1["n_permutations"], 200)
        self.assertGreater(res1["n_dropped_axis_triggers"], 0)
        self.assertEqual(res1["singleton_groups"], [])

        # Victorian bowdlerization HOLE clears BOTH top-20% dropout invariance
        # and within-domain line permutation at p <= 0.01.
        vic = res1["bounce_kill_test"]["victorian_bowdlerization_of_fairy_lore"]
        self.assertEqual(vic["classification"], "HOLE_STRUCTURAL_ERASURE")
        self.assertTrue(vic["classification_invariant_under_holdout"])
        self.assertLessEqual(vic["p_value_directional"], 0.01)
        self.assertTrue(vic["passes_joint_gate"])

        # Yeats <-> Kirk SHADOW stays invariant under top-20% trigger dropout.
        yk = res1["bounce_kill_test"]["yeats_continuity_with_kirk_1691"]
        self.assertEqual(yk["classification"], "SHADOW_OCCLUDED")
        self.assertTrue(yk["classification_invariant_under_holdout"])

        # Inquisitorial overwrite HOLE stays invariant under top-20% dropout.
        inq = res1["bounce_kill_test"]["inquisitorial_overwrite_of_fairy_lore"]
        self.assertEqual(inq["classification"], "HOLE_STRUCTURAL_ERASURE")
        self.assertTrue(inq["classification_invariant_under_holdout"])

        # Gowdie voice seam summary is present and finite.
        gow = res1["voice_seam_kill_test"]["witch_09_isobel_gowdie_1662"]
        self.assertGreater(gow["max_seam_friction_r_slop"], 20.0)
        self.assertGreater(gow["holdout_max_seam_friction_r_slop"], 0.0)
        self.assertGreaterEqual(gow["p_value_max_r_slop"], 1.0 / 201.0)
        self.assertLessEqual(gow["p_value_max_r_slop"], 1.0)

        # Baseline analyze_corpus schema remains strictly intact.
        base = faa.analyze_corpus(faa.CORPUS)
        self.assertEqual(base["n_texts"], 12)
        self.assertEqual(
            base["bounce_case_studies"]["victorian_bowdlerization_of_fairy_lore"][
                "radial_return_ratio"
            ],
            vic["radial_return_ratio"],
        )

    def test_kt2_passes_synthetic_multi_trigger_hole_and_seam(self) -> None:
        """Planted multi-trigger HOLE/SHADOW and seam must clear KT-2."""
        vern_lines = [
            "At twilight by the hawthorn tree near the hollow hill we walk.",
            "Lay cold iron and salt by the well before midnight at the ford.",
            "Sing thrice the ancient charm over the forest threshold and road.",
            "The hare and adder shift shape near the moor and sea water.",
            "Hold fast the oath and rowan pledge beside the mound and wood.",
            "Seven nights we chant at the crossroads under moon and forest.",
        ]
        parlor_lines = [
            "Pretty tiny petals bloom in the sunlit garden with sweet smiles.",
            "Delicate gossamer wings flutter gently over each flower blossom.",
            "Dainty cheerful sprites sing kind lessons in the tidy nursery.",
            "Playful little butterflies rest upon a bright dewdrop sunbeam.",
            "Gentle politeness guides every good child beside the sweet bloom.",
            "Sparkling blossoms shine softly around the pretty nursery window.",
        ]
        inquis_lines = [
            "The magistrate and inquisitor record heresy in judicial court.",
            "Formal indictment under statute and canon law tests testimony.",
            "Scholastic theology condemns demonic pact and devil covenant.",
            "The court examination proves witchcraft and spectral affliction.",
            "Judicial justice punishes unlawful sin and Satan maleficium.",
            "Accused suspects sign formal confession before the tribunal law.",
        ]
        seam_lines = inquis_lines[:5] + vern_lines[:5]

        synth_corpus = [
            _make_doc("f1", "Fairies", "Oral", vern_lines),
            _make_doc("f2", "Fairies", "Oral", vern_lines),
            _make_doc("f3", "Fairies", "Oral", vern_lines),
            _make_doc("f4", "Fairies", "Parlor", parlor_lines),
            _make_doc("w1", "Witchcraft", "Elite", inquis_lines),
            _make_doc("w2", "Witchcraft", "Elite", inquis_lines),
            _make_doc("w3", "Witchcraft", "Elite", inquis_lines),
            _make_doc("w_seam", "Witchcraft", "Seam", seam_lines),
        ]
        specs = {
            "parlor_hole": (["f1", "f2"], ["f4"]),
            "oral_continuity": (["f1"], ["f2"]),
        }
        res = faa.within_group_permutation_and_motif_holdout(
            synth_corpus,
            group_by="domain",
            n_permutations=250,
            seed=7,
            dropout_fraction=0.20,
            dropout_scope="per_axis",
            alpha=0.01,
            bounce_specs=specs,
            seam_doc_ids=["w_seam", "f1"],
        )
        hole = res["bounce_kill_test"]["parlor_hole"]
        self.assertEqual(hole["classification"], "HOLE_STRUCTURAL_ERASURE")
        self.assertTrue(hole["classification_invariant_under_holdout"])
        self.assertLessEqual(hole["p_value_directional"], 0.01)
        self.assertTrue(hole["passes_joint_gate"])

        cont = res["bounce_kill_test"]["oral_continuity"]
        self.assertEqual(cont["classification"], "SHADOW_OCCLUDED")
        self.assertTrue(cont["classification_invariant_under_holdout"])

        # Within-era_group permutation keeps w_seam as a single-doc seam where
        # line-order permutation tests contiguous block-jump coherence.
        res_era = faa.within_group_permutation_and_motif_holdout(
            synth_corpus,
            group_by="era_group",
            n_permutations=250,
            seed=7,
            dropout_fraction=0.20,
            alpha=0.05,
            bounce_specs=specs,
            seam_doc_ids=["w_seam"],
        )
        self.assertIn("Seam", res_era["singleton_groups"])
        sm = res_era["voice_seam_kill_test"]["w_seam"]
        self.assertTrue(sm["seam_preserved_under_holdout"])
        self.assertLessEqual(sm["p_value_split_jump"], 0.05)

    def test_kt2_falsifies_single_trigger_fragility_and_null_shuffle(
        self,
    ) -> None:
        """KT-2 must falsify both single-keyword artifacts and random nulls."""
        # Case A: Single-keyword artifact collapses under top-20% dropout
        fragile_corpus = [
            _make_doc(
                "a1",
                "Fairies",
                "Oral",
                [
                    "hill hill hill hill hill hill",
                    "hill hill hill hill hill hill",
                    "well bridge road",
                ],
            ),
            _make_doc(
                "a2",
                "Fairies",
                "Oral",
                [
                    "hill hill hill hill hill hill",
                    "hill hill hill hill hill hill",
                    "well bridge road",
                ],
            ),
            _make_doc(
                "a3",
                "Fairies",
                "Parlor",
                [
                    "tiny tiny tiny tiny tiny tiny",
                    "tiny tiny tiny tiny tiny tiny",
                    "hill well bridge",
                ],
            ),
            _make_doc(
                "b1",
                "Witchcraft",
                "Elite",
                [
                    "devil devil devil devil devil",
                    "devil devil devil devil devil",
                    "law court",
                ],
            ),
        ]
        res_frag = faa.within_group_permutation_and_motif_holdout(
            fragile_corpus,
            group_by="domain",
            n_permutations=100,
            seed=11,
            dropout_fraction=0.25,
            dropout_scope="global",
            bounce_specs={"fragile_hole": (["a1", "a2"], ["a3"])},
        )
        frag = res_frag["bounce_kill_test"]["fragile_hole"]
        self.assertEqual(frag["classification"], "HOLE_STRUCTURAL_ERASURE")
        self.assertEqual(frag["holdout_classification"], "SHADOW_OCCLUDED")
        self.assertFalse(frag["classification_invariant_under_holdout"])
        self.assertFalse(frag["passes_joint_gate"])
        self.assertIn("fragile_hole", res_frag["falsified_bounces"])

        # Case B: Identical texts within domain -> permutation null p > 0.01
        same_lines = [
            "At twilight near the hill we laid cold iron.",
            "By the well and hawthorn road the chant sounded thrice.",
            "Seven nights passed beside the forest threshold.",
        ]
        null_corpus = [
            _make_doc("n1", "Fairies", "Oral", same_lines),
            _make_doc("n2", "Fairies", "Oral", same_lines),
            _make_doc("n3", "Fairies", "Oral", same_lines),
            _make_doc(
                "m1",
                "Witchcraft",
                "Elite",
                [
                    "The court magistrate examined the heresy statute.",
                    "Law and testimony recorded the formal indictment.",
                    "The devil pact entered the judicial record.",
                ],
            ),
        ]
        res_null = faa.within_group_permutation_and_motif_holdout(
            null_corpus,
            group_by="domain",
            n_permutations=100,
            seed=19,
            dropout_fraction=0.20,
            alpha=0.01,
            bounce_specs={"same_pair": (["n1"], ["n2"])},
        )
        self.assertGreater(
            res_null["bounce_kill_test"]["same_pair"]["p_value_directional"],
            0.01,
        )
        self.assertFalse(
            res_null["bounce_kill_test"]["same_pair"]["passes_joint_gate"]
        )

    def test_kt2_input_validation(self) -> None:
        """Invalid KT-2 arguments must raise ValueError."""
        with self.assertRaises(ValueError):
            faa.within_group_permutation_and_motif_holdout([])
        with self.assertRaises(ValueError):
            faa.within_group_permutation_and_motif_holdout(
                faa.CORPUS, n_permutations=0
            )
        with self.assertRaises(ValueError):
            faa.within_group_permutation_and_motif_holdout(
                faa.CORPUS, dropout_fraction=1.0
            )
        with self.assertRaises(ValueError):
            faa.within_group_permutation_and_motif_holdout(
                faa.CORPUS, group_by="nonexistent_column"
            )
        with self.assertRaises(ValueError):
            faa.within_group_permutation_and_motif_holdout(
                faa.CORPUS, dropout_scope="invalid_scope"
            )


if __name__ == "__main__":
    unittest.main()
