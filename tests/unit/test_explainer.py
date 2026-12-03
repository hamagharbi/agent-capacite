from capagent.explain.explainer import check_text, template_text

FACTS = {
    "cycle": 7, "date": "2004-08-21", "verdict": "CLIP", "politique": "hybrid",
    "extensions": {"DNVRng_KSCYng": 1}, "modules_total": 1, "cout": 1179,
    "reroutages": [{"arc": "IPLSng>KSCYng", "detour": ["IPLSng>CHINng", "CHINng>KSCYng"], "volume_mbps": 2310}],
    "regles_non_respectees": ["G4"],
}
NAMES = {"DNVRng_KSCYng", "IPLSng>KSCYng", "IPLSng>CHINng", "CHINng>KSCYng"}


def test_template_text_passes_its_own_check():
    ok, why = check_text(template_text(FACTS), FACTS, NAMES)
    assert ok, why


def test_invented_number_is_rejected():
    ok, why = check_text("Un module sur DNVRng_KSCYng pour un coût de 4500.", FACTS, NAMES)
    assert not ok and "4500" in why


def test_unknown_link_is_rejected():
    ok, why = check_text("Un module sur ATLAng_HSTNng pour un coût de 1179.", FACTS, NAMES)
    assert not ok and "ATLAng_HSTNng" in why
