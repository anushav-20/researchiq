from researchiq.schemas import Chunk, ContextBlock
from researchiq.verification import FaithfulnessChecker, support_score

CONTEXT = ContextBlock(
    1,
    Chunk("c", "d", "policy.md", "x", "Leave"),
    "Employees who have completed one year of service receive 20 days of annual leave per calendar year. "
    "Carried-over days expire on 31 March.",
)


def test_supported_claim_scores_high_and_unrelated_scores_low():
    assert support_score("Employees get 20 days of annual leave.", CONTEXT.text) >= 0.8
    assert support_score("The company sponsors a marathon team.", CONTEXT.text) < 0.3


def test_wrong_number_is_penalised():
    right = support_score("Employees receive 20 days of annual leave per calendar year.", CONTEXT.text)
    wrong = support_score("Employees receive 30 days of annual leave per calendar year.", CONTEXT.text)
    assert wrong < right and wrong <= 0.5


def test_checker_flags_hallucinated_sentence():
    answer = "Employees receive 20 days of annual leave [1]. Unused days can be sold back at triple pay [1]."
    report = FaithfulnessChecker(0.5).check(answer, [CONTEXT])
    assert report.score == 0.5 and len(report.unsupported) == 1
    assert "triple pay" in report.unsupported[0].claim and report.method == "lexical"
    assert report.to_dict()["claims"][0]["source"] == 1


def test_checker_with_no_claims_or_no_context():
    assert FaithfulnessChecker().check("OK.", [CONTEXT]).score == 1.0
    assert FaithfulnessChecker().check("Employees receive 20 days of leave.", []).score == 0.0


class Judge:
    def __init__(self, verdict):
        self.verdict = verdict

    def generate(self, system, prompt, max_tokens=600, temperature=0.0):
        from researchiq.generation import LLMResponse

        if isinstance(self.verdict, Exception):
            raise self.verdict
        return LLMResponse(self.verdict)


def test_llm_judge_can_overrule_the_lexical_check():
    answer = "Employees receive 20 days of annual leave per calendar year."
    assert FaithfulnessChecker(0.5, Judge("UNSUPPORTED")).check(answer, [CONTEXT]).score == 0.0
    ok = FaithfulnessChecker(0.5, Judge("SUPPORTED")).check(answer, [CONTEXT])
    assert ok.score == 1.0 and ok.method == "llm+lexical"
    assert FaithfulnessChecker(0.5, Judge(RuntimeError("down"))).check(answer, [CONTEXT]).score == 1.0
