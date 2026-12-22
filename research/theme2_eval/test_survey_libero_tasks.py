"""CPU-only unit tests for the LIBERO metadata survey helper functions."""

from survey_libero_tasks import compact, extract_goal


def test_extraction():
    bddl = """(define (problem demo)
      (:objects bowl plate)
      (:goal (And (On bowl plate) (Open gripper)))
      (:metric minimize (total-cost))
    )"""
    goal = extract_goal(bddl)
    assert goal == "(:goal (And (On bowl plate) (Open gripper)))", goal
    assert extract_goal("(define (problem demo))") is None
    assert extract_goal("(:goal (And (On bowl plate))") is None
    print("BDDL_GOAL_EXTRACTION_OK")


def test_output():
    assert compact(None) == "NOT_AVAILABLE"
    assert compact("\n  alpha  beta \n") == "alpha beta"
    assert len(compact("x" * 240, 50)) == 50
    print("TASK_SURVEY_OUTPUT_FORMAT_OK")


if __name__ == "__main__":
    test_extraction()
    test_output()
    print("STEP9_UNIT_TEST_OK")
