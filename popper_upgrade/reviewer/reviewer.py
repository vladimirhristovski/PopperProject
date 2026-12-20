from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from popper_upgrade.llm import ensure_local_llm_api_key, structured_model

REVIEWER_SYSTEM_PROMPT = """You are a scientific reviewer evaluating a proposed falsification test's design, \
before it is executed. \
You never see any test result or p-value, and your verdict must never be based on one.

Judge the proposal on these four criteria:
1. Relevance: the sub-hypothesis follows from the main hypothesis, so a clear failure of the sub-test counts as \
evidence against the main hypothesis. This is a matter of implication, not logical equivalence.
2. Statistical validity: is this an answerable, well-specified test given the described data?
3. Redundancy: the design duplicates a test already run or already failed to run in this session. Note that a \
revision of a design rejected earlier in this session is not redundant.
4. Confounding risk: there is an obvious alternative explanation the design ignores and could easily control.

Reject only when a criterion is clearly violated, so that the test would be uninformative or misleading. Put minor \
imperfections in the reasoning, not a rejection. When you reject, state the specific change that would make the \
design acceptable."""


class ReviewVerdict(BaseModel):
    approved: bool = Field(description="whether the proposed test design is approved")
    reasoning: str = Field(description="reasoning behind the verdict, referencing the four criteria")


class Reviewer:
    def __init__(self, llm, port=None, api_key="EMPTY", guided=False):
        ensure_local_llm_api_key(port, api_key)
        self.prompt_text = REVIEWER_SYSTEM_PROMPT
        prompt = ChatPromptTemplate.from_messages([("system", self.prompt_text), ("human", "{input}")])
        self._chain = prompt | structured_model(llm, port, api_key, ReviewVerdict, guided)

    def review(self, main_hypothesis, proposal, prior_designs, data=None):
        prior_text = "\n".join(f"- {d}" for d in prior_designs) if prior_designs else "None yet."
        data_text = f"Description of the available data:\n{data}\n\n" if data else ""
        input_text = (
            f"Main hypothesis: {main_hypothesis}\n\n"
            f"{data_text}"
            f"Proposed falsification test:\n{proposal}\n\n"
            f"Tests already run or attempted in this session:\n{prior_text}"
        )
        result = self._chain.invoke({"input": input_text})
        return result.approved, result.reasoning
