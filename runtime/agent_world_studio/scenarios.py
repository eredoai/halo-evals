"""Versioned scenario, agent task and private verifier contracts."""

from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from .chronology import ChronologyRule, ChronologyObservation
from .general_tasks import GeneralVerifier

from .models import (
    ContractModel,
    EntityName,
    FieldName,
    JsonObject,
    NonBlankText,
    NonNegativeCount,
    Sha256Digest,
    Slug,
    ValidationReport,
)
from .runtime.domain_store import DomainRows
from .task_plans import EmailBodyMatch, TaskPlan, ValueSource, WriteIntent


class BackgroundPerson(ContractModel):
    id: NonBlankText
    first_name: NonBlankText
    last_name: NonBlankText
    email: NonBlankText

    @property
    def name(self) -> str:
        return f"{self.first_name} {self.last_name}"


ParticipantEmail = Annotated[
    str, StringConstraints(pattern=r"^[^@\s,;<>]+@[^@\s,;<>]+$")
]
SlackChannelName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,80}$")]


class HistoricalEvent(ContractModel):
    id: NonBlankText
    at: AwareDatetime
    app: Literal["gmail", "slack"] | None
    customer_id: str | None
    employee_id: str | None
    subject: NonBlankText
    text: NonBlankText
    sender: ParticipantEmail | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    recipient: ParticipantEmail | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    thread_id: NonBlankText | None = Field(default=None, exclude_if=lambda v: v is None)
    channel: SlackChannelName | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def check_communication(self) -> Self:
        if self.channel and (self.app != "slack" or not self.thread_id):
            raise ValueError("A named channel requires a threaded Slack communication")
        participants = (self.sender, self.recipient, self.thread_id)
        if any(participants):
            if not all(participants) or not self.app:
                raise ValueError(
                    "Authored messages require an app, sender, recipient and thread"
                )
            if self.app == "gmail" and self.at.microsecond % 1000:
                raise ValueError("Gmail timestamps support millisecond precision")
        return self


class WorldBackground(ContractModel):
    kind: Literal["world_background"] = "world_background"
    format_version: Literal[1, 2] = 1
    world_revision: Sha256Digest
    as_of: AwareDatetime
    customers: list[BackgroundPerson]
    employees: list[BackgroundPerson]
    events: list[HistoricalEvent]
    domain_rows: DomainRows

    @model_validator(mode="after")
    def check_history(self) -> Self:
        customers = {p.id for p in self.customers}
        employees = {p.id for p in self.employees}
        if len(customers | employees) != len(self.customers) + len(self.employees):
            raise ValueError("Background people must have distinct IDs")
        if len({event.id for event in self.events}) != len(self.events):
            raise ValueError("Duplicate background event IDs")
        for entity, rows in self.domain_rows.items():
            ids = {
                key
                for row in rows
                if isinstance(key := row.get("id"), str) and key.strip()
            }
            if len(ids) != len(rows):
                raise ValueError(
                    f"Background rows in {entity} require unique nonblank IDs"
                )
        staff = {p.email for p in self.employees} | {"dispatch@example.test"}
        slack_times = set()
        thread_channels = {}
        for event in self.events:
            if (
                event.at > self.as_of
                or (self.format_version == 2 and not event.sender)
                or (
                    event.customer_id is not None and event.customer_id not in customers
                )
                or (
                    event.employee_id is not None and event.employee_id not in employees
                )
            ):
                raise ValueError(
                    f"Invalid background event time or participant: {event.id}"
                )
            if event.app == "slack" and event.thread_id:
                parties = frozenset((event.sender, event.recipient))
                if not parties <= staff or event.at in slack_times:
                    raise ValueError(
                        f"Unknown Slack participant or duplicate timestamp: {event.id}"
                    )
                slack_times.add(event.at)
                if (
                    thread_channels.setdefault(event.thread_id, event.channel)
                    != event.channel
                ):
                    raise ValueError(
                        "All messages in a Slack thread must use the same channel"
                    )
        return self


class RealizedBranch(ContractModel):
    model_config = ConfigDict(strict=True)
    source: ValueSource
    equals: str | bool | int
    observed: str | bool | int | None
    matches: bool
    selected_source: ValueSource

    @classmethod
    def from_effect(cls, effect: WriteIntent, observed: JsonValue) -> Self:
        condition = effect.condition
        if condition is None:
            raise ValueError("A realized branch requires a conditional outcome")
        matches = (
            type(observed) is type(condition.equals) and observed == condition.equals
        )
        return cls(
            source=condition.source,
            equals=condition.equals,
            observed=observed,
            matches=matches,
            selected_source=effect.value_from if matches else condition.otherwise,
        )


class ScenarioSpec(ContractModel):
    id: Slug
    world_revision: Sha256Digest
    task_plan_id: Slug
    family_id: Slug
    state_revision: Sha256Digest
    verifier_revision: Sha256Digest
    parameters: JsonObject = Field(default_factory=dict)
    clock: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    chronology: list[ChronologyRule] = Field(
        default_factory=list, exclude_if=lambda rules: not rules
    )
    branch: RealizedBranch | None = Field(
        default=None, exclude_if=lambda branch: branch is None
    )
    sampling: list[JsonObject] = Field(
        default_factory=list, exclude_if=lambda groups: not groups
    )


class TaskSpec(ContractModel):
    scenario_id: Slug
    task_plan_id: Slug
    family_id: Slug
    instruction: NonBlankText
    required_tool_ids: list[NonBlankText]
    allowed_tool_ids: list[NonBlankText]
    difficulty: NonBlankText

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if not set(self.required_tool_ids) <= set(self.allowed_tool_ids):
            raise ValueError("Required tools must be included in the task scope")
        if len(set(self.allowed_tool_ids)) != len(self.allowed_tool_ids):
            raise ValueError("Duplicate task-scoped tool ID")
        return self


class RecordLocator(ContractModel):
    entity: EntityName
    record_id: NonBlankText


class FieldLocator(RecordLocator):
    field: FieldName


class FieldEquals(FieldLocator):
    id: Slug
    type: Literal["field_equals"] = "field_equals"
    expected: JsonValue
    require_change: bool = True


class RecordExists(RecordLocator):
    id: Slug
    type: Literal["record_exists"] = "record_exists"


class RecordCount(ContractModel):
    id: Slug
    type: Literal["record_count"] = "record_count"
    entity: EntityName
    expected: Annotated[int, Field(ge=0, strict=True)]


class RecordReference(FieldLocator):
    id: Slug
    type: Literal["record_reference"] = "record_reference"
    target: RecordLocator


class OrderedValues(ContractModel):
    id: Slug
    type: Literal["ordered_values"] = "ordered_values"
    earlier: FieldLocator
    later: FieldLocator
    comparison: Literal["numeric", "timestamp"]


class EmailSent(ContractModel):
    id: Slug
    type: Literal["email_sent"] = "email_sent"
    recipient: NonBlankText
    body: NonBlankText
    body_match: EmailBodyMatch = Field(
        default="exact", exclude_if=lambda value: value == "exact"
    )
    reply_to_message_id: NonBlankText | None = None


class PreserveUnrelated(ContractModel):
    id: Slug
    type: Literal["unchanged"] = "unchanged"


class SlackMessageAdded(ContractModel):
    id: Slug
    type: Literal["slack_message_added"] = "slack_message_added"
    channel_id: NonBlankText
    text: NonBlankText
    parent_ts: NonBlankText | None = None


class NewRecord(ContractModel):
    id: Slug
    type: Literal["new_record"] = "new_record"
    entity: EntityName
    values: JsonObject


Assertion = Annotated[
    FieldEquals
    | EmailSent
    | SlackMessageAdded
    | NewRecord
    | PreserveUnrelated
    | RecordExists
    | RecordCount
    | RecordReference
    | OrderedValues,
    Field(discriminator="type"),
]


class VerifierSpec(ContractModel):
    format_version: Literal[1] = 1
    provider: NonBlankText
    scoring: Literal["all_required"] = "all_required"
    assertions: list[Assertion]
    general: GeneralVerifier | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    policy_assertions: dict[NonBlankText, Slug] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @property
    def assertion_ids(self) -> list[str]:
        if self.general is not None:
            return self.general.assertion_ids
        return [a.id for a in self.assertions]

    @model_validator(mode="after")
    def check_assertions(self) -> Self:
        if self.general is not None:
            if self.assertions or self.policy_assertions:
                raise ValueError("Supply one verifier format per scenario")
            return self
        if len({item.id for item in self.assertions}) != len(self.assertions):
            raise ValueError("Duplicate verifier assertion ID")
        if not any(
            isinstance(item, (EmailSent, SlackMessageAdded, NewRecord))
            or isinstance(item, FieldEquals)
            and item.require_change
            for item in self.assertions
        ):
            raise ValueError("Action tasks require an observable outcome")
        if sum(isinstance(item, PreserveUnrelated) for item in self.assertions) != 1:
            raise ValueError("Action tasks require one unrelated-state assertion")
        reply_assertions = {
            a.id
            for a in self.assertions
            if isinstance(a, EmailSent) and a.reply_to_message_id is not None
        }
        if not set(self.policy_assertions.values()) <= reply_assertions:
            raise ValueError(
                "Thread policy must bind an assertion checking the original message"
            )
        return self


class AssertionResult(ContractModel):
    id: Slug
    passed: bool
    evidence: str
    expected: JsonValue
    observed: JsonValue


class VerificationResult(ContractModel):
    score: Literal[0, 1]
    assertions: list[AssertionResult]


class ToolCall(ContractModel):
    tool_id: NonBlankText
    arguments: JsonObject


class SearchAlternatives(ContractModel):
    older_thread: ToolCall
    other_topic: ToolCall


class ReferenceSolution(ContractModel):
    actions: list[ToolCall]
    wrong_actions: list[ToolCall]
    side_effect_actions: list[ToolCall]
    final_answer: str = Field(default="", exclude_if=lambda value: not value)
    wrong_answer: str = Field(default="", exclude_if=lambda value: not value)
    search_alternatives: SearchAlternatives | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def check_trajectories(self) -> Self:
        if not self.actions and not self.final_answer.strip():
            raise ValueError("Supply reference actions or a final answer")
        if not self.wrong_actions and not self.wrong_answer.strip():
            raise ValueError("Supply a plausible incorrect action or answer")
        return self


class ReplayResult(VerificationResult):
    case: Literal[
        "reference",
        "no_op",
        "wrong_outcome",
        "unrelated_mutation",
        "older_thread",
        "other_topic",
    ]


class ScenarioValidationReport(ValidationReport):
    chronology: list[ChronologyObservation] = Field(
        default_factory=list, exclude_if=lambda items: not items
    )
    replays: list[ReplayResult] = Field(default_factory=list)


class RevalidationReport(ContractModel):
    attempted: NonNegativeCount = 0
    passed: NonNegativeCount = 0
    failed: NonNegativeCount = 0
    rejections: dict[str, str] = Field(default_factory=dict)


class BundleValidationReport(ValidationReport):
    published_by_behavior: dict[NonBlankText, NonNegativeCount] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    kind: Literal["scenario_bundle_validation"] = "scenario_bundle_validation"
    attempted: int
    accepted: int
    rejected: int
    families: list[str]
    rejections: dict[str, str]
    model_versions: dict[str, str]
    prompt_versions: dict[str, str]
    seed: int
    chronology: list[ChronologyRule] = Field(
        default_factory=list, exclude_if=lambda rules: not rules
    )
    source_bundle_revision: Sha256Digest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    revalidation: RevalidationReport | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    generation: JsonObject = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @property
    def published_count(self) -> int:
        return self.revalidation.passed if self.revalidation else self.accepted


class ScenarioArtifacts(ContractModel):
    plan: TaskPlan = Field(exclude=True)
    scenario: ScenarioSpec
    task: TaskSpec
    domain_rows: DomainRows
    provider_seed: JsonObject
    references: JsonObject
    verifier: VerifierSpec
    reference_solution: ReferenceSolution
    validation_report: ScenarioValidationReport


class InfeasibleScenario(ValueError):
    """A concrete task, its seed or its proposed solution failed validation."""
