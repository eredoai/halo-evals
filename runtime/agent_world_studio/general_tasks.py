"""Portable success criteria and permitted changes for catalog-directed cases."""

from typing import Annotated, Self

from pydantic import Field, PositiveInt, model_validator

from .models import ContractModel, EntityName, FieldName, NonBlankText, Slug


class QueryCheck(ContractModel):
    id: Slug
    sql: NonBlankText


class AnswerRubric(ContractModel):
    criterion: NonBlankText
    evidence_sql: NonBlankText


class PermittedUpdate(ContractModel):
    entity: EntityName
    record_id: NonBlankText
    fields: Annotated[list[FieldName], Field(min_length=1)]


class PermittedInsert(ContractModel):
    entity: EntityName
    max_count: PositiveInt = 1


class PermittedEmail(ContractModel):
    recipient: NonBlankText
    max_count: PositiveInt = 1


class PermittedSlackPost(ContractModel):
    channel_id: NonBlankText
    max_count: PositiveInt = 1


class PermittedSlackDM(ContractModel):
    recipient_id: NonBlankText
    max_count: PositiveInt = 1


class GeneralVerifier(ContractModel):
    checks: list[QueryCheck] = Field(default_factory=list)
    rubric: AnswerRubric | None = None
    updates: list[PermittedUpdate] = Field(default_factory=list)
    inserts: list[PermittedInsert] = Field(default_factory=list)
    emails: list[PermittedEmail] = Field(default_factory=list)
    slack_posts: list[PermittedSlackPost] = Field(default_factory=list)
    slack_dms: list[PermittedSlackDM] = Field(
        default_factory=list, exclude_if=lambda scopes: not scopes
    )

    @property
    def assertion_ids(self) -> list[str]:
        rubric_ids = ["answer_rubric"] if self.rubric else []
        return [*(c.id for c in self.checks), *rubric_ids, "unrelated_state"]

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        if not self.checks and not self.rubric:
            raise ValueError("Supply a deterministic outcome check or an answer rubric")
        check_ids = [check.id for check in self.checks]
        if len(set(check_ids)) != len(check_ids) or {
            "answer_rubric",
            "unrelated_state",
        }.intersection(check_ids):
            raise ValueError(
                "Check IDs must be distinct, including answer_rubric and unrelated_state"
            )
        if any("id" in update.fields for update in self.updates):
            raise ValueError("Record IDs cannot be changed")
        for keys in (
            [(u.entity, u.record_id) for u in self.updates],
            [i.entity for i in self.inserts],
            [e.recipient.casefold() for e in self.emails],
            [s.channel_id for s in self.slack_posts],
            [s.recipient_id for s in self.slack_dms],
        ):
            if len(keys) != len(set(keys)):
                raise ValueError("Each mutation scope must be declared once")
        if (
            self.updates
            or self.inserts
            or self.emails
            or self.slack_posts
            or self.slack_dms
        ) and not self.checks:
            raise ValueError(
                "A task permitting writes needs a deterministic check of its effect"
            )
        return self
