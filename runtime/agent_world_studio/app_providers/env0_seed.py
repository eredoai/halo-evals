"""Supported subset of env0's native Gmail and Slack snapshot formats."""

from typing import Annotated

from pydantic import (
    AfterValidator,
    Field,
    NaiveDatetime,
    StringConstraints,
    create_model,
)

from ..models import ContractModel, NonBlankText

NativeId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]+$")]


class GmailUser(ContractModel):
    id: NativeId
    email: NonBlankText
    displayName: NonBlankText


class GmailThread(ContractModel):
    id: NativeId
    snippet: str = ""


class GmailMessage(ContractModel):
    id: NativeId
    threadId: NativeId
    sender: NonBlankText
    to: NonBlankText
    subject: str
    body: str
    internalDate: NaiveDatetime
    labelIds: list[NativeId] = Field(default_factory=list)


class GmailLabel(ContractModel):
    id: NativeId
    name: NonBlankText
    type: str = "user"


class GmailMailbox(ContractModel):
    user: GmailUser
    threads: list[GmailThread] = Field(default_factory=list)
    messages: list[GmailMessage] = Field(default_factory=list)
    labels: list[GmailLabel] = Field(default_factory=list)


def _check_mailbox_ids(mailboxes: dict[str, GmailMailbox]) -> dict[str, GmailMailbox]:
    if any(mailbox.user.id != key for key, mailbox in mailboxes.items()):
        raise ValueError("Gmail snapshot keys must match the mailbox user IDs")
    return mailboxes


class GmailSnapshot(ContractModel):
    users: Annotated[dict[NativeId, GmailMailbox], AfterValidator(_check_mailbox_ids)]


class SlackWorkspace(ContractModel):
    id: NativeId
    name: NonBlankText
    team_id: NativeId


class SlackUser(ContractModel):
    id: NativeId
    name: NonBlankText
    email: NonBlankText


class SlackChannel(ContractModel):
    id: NativeId
    name: NonBlankText
    creator_id: NativeId
    created_at: NaiveDatetime


class SlackChannelMember(ContractModel):
    channel_id: NativeId
    user_id: NativeId


class SlackMessage(ContractModel):
    id: NativeId
    channel_id: NativeId
    user_id: NativeId
    ts: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+$")]
    text: NonBlankText
    created_at: NaiveDatetime
    thread_ts: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+$")] | None = (
        Field(default=None, exclude_if=lambda value: value is None)
    )


class SlackWorkspaceData(ContractModel):
    workspace: SlackWorkspace
    users: list[SlackUser] = Field(default_factory=list)
    channels: list[SlackChannel] = Field(default_factory=list)
    channel_members: list[SlackChannelMember] = Field(default_factory=list)
    messages: list[SlackMessage] = Field(default_factory=list)


def _check_workspace_ids(
    workspaces: dict[str, SlackWorkspaceData],
) -> dict[str, SlackWorkspaceData]:
    if any(workspace.workspace.id != key for key, workspace in workspaces.items()):
        raise ValueError("Slack snapshot keys must match the workspace IDs")
    return workspaces


class SlackSnapshot(ContractModel):
    workspaces: Annotated[
        dict[NativeId, SlackWorkspaceData], AfterValidator(_check_workspace_ids)
    ]


_DEFAULT_GMAIL = GmailSnapshot(
    users={
        "default": GmailMailbox(
            user=GmailUser(id="default", email="user@example.test", displayName="User")
        ),
    }
)
_DEFAULT_SLACK = SlackSnapshot(
    workspaces={
        "workspace_001": SlackWorkspaceData(
            workspace=SlackWorkspace(
                id="workspace_001", name="Workspace", team_id="TDEFAULT"
            ),
            users=[SlackUser(id="UDEFAULT", name="user", email="user@example.test")],
        ),
    }
)
SNAPSHOTS = {"gmail": _DEFAULT_GMAIL, "slack": _DEFAULT_SLACK}


def seed_model(app_ids: list[str]) -> type[ContractModel]:
    return create_model(
        "Env0Seed",
        __base__=ContractModel,
        **{
            app_id: (type(SNAPSHOTS[app_id]), SNAPSHOTS[app_id])
            for app_id in sorted(set(app_ids))
        },
    )
