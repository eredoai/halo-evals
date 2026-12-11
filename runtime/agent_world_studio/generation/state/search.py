"""Resolve a latest-by-sender-and-subject request in the seed and public mailbox."""

from dataclasses import dataclass
from datetime import datetime

from ...models import ContractModel, NonBlankText
from ...scenarios import InfeasibleScenario, ParticipantEmail


@dataclass(frozen=True)
class Candidate:
    id: str
    thread_id: str
    sender: str
    subject: str
    at: datetime


@dataclass(frozen=True)
class SearchResult:
    latest: Candidate
    older: Candidate
    other_topic: Candidate


class SearchClues(ContractModel):
    sender: ParticipantEmail
    subject_contains: NonBlankText

    def resolve(self, mailbox: list[Candidate]) -> SearchResult:
        by_sender = sorted(
            (
                item
                for item in mailbox
                if item.sender.casefold() == self.sender.casefold()
            ),
            key=lambda item: item.at,
            reverse=True,
        )
        topic = self.subject_contains.casefold()
        matching = [item for item in by_sender if topic in item.subject.casefold()]
        if not matching or len(matching) > 1 and matching[0].at == matching[1].at:
            raise InfeasibleScenario(
                "Public sender and subject clues must identify a unique latest email"
            )
        latest = matching[0]
        for other in by_sender:
            if other.at <= latest.at:
                break
            if other.thread_id == latest.thread_id or topic in other.subject.casefold():
                continue
            for older in matching[1:]:
                if older.thread_id not in {latest.thread_id, other.thread_id}:
                    return SearchResult(latest, older, other)
        raise InfeasibleScenario(
            "Search needs distinct threads for an older matching request and a newer request from the same sender on another subject"
        )
