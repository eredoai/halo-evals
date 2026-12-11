"""Stable company people and historical events shared by a world's scenarios."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ...artifacts import write_json
from ...config import WorldConfig
from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import CompanySpec, DomainModel, JsonObject, ScaleSpec, ServicesSpec
from ...runtime.domain_store import DomainRows
from ...runtime.seeds import earliest_scenario_time, scenario_time, stable_id
from ...runtime.world import WorldDefinition
from ...scenarios import BackgroundPerson, HistoricalEvent, WorldBackground
from ...task_plans import TaskPlans
from .company_data import CompanyData, CompanyDataRequest


_FIRST = (
    "Ada",
    "Amara",
    "Arun",
    "Celia",
    "Dev",
    "Elena",
    "Evan",
    "Idris",
    "Inez",
    "Jin",
    "Kai",
    "Lena",
    "Maya",
    "Noah",
    "Nora",
    "Omar",
    "Ravi",
    "Sofia",
    "Tara",
    "Zoe",
)
_LAST = (
    "Ali",
    "Baker",
    "Campos",
    "Chen",
    "Costa",
    "Davis",
    "Diaz",
    "Ellis",
    "Foster",
    "Garcia",
    "Ito",
    "Kim",
    "Kumar",
    "Lee",
    "Martin",
    "Mensah",
    "Ortiz",
    "Patel",
    "Rivera",
    "Wilson",
)

_HISTORY = (
    (
        "Review complete",
        "The {process} review for case {case} is complete. The confirmation is on file.",
    ),
    (
        "Records received",
        "We received the documents for {process} case {case} and filed them with the original request.",
    ),
    (
        "Status confirmed",
        "The team confirmed the status of {process} case {case} during the morning check.",
    ),
)


def _people(revision: str, role: str, count: int) -> list[BackgroundPerson]:
    people = []
    for index in range(count):
        key = stable_id(revision, f"population/{role}/{index}")
        first = _FIRST[int(key[:8], 16) % len(_FIRST)]
        last = _LAST[int(key[8:], 16) % len(_LAST)]
        people.append(
            BackgroundPerson(
                id=("U" if role == "employees" else "C") + key,
                first_name=first,
                last_name=last,
                email=f"{first.lower()}.{last.lower()}.{key}@{role}.example.test",
            )
        )
    return people


def _background_rows(
    domain: DomainModel, people: dict[str, list[BackgroundPerson]], revision: str
) -> DomainRows:
    rosters = {
        name: people[role]
        for name, entity in domain.entities.items()
        if (role := entity.population_role or name) in people
    }
    ids = {name: [p.id for p in roster] for name, roster in rosters.items() if roster}
    # Reserve dependency IDs before creating rows, including cyclic foreign keys.
    pending = list(ids)
    while pending:
        entity = domain.entities[pending.pop()]
        for spec in entity.fields.values():
            if spec.type == "reference" and spec.required and spec.target not in ids:
                ids[spec.target] = [
                    stable_id(revision, f"population/reference/{spec.target}")
                ]
                pending.append(spec.target)
    rows: DomainRows = {}
    for name, keys in ids.items():
        entity = domain.entities[name]
        rows[name] = []
        for index, key in enumerate(keys):
            row: JsonObject = {"id": key}
            identity: dict[str, str] = {}
            if roster := rosters.get(name):
                person = roster[index]
                address = f"{100 + index} Market Street"
                identity = {
                    "name": person.name,
                    "first_name": person.first_name,
                    "last_name": person.last_name,
                    "email": person.email,
                    "address": address,
                    "billing_address": address,
                }
            for field, spec in entity.fields.items():
                if spec.type == "string" and field in identity:
                    row[field] = identity[field]
                elif field in entity.population_defaults:
                    row[field] = entity.population_defaults[field]
                elif spec.required:
                    number = int(stable_id(key, field), 16)
                    if spec.type == "reference":
                        targets = ids[spec.target]
                        row[field] = targets[number % len(targets)]
                    elif spec.type == "enum":
                        row[field] = spec.values[number % len(spec.values)]
                    elif spec.type == "boolean":
                        row[field] = bool(number % 2)
                    elif spec.type in {"integer", "number"}:
                        row[field] = 1 + number % 100
                    else:
                        row[field] = (
                            f"{field.replace('_', ' ').capitalize()} {index + 1}"
                        )
            rows[name].append(row)
    return rows


def build_background(
    revision: str, company: CompanySpec, domain: DomainModel, services: ServicesSpec
) -> WorldBackground | None:
    scale = company.scale
    if not scale or not any((scale.customers, scale.employees, scale.events)):
        return None
    customers = _people(revision, "customers", scale.customers or 0)
    employees = _people(revision, "employees", scale.employees or 0)
    days = scale.historical_days or 1
    end = earliest_scenario_time(days) - timedelta(days=1)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    span = timedelta(days=min(days, (end - epoch).days))
    apps = sorted({s.app for s in services.services if s.app in {"gmail", "slack"}})
    processes = [p.id.replace("_", " ") for p in company.business_processes]
    events = []
    count = scale.events or 0
    for index in range(count):
        key = stable_id(revision, f"population/event/{index}")
        process = processes[index % len(processes)] if processes else "operations"
        subject, message = _HISTORY[int(key[:8], 16) % len(_HISTORY)]
        case = key[:6].upper()
        events.append(
            HistoricalEvent(
                id=key,
                at=end - span + span * ((index + 1) / (count + 1)),
                app=apps[index % len(apps)] if apps else None,
                customer_id=customers[index % len(customers)].id if customers else None,
                employee_id=employees[index % len(employees)].id if employees else None,
                subject=f"{subject}: {process} {case}",
                text=message.format(process=process, case=case),
            )
        )
    return WorldBackground(
        world_revision=revision,
        as_of=end,
        employees=employees,
        customers=customers,
        events=events,
        domain_rows=_background_rows(
            domain, {"customers": customers, "employees": employees}, revision
        ),
    )


async def load_or_generate_background(
    world_path: Path,
    world: WorldDefinition,
    config: WorldConfig,
    generator: StructuredGenerator,
    plans: TaskPlans,
) -> WorldBackground:
    """Publish one complete baseline per world and reuse the winner of a concurrent build."""
    from ...runtime.bundle import containing_bundle, load_bundle

    bundle_path = containing_bundle(world_path)
    path = (bundle_path or world_path) / "background.json"
    scale = world.company.scale or ScaleSpec()
    domain = world.domain
    end = scenario_time("", 1)
    start = end - timedelta(
        days=scale.historical_days if scale.historical_days is not None else 1
    )
    apps = {s.app for s in world.services.services} & {"gmail", "slack"}
    revision = world.manifest.world_revision

    request = CompanyDataRequest(revision, domain, scale, apps, start, end)
    if bundle_path is not None:
        saved = load_bundle(bundle_path).background
        if saved is not None and (
            saved.format_version == 2 or any(e.sender for e in saved.events)
        ):
            return request.validate_saved(saved)
    elif path.exists():
        return request.validate_saved(
            WorldBackground.model_validate_json(path.read_bytes())
        )
    if scale.events and not apps:
        raise ValueError(
            "The configured communication count needs an available Gmail or Slack app"
        )
    prompt = render_prompt(
        __package__,
        "background.jinja2",
        context={
            "company": world.company.model_dump(mode="json"),
            "business": config.business.description,
            "schema": domain.model_dump(mode="json"),
            "apps": sorted(apps),
            "scale": scale.model_dump(mode="json"),
            "window": {"start": start.isoformat(), "end": end.isoformat()},
            "plans": [
                plan.model_dump(mode="json")
                for family in plans.families
                for plan in family.plans
            ],
        },
        response_model=CompanyData,
    )
    proposal = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        settings=config.generation.model_for("state"),
        response_model=CompanyData,
        validation_context=request,
    )
    if bundle_path is not None:
        # A legacy bundle is immutable. The caller publishes this baseline in its new bundle.
        return proposal.background
    with TemporaryDirectory(dir=world_path) as staging:
        staged = Path(staging) / path.name
        write_json(staged, proposal.background)
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            return request.validate_saved(
                WorldBackground.model_validate_json(path.read_bytes())
            )
    return proposal.background
